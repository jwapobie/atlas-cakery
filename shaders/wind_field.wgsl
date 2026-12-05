// Wind field, one relaxation/advection step on the coarse wind grid (P.wind_res², ping-pong).
//
// Air enters from outside the map and heads for the centre. Per coarse texel:
//   aim  = inward direction, rotated by a turbulence angle (wind_turb x pi x fBm), calm at the
//             very centre
//   v       = mix(aim, wind carried from upwind (semi-Lagrangian), wind_inertia), so a
//             deflection persists downwind instead of snapping back
//   blocking: the uphill part of v is turned along the contour, fully on slopes steeper than
//             ~0.3 (tan), so wind flows around massifs and through gaps, and slows doing it
//   moisture: carried from upwind (saturated, 1, when upwind is off the map); loses
//             wind_rain_base x (1 + wind_oro x climb) per coarse texel travelled, where climb is
//             the tan of the slope the air is pushed up along its direction
//   rain factor (.w) = (1 + moisture)/2 x (1 + wind_oro x climb) / (1 + wind_oro/2 x descent): 1 for
//             saturated air on flat ground, more on windward slopes, less in the lee
// Heights come from the current sim level's state, sampled at each coarse texel. Iterating this
// to steady state takes ~wind_res iterations (the host runs many at the first level, then a few
// per wind step to follow the changing terrain). Gather-only.
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var wind_in: texture_2d<f32>;
@group(0) @binding(3) var wind_out: texture_storage_2d<rgba32float, write>;

const HOP: f32 = 1.0; // coarse texels travelled per iteration at full strength

fn h_coarse(c: vec2<i32>) -> f32 {
    let r = i32(P.wind_res);
    let n = i32(P.size);
    let cc = clamp(c, vec2<i32>(0), vec2<i32>(r - 1));
    let fp = vec2<i32>((vec2<f32>(cc) + vec2<f32>(0.5)) * f32(n) / f32(r));
    return textureLoad(state_in, clamp_grid(fp, n), 0).x;
}

// Upwind sample: wind and moisture; off the map the air is the undisturbed inflow, saturated.
fn wind_up(src: vec2<f32>, inflow: vec2<f32>) -> vec4<f32> {
    let r = f32(P.wind_res);
    if (src.x < -0.5 || src.y < -0.5 || src.x > r - 0.5 || src.y > r - 0.5) {
        return vec4<f32>(inflow, 1.0, 1.0);
    }
    let q = src;
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let lo = vec2<i32>(0);
    let hi = vec2<i32>(i32(P.wind_res) - 1);
    let w00 = textureLoad(wind_in, clamp(i, lo, hi), 0);
    let w10 = textureLoad(wind_in, clamp(i + vec2<i32>(1, 0), lo, hi), 0);
    let w01 = textureLoad(wind_in, clamp(i + vec2<i32>(0, 1), lo, hi), 0);
    let w11 = textureLoad(wind_in, clamp(i + vec2<i32>(1, 1), lo, hi), 0);
    return mix(mix(w00, w10, a.x), mix(w01, w11, a.x), a.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = P.wind_res;
    if (gid.x >= r || gid.y >= r) {
        return;
    }
    let c = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(c) + vec2<f32>(0.5)) / f32(r);

    // Inward aim with turbulence.
    let rv = uv - vec2<f32>(0.5);
    let rl = length(rv);
    var d0 = vec2<f32>(0.0);
    if (rl > 1e-4) {
        d0 = -rv / rl;
    }
    let ang = P.wind_turb * 3.14159265 * fbm2(uv * 5.0 + vec2<f32>(2.3, 7.1), P.seed + 8111u, 3u, 2.0, 0.5);
    let cs = cos(ang);
    let sn = sin(ang);
    let speed0 = mix(0.25, 1.0, smoothstep(0.0, 0.2, rl)); // air piles up and rises near the centre
    let aim = vec2<f32>(d0.x * cs - d0.y * sn, d0.x * sn + d0.y * cs) * speed0;

    // Carried from upwind (using this texel's previous wind for the backtrace).
    let prev = textureLoad(wind_in, c, 0);
    let up = wind_up(vec2<f32>(c) - prev.xy * HOP, aim);
    var v = mix(aim, up.xy, P.wind_inertia);

    // Terrain blocking.
    let ccell = P.cell * f32(P.size) / f32(r); // metres per coarse texel
    let g = vec2<f32>(h_coarse(c + vec2<i32>(1, 0)) - h_coarse(c - vec2<i32>(1, 0)),
                      h_coarse(c + vec2<i32>(0, 1)) - h_coarse(c - vec2<i32>(0, 1))) / (2.0 * ccell);
    let gl = length(g);
    if (gl > 1e-5) {
        let nh = g / gl;
        let u = dot(v, nh);
        if (u > 0.0) {
            let blk = smoothstep(0.03, 0.3, gl);
            v = v - blk * u * nh * 0.9;
            v = v * (1.0 - 0.3 * blk);
        }
    }

    // Moisture. climb = tan of the slope the air is forced up (or down) along its direction.
    let vl = length(v);
    var climb = 0.0;
    if (vl > 1e-4) {
        climb = dot(v / vl, g);
    }
    let oro = 1.0 + P.wind_oro * max(climb, 0.0);
    let lee = 1.0 + 0.5 * P.wind_oro * max(-climb, 0.0); // descending air warms and dries
    // Half of the rain tracks the carried moisture, half is local (convective) rain, so the
    // inland drop is moderate: fully moisture-limited rain left the interior a sediment-choked
    // desert with rounded, unrivered peaks.
    let rf = mix(1.0, up.z, 0.5) * oro / lee;
    let q = max(up.z - up.z * P.wind_rain_base * vl * HOP * oro, 0.0);
    textureStore(wind_out, c, vec4<f32>(v, q, rf));
}
