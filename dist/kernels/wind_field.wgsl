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
// ---- begin common/noise.wgsl ----
// Shared math for all ATLAS Cakery kernels.
// Integer hashing + value noise. Integer-only hashing matters: sin()-based hashes differ between
// Metal and Vulkan, and the baked stage is supposed to produce the same terrain on both.

fn hash_u32(x: u32) -> u32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

fn hash_cell(ix: i32, iy: i32, seed: u32) -> u32 {
    let a = bitcast<u32>(ix) * 0x27d4eb2du;
    let b = bitcast<u32>(iy) * 0x165667b1u;
    return hash_u32(a ^ b ^ (seed * 0x9e3779b9u));
}

fn rand01(ix: i32, iy: i32, seed: u32) -> f32 {
    // top 24 bits -> [0,1)
    return f32(hash_cell(ix, iy, seed) >> 8u) * (1.0 / 16777216.0);
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Value noise in [-1,1].
fn valnoise(px: f32, py: f32, seed: u32) -> f32 {
    let fx = floor(px);
    let fy = floor(py);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = fade(px - fx);
    let ty = fade(py - fy);
    let v00 = rand01(ix, iy, seed);
    let v10 = rand01(ix + 1, iy, seed);
    let v01 = rand01(ix, iy + 1, seed);
    let v11 = rand01(ix + 1, iy + 1, seed);
    let a = mix(v00, v10, tx);
    let b = mix(v01, v11, tx);
    return mix(a, b, ty) * 2.0 - 1.0;
}

// Fractal Brownian motion in roughly [-1,1].
fn fbm2(p: vec2<f32>, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    var amp = 1.0;
    var freq = 1.0;
    var norm = 0.0;
    var sum = 0.0;
    let n = min(octaves, 12u);
    for (var i = 0u; i < n; i = i + 1u) {
        sum = sum + amp * valnoise(p.x * freq, p.y * freq, seed + i * 1013u);
        norm = norm + amp;
        amp = amp * gain;
        freq = freq * lacunarity;
    }
    return sum / max(norm, 1e-6);
}

// Ridged multifractal in [0,1]; sharp crests, good for mountain ranges.
fn ridged2(p: vec2<f32>, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    var amp = 1.0;
    var freq = 1.0;
    var norm = 0.0;
    var sum = 0.0;
    var prev = 1.0;
    let n = min(octaves, 12u);
    for (var i = 0u; i < n; i = i + 1u) {
        var v = 1.0 - abs(valnoise(p.x * freq, p.y * freq, seed + i * 7919u));
        v = v * v;
        v = v * prev;
        sum = sum + amp * v;
        norm = norm + amp;
        prev = clamp(v * 1.5, 0.0, 1.0);
        amp = amp * gain;
        freq = freq * lacunarity;
    }
    return clamp(sum / max(norm, 1e-6), 0.0, 1.0);
}

// ---- end common/noise.wgsl ----
// ---- begin common/grid.wgsl ----
// Grid helpers shared by the bake kernels.
// Coordinates are texel indices (i32). The grid is square, P.size texels across.

fn in_grid(q: vec2<i32>, n: i32) -> bool {
    return q.x >= 0 && q.y >= 0 && q.x < n && q.y < n;
}

fn clamp_grid(q: vec2<i32>, n: i32) -> vec2<i32> {
    return clamp(q, vec2<i32>(0), vec2<i32>(n - 1));
}

// Pipe directions, fixed order everywhere: L(-x), R(+x), T(-y), B(+y).
// Flux textures store outflow in that order: .x=L .y=R .z=T .w=B.
const DIR_L = vec2<i32>(-1, 0);
const DIR_R = vec2<i32>(1, 0);
const DIR_T = vec2<i32>(0, -1);
const DIR_B = vec2<i32>(0, 1);

// ---- end common/grid.wgsl ----
// ---- begin common/erosion_params.wgsl ----
// One parameter block shared by every per-step bake kernel (erode_*, wind_*, derive_material).
// Field order must match manifest.json paramSets.erosion; tools/build-shaders.mjs checks it.
// Units: metres, seconds. Constant for a whole level, so the host uploads it once per level.

struct ErosionParams {
    size: u32,
    seed: u32,
    flags: u32,
    rock_count: u32,
    cell: f32,
    dt: f32,
    gravity: f32,
    pipe_area: f32,
    flux_damping: f32,
    rain_rate: f32,
    evaporation: f32,
    capacity: f32,
    erosion: f32,
    deposition: f32,
    min_slope: f32,
    flow_exp: f32,
    max_erode: f32,
    max_speed: f32,
    talus: f32,
    thermal_rate: f32,
    creep: f32,
    strata_thickness: f32,
    loose_min: f32,
    wind_turb: f32, // wind field turbulence, max rotation of the inward direction in units of pi
    wind_inertia: f32, // wind field, share of the wind carried from upwind per iteration (0..1)
    wind_lift: f32,
    wind_hop: f32,
    wind_shelter: f32,
    wind_abrasion: f32,
    wet_limit: f32,
    biome_base: u32,
    biome_grid: u32,
    biome_count: u32,
    moist_norm: f32, // 1 / moisture samples (derive_material)
    riparian: f32, // how far river moisture reaches sideways, in metres
    snow_material: u32, // material id for snow; 0 = no snow pass
    snow_line: f32, // snowline in metres at rain multiplier 1 on a flat, unshaded texel
    snow_moist: f32, // metres the snowline drops per +1 of rain multiplier (wetter = lower)
    snow_slope: f32, // max slope tan that holds snow; steeper faces stay bare rock
    snow_aspect: f32, // metres the snowline drops on fully north-facing (shaded) slopes
    q_ref: f32,
    momentum: f32, // 0 = classic pipes (flux persists in place); 1 = flux carried along the flow (semi-Lagrangian)
    manning: f32,
    hetero: f32, // +- fraction of erodibility varied by 20-200 m noise (rock heterogeneity); 0 = uniform // Manning bed roughness n (s/m^(1/3)); 0 = off, only flux_damping // mean discharge in m^2/s that counts as fully wet; wetness ramps up from q_ref / 4
    wind_res: u32, // wind field grid size (coarse, fixed for all levels)
    wind_moist: f32, // 0 = rain ignores the wind's moisture, 1 = rain times the wind's rain factor
    wind_oro: f32, // orographic rain, x(1 + wind_oro x climb tan) on windward slopes
    wind_rain_base: f32, // moisture lost per coarse wind texel travelled on flat ground
    veg_disturb: f32, // mean height change in metres per moisture sample at which vegetation cannot hold
};

@group(0) @binding(0) var<uniform> P: ErosionParams;

// ---- end common/erosion_params.wgsl ----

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
