// Virtual pipes, step 2: water update, velocity, erosion/deposition, rain.
//
//   w' = w + dt * (inflow - outflow) / l^2
//   C  = capacity * max(sin(slope), min_slope) * q^flow_exp     (stream power; q = |flow| / l,
//        unit discharge in m^2/s, so thin sheet flow carries little and channels carry a lot)
//   C > s: erode  min(erosion * erodibility(surface) * (C - s), max_erode) into suspension;
//          loose material goes first
//   C < s: deposit deposition * (s - C) as loose material
// Rain is added after the update so it enters the flux on the next step.
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/biome.wgsl"
//#include "common/material.wgsl"
//#include "common/pipes.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var flux_d: texture_2d<f32>; // diagonal pipes, PIPES8 only
@group(0) @binding(4) var ground: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> MATS: array<vec4<f32>>;
@group(0) @binding(6) var state_out: texture_storage_2d<rgba32float, write>;

fn height_at(q: vec2<i32>, n: i32) -> f32 {
    return textureLoad(state_in, clamp_grid(q, n), 0).x;
}

// Steepest downhill slope over the 8 facets (centre, axis neighbour, adjacent diagonal).
fn dinf_slope(p: vec2<i32>, n: i32, e0: f32) -> f32 {
    let d = P.cell;
    var best = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        // Axis direction for facet k (two facets per axis, one on each side).
        let ax = k / 2;
        let side = select(-1, 1, (k & 1) == 1);
        var a = vec2<i32>(1, 0);
        var b = vec2<i32>(0, 1);
        if (ax == 1) { a = vec2<i32>(0, 1); b = vec2<i32>(1, 0); }
        if (ax == 2) { a = vec2<i32>(-1, 0); b = vec2<i32>(0, 1); }
        if (ax == 3) { a = vec2<i32>(0, -1); b = vec2<i32>(1, 0); }
        let e1 = height_at(p + a, n);
        let e2 = height_at(p + a + b * side, n);
        let s1 = (e0 - e1) / d;
        let s2 = (e1 - e2) / d;
        var sl = 0.0;
        if (s1 <= 0.0 && e0 - e2 <= 0.0) {
            continue;
        }
        let r = atan2(s2, s1);
        if (r < 0.0) {
            sl = s1;
        } else if (r > 0.78539816) {
            sl = (e0 - e2) / (d * 1.41421356);
        } else {
            sl = sqrt(s1 * s1 + s2 * s2);
        }
        best = max(best, sl);
    }
    return best;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);

    let area = P.cell * P.cell;
    let w1 = max(s.y + P.dt * (inflow(flux, flux_d, p, n) - outflow(flux, flux_d, p)) / area, 0.0);
    let flow = net_flow(flux, flux_d, p, n);
    let q = length(flow) / P.cell;

    // Steepest-descent (upwind) slope over 8 neighbours, not a central difference: central
    // differences ignore the centre texel, so odd and even texels decouple into a checkerboard,
    // and 4-neighbour descent etches axis-aligned rills.
    // Never erode below the lowest neighbour either: that is what digs isolated pits.
    var drop = 0.0;      // steepest drop per metre
    var floor_room = 0.0; // height above the lowest neighbour
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let dh = s.x - height_at(p + vec2<i32>(dx, dy), n);
            var d = P.cell;
            if (dx != 0 && dy != 0) {
                d = P.cell * 1.41421356;
            }
            drop = max(drop, dh / d);
            floor_room = max(floor_room, dh);
        }
    }
    if (pipes8()) {
        // Isotropic mode: D-infinity facet slope (Tarboton) instead of the D8 maximum. The steepest
        // descent over the 8 triangular facets around the texel has a continuous direction, so
        // erosion no longer rewards carving exactly along the 8 neighbour directions; it still
        // uses the centre texel, so odd/even texels stay coupled.
        drop = dinf_slope(p, n, s.x);
    }
    let gx = drop;
    let gy = 0.0;
    let g2 = gx * gx + gy * gy;
    var sin_slope = sqrt(g2 / (1.0 + g2));
    if (P.momentum > 0.0 && P.manning > 0.0) {
        // Friction slope S_f = n^2 |v|^2 / h^(4/3): the energy the flow actually loses to the bed.
        // Equal to the bed slope in uniform flow; larger where momentum drives water faster than the
        // local slope would (outer banks, below drops), which is where it should dig harder.
        let h = max(w1, 0.05);
        let v = min(length(flow) / (P.cell * h), P.max_speed);
        let sf = P.manning * P.manning * v * v / pow(h, 4.0 / 3.0);
        // Channels only: pipe sheet flow is not Manning-limited, so thin sheets report huge S_f and
        // would rill every hillslope. Fade in between 0.1 and 0.5 m of water.
        sin_slope = max(sin_slope, min(sf, 1.0) * smoothstep(0.1, 0.5, w1));
    }

    let cap = P.capacity * max(sin_slope, P.min_slope) * pow(q, P.flow_exp);

    let gd = textureLoad(ground, p, 0);
    var h = s.x;
    var sed = s.z;
    var loose = s.w;
    if (cap > sed) {
        let b = biome_texel(p);
        var k = MATS[surface_material(h, loose, gd.y, b)].x * biome_row(b, 2u).y;
        if (P.hetero > 0.0) {
            // Rock heterogeneity: harder and softer patches at ~20-200 m. Without it, the base is
            // planar below its finest octave (~100 m) and channels run dead straight.
            let wp = (vec2<f32>(p) + vec2<f32>(0.5)) * P.cell;
            let hn = 0.6 * valnoise(wp.x / 160.0, wp.y / 160.0, P.seed + 31u) + 0.4 * valnoise(wp.x / 45.0, wp.y / 45.0, P.seed + 37u);
            k = k * max(1.0 + P.hetero * hn, 0.05);
        }
        let amt = min(min(P.erosion * k * (cap - sed), P.max_erode), floor_room);
        h = h - amt;
        sed = sed + amt;
        loose = max(loose - amt, 0.0);
    } else {
        let amt = P.deposition * (sed - cap);
        h = h + amt;
        sed = sed - amt;
        loose = loose + amt;
    }

    let w2 = w1 + P.rain_rate * gd.x * P.dt;
    textureStore(state_out, p, vec4<f32>(h, w2, sed, loose));
}
