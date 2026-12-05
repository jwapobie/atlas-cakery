// Material cache: the per-texel output the realtime layers and renderers read.
//   r = surface material id / 255, g = loose depth / 8 m, b = water depth / 4 m, a = biome id / 255
// rgba8unorm because 8-bit storage in WebGPU means rgba8*; ids fit in a byte.
//
// Vegetation is decided here, after the sim, from the biome's rules (biome rows 5-6): a texel turns
// into the biome's vegetation material (grass, forest floor) when it has
//   - enough loose soil, a gentle enough slope, and is below the treeline
//   - enough moisture: rain multiplier + 2 x nearby wetness, where wetness is the time-averaged
//     discharge (moist_accum) taken as a distance-weighted max over P.riparian metres
//   - no standing water on average (lakes and channel beds stay bare)
// Thresholds are jittered by ~25 m value noise so edges are organic instead of contour lines.
// Snow comes last and overrides rock and vegetation: a texel is snow when it is above its snowline
//   line = snow_line - snow_moist * (rain mult - 1) - snow_aspect * northness + 30 m jitter
// and its slope is under snow_slope (steep faces shed snow and stay bare). Rain multiplier already
// carries the biome's climate, so wet mountains get low snowlines and dry mesas rarely any.
// Northness = how much the slope faces map -y (toward texel row 0), scaled by steepness: shaded
// faces hold snow lower down.
// Static: nothing here feeds back into the sim.
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/biome.wgsl"
//#include "common/material.wgsl"
//#include "common/wind.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var ground: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> MATS: array<vec4<f32>>;
@group(0) @binding(4) var moist: texture_2d<f32>; // (sum water depth, sum discharge) over the samples
@group(0) @binding(5) var mat_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var wind: texture_2d<f32>; // wind field: rain factor scales moisture

fn h_at(q: vec2<i32>, n: i32) -> f32 {
    return textureLoad(state_in, clamp_grid(q, n), 0).x;
}

// Wetness 0..1 near p: max over a 5x5 stencil spanning +-riparian metres, fading with distance.
fn wetness_near(p: vec2<i32>, n: i32) -> f32 {
    let stride = max(1, i32(round(P.riparian / (2.0 * P.cell))));
    let reach = f32(stride) * 2.0 * 1.41421356 + 1.0;
    var wet = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let q = clamp_grid(p + vec2<i32>(dx, dy) * stride, n);
            let qm = textureLoad(moist, q, 0).y * P.moist_norm;
            let fall = 1.0 - length(vec2<f32>(f32(dx), f32(dy)) * f32(stride)) / reach;
            wet = max(wet, smoothstep(0.25 * P.q_ref, P.q_ref, qm) * fall);
        }
    }
    return wet;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);
    var g = textureLoad(ground, p, 0);
    g.x = g.x * wind_rain(wind_at(wind, p)); // rain multiplier incl. the wind's moisture
    let b = ground_biome(ground, p);
    var m = surface_material(s.x, s.w, g.y, b);

    let wpos = (vec2<f32>(p) + vec2<f32>(0.5)) * P.cell;
    let j = valnoise(wpos.x / 25.0, wpos.y / 25.0, P.seed + 9001u); // -1..1, shared edge jitter
    let gx = (h_at(p + DIR_R, n) - h_at(p + DIR_L, n)) / (2.0 * P.cell);
    let gy = (h_at(p + DIR_B, n) - h_at(p + DIR_T, n)) / (2.0 * P.cell);
    let slope = sqrt(gx * gx + gy * gy);

    let veg = biome_row(b, 5u); // (material, min soil, max slope, treeline)
    let vm = biome_row(b, 6u);  // (min moisture, max mean water)
    if (veg.x > 0.5 && P.moist_norm > 0.0) {
        let mean_w = textureLoad(moist, p, 0).x * P.moist_norm;
        let moisture = g.x + 2.0 * wetness_near(p, n);
        if (s.w >= veg.y * (1.0 + 0.4 * j)
            && slope <= veg.z * (1.0 + 0.2 * j)
            && s.x <= veg.w + 40.0 * j
            && moisture >= vm.x * (1.0 + 0.15 * j)
            && mean_w <= vm.y) {
            m = u32(veg.x + 0.5);
        }
    }

    if (P.snow_material > 0u) {
        let north = select(0.0, gy / slope, slope > 1e-4) * min(slope * 3.0, 1.0);
        let line = P.snow_line - P.snow_moist * (g.x - 1.0) - P.snow_aspect * north + 30.0 * j;
        if (s.x >= line && slope <= P.snow_slope * (1.0 + 0.15 * j)) {
            m = P.snow_material;
        }
    }
    textureStore(mat_out, p, vec4<f32>(f32(m) / 255.0, clamp(s.w / 8.0, 0.0, 1.0), clamp(s.y / 4.0, 0.0, 1.0), f32(b) / 255.0));
}
