// Aeolian transport, pass 1: how much material leaves each texel this wind step.
//
//   wind     = local wind field (direction + strength, common/wind.wgsl)
//   exposure = max(0, 1 + wind_shelter_slope * dot(grad h, wind))   windward slopes catch more wind
//   shelter  = clamp(1 - (h_upwind - h) / (hop * cell), 0, 1)      lee of a ridge is calm
//   lift     = min(L, wind_lift * exposure * shelter)               loose material only
//   abrade   = wind_abrasion * abrasion(rock) * windward * shelter  exposed rock -> sand
// Wet ground (water > wet_limit) does not blow.
// Output rg: (total leaving, part taken from loose). Gather-only: writes its own texel.
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/biome.wgsl"
//#include "common/material.wgsl"
//#include "common/wind.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var ground: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> MATS: array<vec4<f32>>;
@group(0) @binding(4) var lift_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(5) var wind: texture_2d<f32>; // wind field (coarse), see common/wind.wgsl

fn h_at(q: vec2<i32>, n: i32) -> f32 {
    return textureLoad(state_in, clamp_grid(q, n), 0).x;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);
    if (s.y > P.wet_limit || P.wind_lift <= 0.0) {
        textureStore(lift_out, p, vec4<f32>(0.0));
        return;
    }
    // Local wind from the wind field: direction for exposure and shelter, strength scales lift.
    let wf = wind_at(wind, p);
    let wdir = wind_dir(wf);
    let wspeed = length(wf.xy);
    let gx = (h_at(p + DIR_R, n) - h_at(p + DIR_L, n)) / (2.0 * P.cell);
    let gy = (h_at(p + DIR_B, n) - h_at(p + DIR_T, n)) / (2.0 * P.cell);
    let along = dot(vec2<f32>(gx, gy), wdir); // > 0: ground rises into the wind (windward)
    let exposure = max(0.0, 1.0 + 4.0 * along);

    // One upwind sample a hop away: if it is higher than us, we are in its lee.
    let up = vec2<i32>(round(vec2<f32>(p) - wdir * P.wind_hop * 2.0));
    let rise = h_at(up, n) - s.x;
    let shelter = clamp(1.0 - rise / (P.wind_shelter * P.wind_hop * 2.0 * P.cell), 0.0, 1.0);

    let b = ground_biome(ground, p);
    let wmul = biome_row(b, 2u).z * wspeed;
    let loose = min(s.w, P.wind_lift * wmul * exposure * shelter);
    var abrade = 0.0;
    if (s.w <= P.loose_min) {
        let m = surface_material(s.x, s.w, textureLoad(ground, p, 0).y, b);
        abrade = P.wind_abrasion * wmul * MATS[m].z * max(along, 0.0) * shelter;
    }
    textureStore(lift_out, p, vec4<f32>(loose + abrade, loose, 0.0, 0.0));
}
