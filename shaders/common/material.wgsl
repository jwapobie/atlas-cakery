// Materials. Needs noise.wgsl (hash_u32) and erosion_params.wgsl (P).
//
// The kernel that includes this must declare
//     @group(0) @binding(N) var<storage, read> MATS: array<vec4<f32>>;
// (module-scope declarations are order independent in WGSL, so the binding number stays local to
// each kernel). Record i = (erodibility, talus tan, wind abrasion, cumulative rock pick weight).
// Id 0 is loose sediment; ids 1..P.rock_count are rock types.
//
// Rock is a function of bedrock elevation: horizontal strata of P.strata_thickness metres, bent by
// a per-texel warp (ground.y). Cutting down through the strata exposes different rock, without
// storing a 3D volume.

const MAT_LOOSE: u32 = 0u;

fn rock_at(z: f32, warp: f32) -> u32 {
    let layer = i32(floor((z + warp) / P.strata_thickness));
    let r = f32(hash_u32(bitcast<u32>(layer) ^ (P.seed * 0x9e3779b9u)) >> 8u) * (1.0 / 16777216.0);
    for (var i = 1u; i < P.rock_count; i = i + 1u) {
        if (r < MATS[i].w) {
            return i;
        }
    }
    return P.rock_count;
}

// Surface material from height h, loose depth l and strata warp.
fn surface_material(h: f32, l: f32, warp: f32) -> u32 {
    if (l > P.loose_min) {
        return MAT_LOOSE;
    }
    return rock_at(h - l, warp);
}
