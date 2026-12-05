// Materials. Needs noise.wgsl (hash_u32), erosion_params.wgsl (P) and biome.wgsl.
//
// The kernel that includes this must declare
//     @group(0) @binding(N) var<storage, read> MATS: array<vec4<f32>>;
// (module-scope declarations are order independent in WGSL, so the binding number stays local to
// each kernel). Material record i = (erodibility, talus tan, wind abrasion, unused).
// Id 0 is loose sediment; ids 1..P.rock_count are rock types (at most 8).
//
// Rock is a function of bedrock elevation: horizontal strata of the biome's thickness, bent by a
// per-texel warp (ground.y). Cutting down through the strata exposes different rock, without
// storing a 3D volume. Which rocks appear, and how often, comes from the biome's pick weights.

const MAT_LOOSE: u32 = 0u;

fn rock_at(z: f32, warp: f32, b: u32) -> u32 {
    let thick = max(biome_row(b, 2u).x, 0.5);
    let zl = (z + warp) / thick;
    let layer = i32(floor(zl));
    // Caprock: the top cap fraction of every stratum (the last rock). With strata = plateau step,
    // each terrace top sits on a hard cap over soft rock: the soft rock erodes back under it and
    // the cap holds a cliff (how real mesas and canyon walls form).
    let cap = biome_row(b, 7u).y;
    if (cap > 0.0 && zl - f32(layer) > 1.0 - cap) {
        return P.rock_count;
    }
    let r = f32(hash_u32(bitcast<u32>(layer) ^ (P.seed * 0x9e3779b9u)) >> 8u) * (1.0 / 16777216.0);
    let w0 = biome_row(b, 3u);
    let w1 = biome_row(b, 4u);
    for (var i = 1u; i < P.rock_count; i = i + 1u) {
        let j = i - 1u;
        var c = 0.0;
        if (j < 4u) {
            c = w0[j];
        } else {
            c = w1[j - 4u];
        }
        if (r < c) {
            return i;
        }
    }
    return P.rock_count;
}

// Surface material from height h, loose depth l, strata warp and biome.
fn surface_material(h: f32, l: f32, warp: f32, b: u32) -> u32 {
    if (l > P.loose_min) {
        return MAT_LOOSE;
    }
    return rock_at(h - l, warp, b);
}
