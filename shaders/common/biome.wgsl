// Biomes. Needs noise.wgsl (hash_cell). The including kernel's P must have size, seed,
// biome_base, biome_grid and biome_count, and the kernel must declare
//     @group(0) @binding(N) var<storage, read> MATS: array<vec4<f32>>;
// The biome table lives in the same buffer as the materials, starting at row P.biome_base,
// BIOME_ROWS rows per biome:
//   row 0: (relief scale, ridge mix, plateau, base offset)        base shape, x amplitude
//   row 1: (plateau step m, rain mult, soil mult, strata warp mult)
//   row 2: (strata thickness m, cover, wind mult, hills)          cover scales erodibility
//   row 3: cumulative rock pick weights for rocks 1..4
//   row 4: cumulative rock pick weights for rocks 5..8
//   row 5: (ground cover material id or 0, min soil depth m, max slope tan, treeline m)
//   row 6: (min moisture index, max mean water depth m, massif, tree material id or 0)
//          massif = height of a dome centred (jittered) in each cell, fraction of amplitude
//   row 7: (plateau riser sharpness 0..1, cap fraction, tableland height (fraction of amplitude),
//           tree cover threshold: ground cover above it turns into trees)
//          cap = top fraction of each stratum that is caprock (the last rock); 0 = none
//
// Meta row (biome_base - 1): outer ring biome and interior plateau lift, see biome_cell.
//
// Layout: Voronoi cells. Each square of a biome_grid x biome_grid lattice holds one seed point
// (jittered by hash, anywhere in its square but 5% from the edges); a texel belongs to its
// nearest seed, and the seed's lattice square picks the biome by hash. A pure function of the
// texel, so every kernel and every level agrees without a biome texture. Seeds outside the map
// exist too (the hash is defined everywhere), so edge cells are not clipped squares.

const BIOME_ROWS: u32 = 8u;
// P.flags bit (kernels with erosion params): some biome has caprock (row 7 .y > 0). Without it the
// hillslope kernel skips reading every neighbour's biome.
const FLAG_CAP_BIOMES: u32 = 1u;

// Meta row just before the biome rows: (outer biome id + 1 or 0, interior lift, outer radius, 0).
fn biome_meta() -> vec4<f32> {
    return MATS[P.biome_base - 1u];
}

fn biome_cell(c: vec2<i32>) -> u32 {
    if (P.biome_count <= 1u) {
        return 0u;
    }
    let bm = biome_meta();
    if (bm.x > 0.5) {
        // Outer ring: cells whose seed lies outside the circle get the outer biome (the last);
        // the rest pick among the others.
        let su = biome_seed(c) / f32(P.biome_grid);
        if (length(su - vec2<f32>(0.5)) > bm.z) {
            return u32(bm.x - 0.5);
        }
        return hash_cell(c.x, c.y, P.seed ^ 0xb1e3u) % (P.biome_count - 1u);
    }
    return hash_cell(c.x, c.y, P.seed ^ 0xb1e3u) % P.biome_count;
}

// Seed point of lattice square c, in lattice units.
fn biome_seed(c: vec2<i32>) -> vec2<f32> {
    let h = hash_cell(c.x, c.y, P.seed ^ 0x5eedu);
    let j = vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) * (1.0 / 65535.0);
    return vec2<f32>(c) + vec2<f32>(0.05) + 0.9 * j;
}

// Lattice square whose seed is nearest to uv (3x3 search: seeds stay inside their square).
fn biome_cell_of(uv: vec2<f32>) -> vec2<i32> {
    if (P.biome_count <= 1u) {
        return vec2<i32>(0);
    }
    let q = uv * f32(P.biome_grid);
    let c0 = vec2<i32>(floor(q));
    var best = c0;
    var bd = 1e9;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let c = c0 + vec2<i32>(dx, dy);
            let d = q - biome_seed(c);
            let d2 = dot(d, d);
            if (d2 < bd) {
                bd = d2;
                best = c;
            }
        }
    }
    return best;
}

// Biome id cached in the level's ground texture (.z, written by level_init). Sim kernels use this.
fn ground_biome(gr: texture_2d<f32>, p: vec2<i32>) -> u32 {
    return u32(textureLoad(gr, p, 0).z + 0.5);
}

fn biome_texel(p: vec2<i32>) -> u32 {
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / f32(P.size);
    return biome_cell(biome_cell_of(uv));
}

fn biome_row(b: u32, r: u32) -> vec4<f32> {
    return MATS[P.biome_base + b * BIOME_ROWS + r];
}
