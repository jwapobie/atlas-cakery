// Stage 1 of the baked base: seeded height field.
// Gather-only, one texel in -> one texel out. Portability rules (see docs/00-architecture.md):
//   - no push constants: everything lives in P at binding 0
//   - integer hashing only (Metal and Vulkan have to agree)
//   - writes only its own texel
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
// ---- begin common/biome.wgsl ----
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

// ---- end common/biome.wgsl ----

struct BaseHeightParams {
    size: u32,
    seed: u32,
    octaves: u32,
    flags: u32,
    world_size: f32,
    amplitude: f32,
    frequency: f32,
    lacunarity: f32,
    gain: f32,
    ridge_mix: f32,
    warp_strength: f32,
    sea_level: f32,
    tilt: f32,
    tilt_dir_x: f32,
    tilt_dir_y: f32,
    continent: f32,
    continent_freq: f32,
    plateau: f32,
    plateau_step: f32,
    plateau_sharp: f32,
    biome_base: u32,
    biome_grid: u32,
    biome_count: u32,
    biome_edge: f32, // seam width as a fraction of a biome cell; 0 = hard step
    micro: f32, // metres of 30-200 m micro-relief, so slopes are not planar below the base octaves
};

@group(0) @binding(0) var<uniform> P: BaseHeightParams;
@group(0) @binding(1) var height_out: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<storage, read> MATS: array<vec4<f32>>; // materials + biome table

// One biome's base height from the shared noise fields. The noise itself is shared so biomes
// differ in shape, not in where their ridges are; neighbouring biomes then line up at seams.
fn biome_height(b: u32, cell: vec2<i32>, uv: vec2<f32>, f: f32, r: f32, hills: f32, mask: f32, ramp: f32) -> f32 {
    let r0 = biome_row(b, 0u); // relief scale, ridge mix, plateau, base offset
    let r1 = biome_row(b, 1u); // plateau step
    let r2 = biome_row(b, 2u); // .w = hills
    let blended = mix(f * 0.5 + 0.5, r, r0.y);

    // Soft basin floor: a smooth max(x, 0) instead of a hard clamp, so lowlands keep a gentle
    // slope and water can drain instead of pooling on a perfectly flat plain.
    let sea = clamp(P.sea_level, 0.0, 0.95);
    let x = (blended - sea) / (1.0 - sea);
    let k = 0.06;
    let e = 0.5 * (x + sqrt(x * x + k * k));
    // Low rolling hills everywhere, so no region is flat before erosion.
    var relief = pow(e, 1.35) * r0.x + r2.w * hills + r0.w;
    // Continent mask: lowlands keep 35% of their relief.
    relief = relief * mix(0.35, 1.0, mask);

    // Massif: a broad envelope around the cell's Voronoi seed over the cell's own
    // ridged noise at cell scale, so a mountain cell always has ridges and peaks in it even where
    // the shared (km-scale) noise is low. The envelope falls to zero before the cell edge, so
    // seams stay smooth. Not scaled by the continent mask.
    let massif = biome_row(b, 6u).z;
    if (massif > 0.0) {
        let centre = biome_seed(cell) / f32(P.biome_grid);
        let d = length(uv - centre) * f32(P.biome_grid) / 0.75; // 1 at 0.75 cell from the centre
        let env = 1.0 - smoothstep(0.15, 1.0, d);
        // Ridged noise with ~1/3-cell features, domain-warped by the shared warp so ridges bend.
        let pm = uv * f32(P.biome_grid) * 2.7 + vec2<f32>(f32(cell.x) * 1.37, f32(cell.y) * 2.11);
        let rm = ridged2(pm, P.seed + 911u, 5u, 2.0, 0.5);
        relief = relief + massif * env * (0.25 + rm);
    }

    // Tableland: a raised plateau with an irregular (noise-bent) outline inside the cell, falling
    // to zero before the cell edge. Raising the whole cell instead made its seams straight
    // escarpments along the biome grid. The terracing below then cuts cliffs along its contours.
    let table = biome_row(b, 7u).z;
    if (table > 0.0) {
        let centre = biome_seed(cell) / f32(P.biome_grid);
        let d = length(uv - centre) * f32(P.biome_grid) / 0.8;
        let pm = uv * f32(P.biome_grid) * 3.0 + vec2<f32>(f32(cell.x) * 1.91, f32(cell.y) * 0.73);
        let wob = fbm2(pm, P.seed + 977u, 4u, 2.0, 0.5);
        let env = 1.0 - smoothstep(0.55, 0.95, d + 0.45 * wob);
        relief = relief + table * env;
    }

    // Plateau: with an outer ring biome, every other biome is lifted, so the interior stands
    // over the lowlands and the ring's Voronoi border becomes an escarpment.
    let bm = biome_meta();
    if (bm.x > 0.5 && b != u32(bm.x - 0.5)) {
        relief = relief + bm.y;
    }

    // Regional tilt: the whole field falls toward the edge the tilt direction points at, so most
    // noise basins open toward that coast and drainage reaches the map edge.
    var height = (relief + P.tilt * ramp) * P.amplitude;

    // Plateau: terrace the height into flat benches with steep risers (caprock mesas).
    if (r0.z > 0.0) {
        let st = max(r1.x, 0.5);
        let q = height / st;
        let fl = floor(q);
        let riser = smoothstep(biome_row(b, 7u).x, 1.0, q - fl);
        height = mix(height, (fl + riser) * st, r0.z);
    }
    return height;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }

    let size_f = f32(P.size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / size_f;
    // Cells are world-scaled so features keep their size when the texel count changes.
    let p0 = uv * P.frequency;

    // Two-octave domain warp, one per axis, separate seeds.
    let warp = vec2<f32>(
        fbm2(p0 + vec2<f32>(1.7, 9.2), P.seed + 101u, 3u, 2.02, 0.5),
        fbm2(p0 + vec2<f32>(8.3, 2.8), P.seed + 202u, 3u, 2.02, 0.5)
    );
    let p = p0 + warp * P.warp_strength;

    let f = fbm2(p, P.seed, P.octaves, P.lacunarity, P.gain);
    let r = ridged2(p, P.seed + 7u, P.octaves, P.lacunarity, P.gain);

    let hills = fbm2(p * 3.1 + vec2<f32>(4.1, 7.7), P.seed + 303u, 4u, 2.0, 0.5) * 0.5 + 0.5;
    // Continent mask: very low frequency, scales relief so there are broad lowlands and uplands
    // instead of one uniform mountain field.
    let c = fbm2(uv * P.continent_freq + vec2<f32>(3.3, 1.9), P.seed + 505u, 3u, 2.0, 0.5) * 0.5 + 0.5;
    let mask = clamp(mix(1.0, smoothstep(0.3, 0.7, c), P.continent), 0.0, 1.0);
    let ramp = 0.5 - dot(uv - vec2<f32>(0.5), vec2<f32>(P.tilt_dir_x, P.tilt_dir_y));

    // Biomes: Voronoi cells, blended across seams. Weight of each nearby seed falls from 1 to 0
    // as its distance exceeds the nearest seed's by 0..biome_edge (lattice units), so a texel on
    // a boundary is an even mix and one biome_edge/2-ish inside a cell is pure. Seeds whose weight
    // is 0 are skipped, so away from seams only one biome is evaluated.
    var height = 0.0;
    if (P.biome_count <= 1u) {
        height = biome_height(0u, vec2<i32>(0), uv, f, r, hills, mask, ramp);
    } else {
        let q = uv * f32(P.biome_grid);
        let c0 = vec2<i32>(floor(q));
        var dist: array<f32, 9>;
        var d1 = 1e9;
        for (var k = 0; k < 9; k = k + 1) {
            let c = c0 + vec2<i32>(k % 3 - 1, k / 3 - 1);
            dist[k] = length(q - biome_seed(c));
            d1 = min(d1, dist[k]);
        }
        let e = max(P.biome_edge, 1e-4);
        var wsum = 0.0;
        for (var k = 0; k < 9; k = k + 1) {
            let w = 1.0 - smoothstep(0.0, e, dist[k] - d1);
            if (w > 0.0) {
                let c = c0 + vec2<i32>(k % 3 - 1, k / 3 - 1);
                height = height + w * biome_height(biome_cell(c), c, uv, f, r, hills, mask, ramp);
                wsum = wsum + w;
            }
        }
        height = height / wsum;
    }

    if (P.micro > 0.0) {
        // Micro-relief in world metres (resolution independent): bumps that deflect water on
        // otherwise planar slopes, so channels wander instead of running dead straight.
        let wp = uv * P.world_size;
        let mr = 0.6 * fbm2(wp / 180.0, P.seed + 6007u, 2u, 2.0, 0.5) + 0.4 * fbm2(wp / 45.0, P.seed + 6011u, 2u, 2.0, 0.5);
        height = height + P.micro * mr;
    }

    textureStore(height_out, gid.xy, vec4<f32>(height, 0.0, 0.0, 0.0));
}
