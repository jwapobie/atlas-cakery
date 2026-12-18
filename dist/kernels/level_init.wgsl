// Builds the sim state for one level of the coarse-to-fine bake.
//
//   first level (P.first == 1): state = (base height raised toward the spill surface, lake water,
//                               0 sediment, loose depth); see the depression note below
//   every level: ground = (rain multiplier, strata warp, biome id, 0), static for the level. The
//                biome id is cached here because the Voronoi lookup is 9 hashes per call.
//   later levels:               state = base_fine + bilinear(coarse_h - coarse_base),
//                                       B-spline coarse water, sediment, loose depth
//
// Upsampling the coarse *erosion delta* (not the coarse height) keeps the fine level's own
// high-frequency noise while inheriting the drainage the coarse levels carved.
// Gather-only: writes its own texel.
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

struct LevelInitParams {
    size: u32,
    coarse_size: u32,
    seed: u32,
    first: u32,
    rain_base: f32,
    rain_var: f32,
    rain_freq: f32,
    initial_water: f32,
    fill_depth: f32,
    initial_soil: f32,
    warp_amp: f32,
    warp_freq: f32,
    reserved: f32,
    biome_base: u32,
    biome_grid: u32,
    biome_count: u32,
};

@group(0) @binding(0) var<uniform> P: LevelInitParams;
@group(0) @binding(1) var base_fine: texture_2d<f32>;
@group(0) @binding(2) var base_coarse: texture_2d<f32>;
@group(0) @binding(3) var state_coarse: texture_2d<f32>;
@group(0) @binding(4) var state_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var fill: texture_2d<f32>; // spill surface, first level only
@group(0) @binding(6) var ground_out: texture_storage_2d<rgba32float, write>; // (rain mult, strata warp, biome id, 0)
@group(0) @binding(7) var<storage, read> MATS: array<vec4<f32>>; // materials + biome table

// Bilinear fetch at a continuous texel coordinate (texel centres at integer + 0.5), clamped.
fn bilerp(t: texture_2d<f32>, pos: vec2<f32>, n: i32) -> vec4<f32> {
    let q = pos - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let v00 = textureLoad(t, clamp_grid(i, n), 0);
    let v10 = textureLoad(t, clamp_grid(i + vec2<i32>(1, 0), n), 0);
    let v01 = textureLoad(t, clamp_grid(i + vec2<i32>(0, 1), n), 0);
    let v11 = textureLoad(t, clamp_grid(i + vec2<i32>(1, 1), n), 0);
    return mix(mix(v00, v10, a.x), mix(v01, v11, a.x), a.y);
}

// Cubic B-spline weights for fractional offset t: smooth (C2) and non-interpolating, so grid-scale
// noise in the coarse level is low-passed instead of being magnified into blocks.
fn bspline_w(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0,
        (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
        (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
        t3 / 6.0
    );
}

// B-spline-filtered (coarse state - coarse base, i.e. the erosion delta) in .x, and filtered
// water/sediment/loose depth in .y/.z/.w.
fn bspline_delta(pos: vec2<f32>, n: i32) -> vec4<f32> {
    let q = pos - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let wx = bspline_w(a.x);
    let wy = bspline_w(a.y);
    var acc = vec4<f32>(0.0);
    for (var y = 0; y < 4; y = y + 1) {
        for (var x = 0; x < 4; x = x + 1) {
            let c = clamp_grid(i + vec2<i32>(x - 1, y - 1), n);
            let s = textureLoad(state_coarse, c, 0);
            let b = textureLoad(base_coarse, c, 0).x;
            acc = acc + (wx[x] * wy[y]) * vec4<f32>(s.x - b, s.y, s.z, s.w);
        }
    }
    return acc;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(P.size);

    // Rain multiplier: low-frequency noise, resolution independent (uv space), so every level
    // of the same bake sees the same rain map.
    let rn = fbm2(uv * P.rain_freq, P.seed + 4099u, 4u, 2.0, 0.5);
    let bid = biome_texel(p);
    let bio = biome_row(bid, 1u); // (plateau step, rain mult, soil mult, warp mult)
    let rain = clamp(P.rain_base + P.rain_var * rn, 0.05, 4.0) * bio.y;

    let hb = textureLoad(base_fine, p, 0).x;
    // Strata warp: bends the horizontal rock layers so outcrops are not contour lines.
    let warp = P.warp_amp * bio.w * fbm2(uv * P.warp_freq, P.seed + 7177u, 3u, 2.0, 0.5);
    textureStore(ground_out, p, vec4<f32>(rain, warp, f32(bid), 0.0));

    if (P.first == 1u) {
        // Depression handling: raise every pit floor by up to fill_depth toward the spill
        // surface; whatever depth is left starts as standing water, so deep basins begin as
        // lakes at their spill level and overflow through their outlet instead of swallowing
        // the river. Pits shallower than fill_depth vanish.
        let depth = max(textureLoad(fill, p, 0).x - hb, 0.0);
        let raise = min(depth, P.fill_depth);
        // Filled pits are sediment, so the raise counts as loose material.
        textureStore(state_out, p, vec4<f32>(hb + raise, depth - raise + P.initial_water, 0.0, P.initial_soil * bio.z + raise));
        return;
    }

    let nc = i32(P.coarse_size);
    let cpos = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * (f32(P.coarse_size) / f32(P.size));
    let cs = bspline_delta(cpos, nc);
    let h = hb + cs.x;
    textureStore(state_out, p, vec4<f32>(h, max(cs.y, 0.0), max(cs.z, 0.0), max(cs.w, 0.0)));
}
