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
// ---- begin common/noise.wgsl ----
// Shared math for all Terraforge kernels.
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
};

@group(0) @binding(0) var<uniform> P: ErosionParams;

// ---- end common/erosion_params.wgsl ----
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
//   row 5: (vegetation material id or 0, min soil depth m, max slope tan, treeline m)
//   row 6: (min moisture index, max mean water depth m, massif, 0)
//          massif = height of a dome centred (jittered) in each cell, fraction of amplitude
//   row 7: (plateau riser sharpness 0..1, cap fraction, tableland height (fraction of amplitude), 0)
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
// ---- begin common/material.wgsl ----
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

// ---- end common/material.wgsl ----
// ---- begin common/wind.wgsl ----
// Wind field lookup. Needs erosion_params.wgsl (P.size, P.wind_res).
//
// The wind lives on a fixed coarse grid (P.wind_res², written by wind_field.wgsl): per texel
// (wind vector, |v| <= ~1 in units of the full wind strength; moisture carried 0..1; rain factor).
// Rain factor = local rain-out relative to saturated air on flat ground, so 1 at the wet map edge,
// > 1 where air is forced uphill, < 1 in rain shadows and the dried-out interior.
// Fine kernels sample it bilinearly at their texel.

fn wind_at(wt: texture_2d<f32>, p: vec2<i32>) -> vec4<f32> {
    let r = i32(P.wind_res);
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / f32(P.size);
    let q = uv * f32(r) - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let lo = vec2<i32>(0);
    let hi = vec2<i32>(r - 1);
    let w00 = textureLoad(wt, clamp(i, lo, hi), 0);
    let w10 = textureLoad(wt, clamp(i + vec2<i32>(1, 0), lo, hi), 0);
    let w01 = textureLoad(wt, clamp(i + vec2<i32>(0, 1), lo, hi), 0);
    let w11 = textureLoad(wt, clamp(i + vec2<i32>(1, 1), lo, hi), 0);
    return mix(mix(w00, w10, a.x), mix(w01, w11, a.x), a.y);
}

// Rain multiplier from the wind's moisture, blended in by P.wind_moist (0 = off). Floored at
// 0.1: even the driest lee gets the odd storm, and zero rain would freeze erosion entirely.
fn wind_rain(w: vec4<f32>) -> f32 {
    return mix(1.0, max(w.w, 0.1), P.wind_moist);
}

// Unit wind direction (falls back to +x in dead calm) and strength.
fn wind_dir(w: vec4<f32>) -> vec2<f32> {
    let l = length(w.xy);
    if (l < 1e-4) {
        return vec2<f32>(1.0, 0.0);
    }
    return w.xy / l;
}

// ---- end common/wind.wgsl ----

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
