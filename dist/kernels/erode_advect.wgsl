// Virtual pipes, step 3: carry suspended sediment with the water, evaporate, and apply
// hillslope transport (talus + creep).
//
// Hillslope transport is fused in here instead of being its own pass: this pass does not move
// height otherwise, so reading neighbour heights from state_in is exactly what a separate pass
// would see, and it saves a full read+write of the state every step.
//
// Semi-Lagrangian: each texel looks back along its own velocity by dt and bilinearly samples
// the sediment there. Gather-only. The backtrace is clamped to one texel so it stays local.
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
// ---- begin common/pipes.wgsl ----
// Virtual-pipe helpers shared by erode_water, erode_advect and moist_accum. Needs grid.wgsl and
// erosion_params.wgsl.
//
// Pipes: 4 axis pipes in one rgba32float flux texture (L, R, T, B) and 4 diagonal pipes in a
// second one (UL, UR, DL, DR). Diagonals make diagonal flow a straight line instead of an x/y
// staircase (with only 4 pipes, momentum stretched the staircase into right-angle bends).
// A pipe's flux moves water by its direction vector d (unnormalised: diagonals travel sqrt(2) l),
// so velocity sums f * d.

const DIAG_UL = vec2<i32>(-1, -1);
const DIAG_UR = vec2<i32>(1, -1);
const DIAG_DL = vec2<i32>(-1, 1);
const DIAG_DR = vec2<i32>(1, 1);

fn flux_at(fl: texture_2d<f32>, q: vec2<i32>, n: i32) -> vec4<f32> {
    if (!in_grid(q, n)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(fl, q, 0);
}

// Net volumetric flow through a cell (m^3/s along x and y), averaged over what leaves and what
// arrives. Inflow from the left neighbour is its R pipe, from the right neighbour its L pipe, etc.
fn net_flow(fl: texture_2d<f32>, fd: texture_2d<f32>, p: vec2<i32>, n: i32) -> vec2<f32> {
    let f = flux_at(fl, p, n);
    let fl_l = flux_at(fl, p + DIR_L, n);
    let fl_r = flux_at(fl, p + DIR_R, n);
    let fl_t = flux_at(fl, p + DIR_T, n);
    let fl_b = flux_at(fl, p + DIR_B, n);
    var flow = vec2<f32>(
        (fl_l.y - f.x + f.y - fl_r.x) * 0.5,
        (fl_t.w - f.z + f.w - fl_b.z) * 0.5
    );
    let g = flux_at(fd, p, n);
    // Out along each diagonal, plus in from the opposite neighbour's pipe pointing at p.
    let out_v = vec2<f32>(DIAG_UL) * g.x + vec2<f32>(DIAG_UR) * g.y + vec2<f32>(DIAG_DL) * g.z + vec2<f32>(DIAG_DR) * g.w;
    let in_v = vec2<f32>(DIAG_DR) * flux_at(fd, p + DIAG_UL, n).w
        + vec2<f32>(DIAG_DL) * flux_at(fd, p + DIAG_UR, n).z
        + vec2<f32>(DIAG_UR) * flux_at(fd, p + DIAG_DL, n).y
        + vec2<f32>(DIAG_UL) * flux_at(fd, p + DIAG_DR, n).x;
    flow = flow + 0.5 * (out_v + in_v);
    return flow;
}

// Total inflow into p from its neighbours (m^3/s).
fn inflow(fl: texture_2d<f32>, fd: texture_2d<f32>, p: vec2<i32>, n: i32) -> f32 {
    var i = flux_at(fl, p + DIR_L, n).y
        + flux_at(fl, p + DIR_R, n).x
        + flux_at(fl, p + DIR_T, n).w
        + flux_at(fl, p + DIR_B, n).z;
    i = i + flux_at(fd, p + DIAG_UL, n).w
        + flux_at(fd, p + DIAG_UR, n).z
        + flux_at(fd, p + DIAG_DL, n).y
        + flux_at(fd, p + DIAG_DR, n).x;
    
    return i;
}

// Total outflow from p (m^3/s).
fn outflow(fl: texture_2d<f32>, fd: texture_2d<f32>, p: vec2<i32>) -> f32 {
    let f = textureLoad(fl, p, 0);
    var o = f.x + f.y + f.z + f.w;
    let g = textureLoad(fd, p, 0);
    o = o + g.x + g.y + g.z + g.w;
    
    return o;
}

// Water velocity (m/s) from net flow and mean depth, clamped to max_speed.
fn velocity(flow: vec2<f32>, depth: f32, cell: f32, max_speed: f32) -> vec2<f32> {
    let v = flow / (cell * max(depth, 1e-3));
    let sp = length(v);
    if (sp > max_speed) {
        return v * (max_speed / sp);
    }
    return v;
}

// ---- end common/pipes.wgsl ----
// ---- begin common/thermal.wgsl ----
// Hillslope transport, gather form. Needs grid, erosion_params, noise, material and pipes (flag).
//
// Two terms on height:
//   talus slumping: every neighbour pair exchanges max(0, |h_a - h_b| - talus_pair * dist) downhill,
//                   talus_pair = P.talus * talus of the *higher* texel's surface material
//   creep:          linear diffusion (4-neighbour Laplacian), damps grid-scale rills. Per pair it
//                   is scaled by the higher texel's bedrock creep factor (MATS .w; 0 for caprock)
//                   unless it has loose cover: bare hard rock does not creep, soil does.
// Both terms are antisymmetric per pair (both texels pick the same "higher" texel, so they agree on
// talus_pair), so material is conserved and the result does not depend on dispatch order.
// Moved material is loose: gains add to L, losses come out of L first, then bedrock.
// Returns (dh, dL) for texel p.
fn hillslope(st: texture_2d<f32>, gr: texture_2d<f32>, p: vec2<i32>, n: i32, h: f32, l: f32, warp: f32, b: u32) -> vec2<f32> {
    let my_mat = surface_material(h, l, warp, b);
    let my_talus = MATS[my_mat].y;
    let my_cap = biome_row(b, 7u).y > 0.0;
    let my_creep = mix(MATS[my_mat].w, 1.0, clamp(l / 0.5, 0.0, 1.0));
    var gain = 0.0;
    var loss = 0.0;
    var lap = 0.0;
    // Creep uses the isotropic 9-point Laplacian (axis 2/3, diagonal 1/6); the 4-neighbour one
    // smooths x/y-aligned features fastest.
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = p + vec2<i32>(dx, dy);
            if (!in_grid(q, n)) {
                continue;
            }
            let sn = textureLoad(st, q, 0);
            let hn = sn.x;
            // Pair creep factor from the higher texel (both texels agree). Only cap biomes have
            // rock with factor < 1, so elsewhere skip the neighbour's strata lookup.
            var cf = 1.0;
            var bq = b;
            if ((P.flags & FLAG_CAP_BIOMES) != 0u) {
                bq = ground_biome(gr, q);
            }
            if (my_cap || biome_row(bq, 7u).y > 0.0) {
                if (hn > h) {
                    let mq = surface_material(hn, sn.w, textureLoad(gr, q, 0).y, bq);
                    cf = mix(MATS[mq].w, 1.0, clamp(sn.w / 0.5, 0.0, 1.0));
                } else {
                    cf = my_creep;
                }
            }
            var d = P.cell;
            if (dx != 0 && dy != 0) {
                d = P.cell * 1.41421356;
                lap = lap + (hn - h) * (1.0 / 6.0) * cf;
                
            } else {
                lap = lap + (hn - h) * (2.0 / 3.0) * cf;
            }
            if (hn > h) {
                // Cheap reject first: MATS[0] (loose) has the lowest talus by convention, so if the
                // drop is under that, no material can slump; skips the strata lookup on most texels.
                if (hn - h > P.talus * MATS[0].y * d) {
                    let tn = MATS[surface_material(hn, sn.w, textureLoad(gr, q, 0).y, ground_biome(gr, q))].y;
                    gain = gain + max(hn - h - P.talus * tn * d, 0.0);
                }
            } else {
                loss = loss + max(h - hn - P.talus * my_talus * d, 0.0);
            }
        }
    }
    // 1/16 keeps the explicit talus update stable with 8 neighbours; creep <= 0.25 likewise.
    let k = P.thermal_rate * 0.0625;
    let creep = lap * P.creep;
    let g = gain * k + max(creep, 0.0);
    let o = loss * k + max(-creep, 0.0);
    let dl = g - min(o, l + g);
    return vec2<f32>(g - o, dl);
}

// ---- end common/thermal.wgsl ----

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var flux_d: texture_2d<f32>; // diagonal pipes
@group(0) @binding(4) var ground: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> MATS: array<vec4<f32>>;
@group(0) @binding(6) var state_out: texture_storage_2d<rgba32float, write>;
// Cell velocity for the next erode_flux (momentum). f16 is plenty for a carried-over estimate.
@group(0) @binding(7) var vel_out: texture_storage_2d<rgba16float, write>;

fn sed_at(q: vec2<i32>, n: i32) -> f32 {
    return textureLoad(state_in, clamp_grid(q, n), 0).z;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);

    let v = velocity(net_flow(flux, flux_d, p, n), s.y, P.cell, P.max_speed);
    if (P.momentum > 0.0) {
        textureStore(vel_out, p, vec4<f32>(v, 0.0, 0.0));
    }
    var back = v * (P.dt / P.cell);
    let bl = length(back);
    if (bl > 1.0) {
        back = back / bl;
    }
    let src = vec2<f32>(p) - back;
    let f0 = floor(src);
    let a = src - f0;
    let i = vec2<i32>(f0);
    let s00 = sed_at(i, n);
    let s10 = sed_at(i + vec2<i32>(1, 0), n);
    let s01 = sed_at(i + vec2<i32>(0, 1), n);
    let s11 = sed_at(i + vec2<i32>(1, 1), n);
    let sed = mix(mix(s00, s10, a.x), mix(s01, s11, a.x), a.y);

    let w = s.y * max(1.0 - P.evaporation * P.dt, 0.0);
    let hs = hillslope(state_in, ground, p, n, s.x, s.w, textureLoad(ground, p, 0).y, ground_biome(ground, p));
    textureStore(state_out, p, vec4<f32>(s.x + hs.x, w, sed, max(s.w + hs.y, 0.0)));
}
