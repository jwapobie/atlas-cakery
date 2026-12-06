// Moisture accumulator for the vegetation pass. Runs every few steps of the finest level and sums
// (water depth, unit outflow discharge) per texel, so derive_material sees where water *usually*
// is, not a single snapshot: a dry riverbank between pulses still reads as wet ground.
// It also tracks ground disturbance: the sum of |height change| between samples (erosion,
// deposition, slides). Ground that keeps moving (active fans, channel beds, scree) cannot hold
// vegetation; settled deposits can.
// Gather-only: one texel in, one out; ping-pongs moist_in -> moist_out. last_h and dist are
// read-write in place (same texel only). last_h holds height + LAST_H_OFFSET so 0 means "no
// sample yet" (the textures start zeroed).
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

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var flux_d: texture_2d<f32>;
@group(0) @binding(4) var moist_in: texture_2d<f32>;
@group(0) @binding(5) var moist_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(6) var last_h: texture_storage_2d<r32float, read_write>;
@group(0) @binding(7) var dist: texture_storage_2d<r32float, read_write>;

const LAST_H_OFFSET: f32 = 10000.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let s = textureLoad(state_in, p, 0);
    // Outflow only (no neighbour gathers): m^3/s through the cell's faces / cell width = m^2/s.
    let q = outflow(flux, flux_d, p) / P.cell;
    let m = textureLoad(moist_in, p, 0).xy;
    textureStore(moist_out, p, vec4<f32>(m.x + s.y, m.y + q, 0.0, 0.0));
    let hl = textureLoad(last_h, p).x;
    if (hl != 0.0) {
        let d = textureLoad(dist, p).x;
        textureStore(dist, p, vec4<f32>(d + abs(s.x + LAST_H_OFFSET - hl), 0.0, 0.0, 0.0));
    }
    textureStore(last_h, p, vec4<f32>(s.x + LAST_H_OFFSET, 0.0, 0.0, 0.0));
}
