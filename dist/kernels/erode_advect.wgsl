// Virtual pipes, step 3: carry suspended sediment with the water, evaporate, and apply
// hillslope transport (talus + creep).
//
// Hillslope transport is fused in here instead of being its own pass: this pass does not move
// height otherwise, so reading neighbour heights from state_in is exactly what a separate pass
// would see, and it saves a full read+write of the state every step.
//
// Semi-Lagrangian: each texel looks back along its own velocity by dt and bilinearly samples
// the sediment there. Gather-only. The backtrace is clamped to one texel so it stays local.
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
// One parameter block shared by every per-step bake kernel (erode_*).
// Field order must match manifest.json paramSets.erosion; tools/build-shaders.mjs checks it.
// Units: metres, seconds. Constant for a whole level, so the host uploads it once per level.

struct ErosionParams {
    size: u32,
    seed: u32,
    flags: u32,
    reserved: u32,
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
};

@group(0) @binding(0) var<uniform> P: ErosionParams;

// ---- end common/erosion_params.wgsl ----
// ---- begin common/pipes.wgsl ----
// Virtual-pipe helpers shared by erode_water and erode_advect. Needs grid.wgsl.

fn flux_at(fl: texture_2d<f32>, q: vec2<i32>, n: i32) -> vec4<f32> {
    if (!in_grid(q, n)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(fl, q, 0);
}

// Net volumetric flow through a cell along x and y (m^3/s), averaged over its two faces.
// Inflow from the left neighbour is its R pipe, from the right neighbour its L pipe, etc.
fn net_flow(fl: texture_2d<f32>, p: vec2<i32>, n: i32) -> vec2<f32> {
    let f = flux_at(fl, p, n);
    let fl_l = flux_at(fl, p + DIR_L, n);
    let fl_r = flux_at(fl, p + DIR_R, n);
    let fl_t = flux_at(fl, p + DIR_T, n);
    let fl_b = flux_at(fl, p + DIR_B, n);
    return vec2<f32>(
        (fl_l.y - f.x + f.y - fl_r.x) * 0.5,
        (fl_t.w - f.z + f.w - fl_b.z) * 0.5
    );
}

// Total inflow into p from its 4 neighbours (m^3/s).
fn inflow(fl: texture_2d<f32>, p: vec2<i32>, n: i32) -> f32 {
    return flux_at(fl, p + DIR_L, n).y
        + flux_at(fl, p + DIR_R, n).x
        + flux_at(fl, p + DIR_T, n).w
        + flux_at(fl, p + DIR_B, n).z;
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
// Hillslope transport, gather form. Needs grid.wgsl and erosion_params.wgsl.
//
// Two terms on the height channel of `st`:
//   talus slumping: every neighbour pair exchanges max(0, |h_a - h_b| - talus * dist) downhill
//   creep:          linear diffusion (4-neighbour Laplacian), damps grid-scale rills
// Both are antisymmetric pairwise exchanges, so material is conserved and the result does not
// depend on dispatch order. Returns the height change for texel p.
fn hillslope_dh(st: texture_2d<f32>, p: vec2<i32>, n: i32, h: f32) -> f32 {
    var talus_dh = 0.0;
    var lap = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = p + vec2<i32>(dx, dy);
            if (!in_grid(q, n)) {
                continue;
            }
            let hn = textureLoad(st, q, 0).x;
            var d = P.cell;
            if (dx != 0 && dy != 0) {
                d = P.cell * 1.41421356;
            } else {
                lap = lap + (hn - h);
            }
            let t = P.talus * d;
            talus_dh = talus_dh + max(hn - h - t, 0.0) - max(h - hn - t, 0.0);
        }
    }
    // 1/16 keeps the explicit talus update stable with 8 neighbours; creep <= 0.25 likewise.
    return talus_dh * (P.thermal_rate * 0.0625) + lap * P.creep;
}

// ---- end common/thermal.wgsl ----

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var state_out: texture_storage_2d<rgba32float, write>;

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

    let v = velocity(net_flow(flux, p, n), s.y, P.cell, P.max_speed);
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
    let h = s.x + hillslope_dh(state_in, p, n, s.x);
    textureStore(state_out, p, vec4<f32>(h, w, sed, s.w));
}
