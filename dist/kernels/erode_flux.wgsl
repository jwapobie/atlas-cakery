// Virtual pipes, step 1: outflow flux to the 4 (or, with PIPES8, 8) neighbours.
//
//   f_i' = max(0, f_i * keep + w_i * dt * A * g * dH_i / l),  A = pipe_area * l^2
//   scaled by K = min(1, water volume / (sum f' * dt)) so a cell never ships more than it has.
// 4 pipes: w = 1. 8 pipes: w = 0.8 axis / 0.2 diagonal, the isotropic 9-point Laplacian (4:1)
// scaled to keep the total conductance, so a slope drains the same way whatever its direction.
//
// Momentum (P.momentum > 0): classic pipes keep each pipe's own flux in place, so water has
// inertia per pipe but momentum never travels with the water (no u.grad(u) term). With momentum,
// the carried-over part comes from upstream instead: the cell velocity field (written by the
// previous erode_advect) is traced back by dt and sampled bilinearly, and that momentum
// (v * depth * l, m^3/s) is split D-infinity style between the two pipes bracketing its direction
// (exact decomposition, so the net momentum vector is preserved). The carried-over flux is
// mix(f_prev, f_adv, momentum). Manning bed friction slows the carried-over part only:
//   f_prev *= 1 / (1 + dt * g * n^2 * |v| / h^(4/3))
//
// Open boundary: outside the grid the surface is this cell's bare terrain, so water at the edge
// drains off the map instead of piling up against an invisible wall.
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
    wind_dir_x: f32,
    wind_dir_y: f32,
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
};

@group(0) @binding(0) var<uniform> P: ErosionParams;

// ---- end common/erosion_params.wgsl ----
// ---- begin common/pipes.wgsl ----
// Virtual-pipe helpers shared by erode_water, erode_advect and moist_accum. Needs grid.wgsl and
// erosion_params.wgsl (P.flags).
//
// Pipes: 4 axis pipes in one rgba32float flux texture (L, R, T, B), plus, with PIPES8, 4 diagonal
// pipes in a second one (UL, UR, DL, DR). Diagonals make diagonal flow a straight line instead of
// an x/y staircase; without them, momentum stretches the staircase into right-angle bends.
// A pipe's flux moves water by its direction vector d (unnormalised: diagonals travel sqrt(2) l),
// so velocity sums f * d.

const PIPES8: u32 = 2u; // P.flags bit
const DIAG_UL = vec2<i32>(-1, -1);
const DIAG_UR = vec2<i32>(1, -1);
const DIAG_DL = vec2<i32>(-1, 1);
const DIAG_DR = vec2<i32>(1, 1);

fn pipes8() -> bool {
    return (P.flags & PIPES8) != 0u;
}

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
    if (pipes8()) {
        let g = flux_at(fd, p, n);
        // Out along each diagonal, plus in from the opposite neighbour's pipe pointing at p.
        let out_v = vec2<f32>(DIAG_UL) * g.x + vec2<f32>(DIAG_UR) * g.y + vec2<f32>(DIAG_DL) * g.z + vec2<f32>(DIAG_DR) * g.w;
        let in_v = vec2<f32>(DIAG_DR) * flux_at(fd, p + DIAG_UL, n).w
            + vec2<f32>(DIAG_DL) * flux_at(fd, p + DIAG_UR, n).z
            + vec2<f32>(DIAG_UR) * flux_at(fd, p + DIAG_DL, n).y
            + vec2<f32>(DIAG_UL) * flux_at(fd, p + DIAG_DR, n).x;
        flow = flow + 0.5 * (out_v + in_v);
    }
    return flow;
}

// Total inflow into p from its neighbours (m^3/s).
fn inflow(fl: texture_2d<f32>, fd: texture_2d<f32>, p: vec2<i32>, n: i32) -> f32 {
    var i = flux_at(fl, p + DIR_L, n).y
        + flux_at(fl, p + DIR_R, n).x
        + flux_at(fl, p + DIR_T, n).w
        + flux_at(fl, p + DIR_B, n).z;
    if (pipes8()) {
        i = i + flux_at(fd, p + DIAG_UL, n).w
            + flux_at(fd, p + DIAG_UR, n).z
            + flux_at(fd, p + DIAG_DL, n).y
            + flux_at(fd, p + DIAG_DR, n).x;
    }
    return i;
}

// Total outflow from p (m^3/s).
fn outflow(fl: texture_2d<f32>, fd: texture_2d<f32>, p: vec2<i32>) -> f32 {
    let f = textureLoad(fl, p, 0);
    var o = f.x + f.y + f.z + f.w;
    if (pipes8()) {
        let g = textureLoad(fd, p, 0);
        o = o + g.x + g.y + g.z + g.w;
    }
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
@group(0) @binding(2) var flux_in: texture_2d<f32>;
@group(0) @binding(3) var flux_in_d: texture_2d<f32>; // diagonal pipes (UL, UR, DL, DR), PIPES8 only
@group(0) @binding(4) var vel: texture_2d<f32>; // cell velocity (m/s) from the previous erode_advect
@group(0) @binding(5) var flux_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var flux_out_d: texture_storage_2d<rgba32float, write>;

fn surface_at(q: vec2<i32>, n: i32, edge_terrain: f32) -> f32 {
    if (!in_grid(q, n)) {
        return edge_terrain;
    }
    let s = textureLoad(state_in, q, 0);
    return s.x + s.y;
}

fn vel_at(q: vec2<i32>, n: i32) -> vec2<f32> {
    return textureLoad(vel, clamp_grid(q, n), 0).xy;
}

// Pipe direction k (0..7, counter-clockwise from +x in texel space where +y is "down"/B):
// R, DR, B, DL, L, UL, T, UR. Unnormalised: diagonals have length sqrt(2).
fn pipe_dir(k: u32) -> vec2<f32> {
    switch (k & 7u) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(1.0, 1.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(-1.0, 1.0); }
        case 4u: { return vec2<f32>(-1.0, 0.0); }
        case 5u: { return vec2<f32>(-1.0, -1.0); }
        case 6u: { return vec2<f32>(0.0, -1.0); }
        default: { return vec2<f32>(1.0, -1.0); }
    }
}

// Add amount a to pipe k of the (axis, diagonal) pair.
fn add_pipe(fa: ptr<function, vec4<f32>>, fd: ptr<function, vec4<f32>>, k: u32, a: f32) {
    switch (k & 7u) {
        case 0u: { (*fa).y += a; }
        case 1u: { (*fd).w += a; }
        case 2u: { (*fa).w += a; }
        case 3u: { (*fd).z += a; }
        case 4u: { (*fa).x += a; }
        case 5u: { (*fd).x += a; }
        case 6u: { (*fa).z += a; }
        default: { (*fd).y += a; }
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);
    let H = s.x + s.y;
    let eight = pipes8();
    var f0 = textureLoad(flux_in, p, 0);
    var g0 = vec4<f32>(0.0);
    if (eight) {
        g0 = textureLoad(flux_in_d, p, 0);
    }

    if (P.momentum > 0.0) {
        let v = vel_at(p, n);
        var back = v * (P.dt / P.cell);
        let bl = length(back);
        if (bl > 1.0) {
            back = back / bl;
        }
        let src = vec2<f32>(p) - back;
        let fl = floor(src);
        let a = src - fl;
        let i = vec2<i32>(fl);
        let vu = mix(mix(vel_at(i, n), vel_at(i + vec2<i32>(1, 0), n), a.x),
                     mix(vel_at(i + vec2<i32>(0, 1), n), vel_at(i + vec2<i32>(1, 1), n), a.x), a.y);
        let m = vu * max(s.y, 0.0) * P.cell; // momentum as a flow vector, m^3/s
        var fa = vec4<f32>(0.0);
        var fd = vec4<f32>(0.0);
        if (eight && dot(m, m) > 0.0) {
            // Deposit momentum in the same pattern a surface slope along m would push water:
            // pipe k gets c_k * max(0, m.o_k) (o_k = neighbour offset, c = 0.8 axis / 0.2 diagonal).
            // That response is isotropic (vector sum (0.8 + 0.4)|m| along m at every angle, and the
            // same spread), whereas a 2-pipe D-inf split sends exact 8-direction flow to one
            // neighbour only: those channels stayed sharpest and rivers locked onto the 8 axes.
            let mh = normalize(m);
            let sc = length(m) / 1.2;
            for (var j = 0u; j < 8u; j++) {
                let o = pipe_dir(j);
                let c = select(0.8, 0.2, (j & 1u) == 1u);
                add_pipe(&fa, &fd, j, sc * c * max(dot(mh, o), 0.0));
            }
        } else if (dot(m, m) > 0.0) {
            // Bracketing pipes: sectors of 45 degrees (8 pipes) or 90 degrees (4 pipes).
            let ang = atan2(m.y, m.x); // -pi..pi, counter-clockwise in texel space
            let sstep = select(2u, 1u, eight);
            let sector_f = floor((ang + 6.28318531) / (0.78539816 * f32(sstep)));
            let k0 = (u32(sector_f) * sstep) & 7u;
            let k1 = (k0 + sstep) & 7u;
            let d0 = pipe_dir(k0);
            let d1 = pipe_dir(k1);
            // m = alpha d0 + beta d1, alpha, beta >= 0.
            let det = d0.x * d1.y - d0.y * d1.x;
            let alpha = max((m.x * d1.y - m.y * d1.x) / det, 0.0);
            let beta = max((d0.x * m.y - d0.y * m.x) / det, 0.0);
            add_pipe(&fa, &fd, k0, alpha);
            add_pipe(&fa, &fd, k1, beta);
        }
        f0 = mix(f0, fa, P.momentum);
        g0 = mix(g0, fd, P.momentum);
    }

    let k = P.dt * P.pipe_area * P.cell * P.gravity; // dt * (pipe_area * l^2) * g / l
    // 8 pipes: 4:1 axis:diagonal conductance on the head difference, the isotropic 9-point
    // Laplacian weights. The momentum deposit above uses the same pattern.
    let ka = select(k, k * 0.8, eight);
    let kd = k * 0.2;
    var keep = 1.0 - P.flux_damping;
    if (P.manning > 0.0) {
        // Bed friction on the carried-over momentum only (gravity still pushes freely each step),
        // so flow settles at the Manning terminal velocity instead of stalling. Implicit in speed.
        let h = max(s.y, 0.01);
        // Vector speed of the carried flow (a per-pipe volume sum would read diagonal flow as slower).
        let fv = vec2<f32>(f0.y - f0.x, f0.w - f0.z) + vec2<f32>(g0.y + g0.w - g0.x - g0.z, g0.z + g0.w - g0.x - g0.y);
        let speed = length(fv) / (P.cell * h);
        keep = keep / (1.0 + P.dt * P.gravity * P.manning * P.manning * speed / pow(h, 4.0 / 3.0));
    }
    var f = vec4<f32>(
        max(0.0, f0.x * keep + ka * (H - surface_at(p + DIR_L, n, s.x))),
        max(0.0, f0.y * keep + ka * (H - surface_at(p + DIR_R, n, s.x))),
        max(0.0, f0.z * keep + ka * (H - surface_at(p + DIR_T, n, s.x))),
        max(0.0, f0.w * keep + ka * (H - surface_at(p + DIR_B, n, s.x)))
    );
    var g = vec4<f32>(0.0);
    if (eight) {
        g = vec4<f32>(
            max(0.0, g0.x * keep + kd * (H - surface_at(p + DIAG_UL, n, s.x))),
            max(0.0, g0.y * keep + kd * (H - surface_at(p + DIAG_UR, n, s.x))),
            max(0.0, g0.z * keep + kd * (H - surface_at(p + DIAG_DL, n, s.x))),
            max(0.0, g0.w * keep + kd * (H - surface_at(p + DIAG_DR, n, s.x)))
        );
    }

    let total = f.x + f.y + f.z + f.w + g.x + g.y + g.z + g.w;
    let volume = max(s.y, 0.0) * P.cell * P.cell;
    if (total > 0.0) {
        let K = min(1.0, volume / (total * P.dt));
        f = f * K;
        g = g * K;
    }
    textureStore(flux_out, p, f);
    if (eight) {
        textureStore(flux_out_d, p, g);
    }
}
