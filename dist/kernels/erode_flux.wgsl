// Virtual pipes, step 1: outflow flux to the 4 neighbours.
//
//   f_i' = max(0, f_i * (1 - damping) + dt * A * g * dH_i / l),  A = pipe_area * l^2
//   scaled by K = min(1, water volume / (sum f' * dt)) so a cell never ships more than it has.
//
// Momentum (P.momentum > 0): the classic pipe keeps each pipe's own flux in place, so water has
// inertia per pipe but momentum never travels with the water (no u.grad(u) term): flow at a bend
// forgets it was going straight. With momentum, the persisting part is taken from upstream instead,
// on the staggered face grid: the net flux through each face (Fx = p.R - (p+x).L, the momentum
// density hu times the face width) is traced back from the face centre by dt and sampled
// bilinearly from the surrounding faces of the same orientation. Both cells sharing a face compute
// the same value, so they agree on it. Sampling a cell-centred velocity instead decouples
// neighbouring cells into diagonal streaks. The flux that persists is mix(f_prev, f_adv, momentum).
// Manning friction then slows thin, fast water:
//   f_prev *= 1 / (1 + dt * g * n^2 * |v| / h^(4/3))   (carried-over part only)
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
    manning: f32, // Manning bed roughness n (s/m^(1/3)); 0 = off, only flux_damping // mean discharge in m^2/s that counts as fully wet; wetness ramps up from q_ref / 4
};

@group(0) @binding(0) var<uniform> P: ErosionParams;

// ---- end common/erosion_params.wgsl ----

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux_in: texture_2d<f32>;
@group(0) @binding(3) var vel: texture_2d<f32>; // (face flux +x, face flux +y, velocity) from the previous advect
@group(0) @binding(4) var flux_out: texture_storage_2d<rgba32float, write>;

fn mom_at(q: vec2<i32>, n: i32) -> vec4<f32> {
    return textureLoad(vel, clamp_grid(q, n), 0);
}

// Net flux through the x-face between i and i+(1,0) (+ = toward +x), and the y-face below i,
// precomputed by the previous erode_advect.
fn face_x(i: vec2<i32>, n: i32) -> f32 {
    if (i.x < 0 || i.x >= n - 1) {
        return 0.0;
    }
    return mom_at(i, n).x;
}
fn face_y(i: vec2<i32>, n: i32) -> f32 {
    if (i.y < 0 || i.y >= n - 1) {
        return 0.0;
    }
    return mom_at(i, n).y;
}

fn sample_x(src: vec2<f32>, n: i32) -> f32 {
    let q = src - vec2<f32>(0.5, 0.0);
    let fl = floor(q);
    let a = q - fl;
    let i = vec2<i32>(fl);
    return mix(mix(face_x(i, n), face_x(i + vec2<i32>(1, 0), n), a.x),
               mix(face_x(i + vec2<i32>(0, 1), n), face_x(i + vec2<i32>(1, 1), n), a.x), a.y);
}
fn sample_y(src: vec2<f32>, n: i32) -> f32 {
    let q = src - vec2<f32>(0.0, 0.5);
    let fl = floor(q);
    let a = q - fl;
    let i = vec2<i32>(fl);
    return mix(mix(face_y(i, n), face_y(i + vec2<i32>(1, 0), n), a.x),
               mix(face_y(i + vec2<i32>(0, 1), n), face_y(i + vec2<i32>(1, 1), n), a.x), a.y);
}

fn surface_at(q: vec2<i32>, n: i32, edge_terrain: f32) -> f32 {
    if (!in_grid(q, n)) {
        return edge_terrain;
    }
    let s = textureLoad(state_in, q, 0);
    return s.x + s.y;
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
    var f0 = textureLoad(flux_in, p, 0);
    if (P.momentum > 0.0) {
        // Trace every face with this cell's velocity: one load instead of five, and the faces are
        // within half a texel of the centre.
        let pc = vec2<f32>(p);
        var back = mom_at(p, n).zw * (P.dt / P.cell);
        let bl = length(back);
        if (bl > 1.0) {
            back = back / bl;
        }
        let l = sample_x(pc + vec2<f32>(-0.5, 0.0) - back, n);
        let r = sample_x(pc + vec2<f32>(0.5, 0.0) - back, n);
        let t = sample_y(pc + vec2<f32>(0.0, -0.5) - back, n);
        let b = sample_y(pc + vec2<f32>(0.0, 0.5) - back, n);
        // Outflow pipes take the outgoing sign of each face's advected net flux.
        let fadv = vec4<f32>(max(-l, 0.0), max(r, 0.0), max(-t, 0.0), max(b, 0.0));
        f0 = mix(f0, fadv, P.momentum);
    }

    let k = P.dt * P.pipe_area * P.cell * P.gravity; // dt * (pipe_area * l^2) * g / l
    var keep = 1.0 - P.flux_damping;
    if (P.manning > 0.0) {
        // Bed friction on the carried-over momentum only (gravity still pushes freely each step),
        // so flow settles at the Manning terminal velocity instead of stalling. Implicit in speed.
        let h = max(s.y, 0.01);
        let speed = (f0.x + f0.y + f0.z + f0.w) / (P.cell * h);
        keep = keep / (1.0 + P.dt * P.gravity * P.manning * P.manning * speed / pow(h, 4.0 / 3.0));
    }
    var f = vec4<f32>(
        max(0.0, f0.x * keep + k * (H - surface_at(p + DIR_L, n, s.x))),
        max(0.0, f0.y * keep + k * (H - surface_at(p + DIR_R, n, s.x))),
        max(0.0, f0.z * keep + k * (H - surface_at(p + DIR_T, n, s.x))),
        max(0.0, f0.w * keep + k * (H - surface_at(p + DIR_B, n, s.x)))
    );

    let total = f.x + f.y + f.z + f.w;
    let volume = max(s.y, 0.0) * P.cell * P.cell;
    if (total > 0.0) {
        f = f * min(1.0, volume / (total * P.dt));
    }
    textureStore(flux_out, p, f);
}
