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
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"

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
