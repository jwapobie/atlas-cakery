// Virtual pipes, step 1: outflow flux to the 8 neighbours (4 axis + 4 diagonal pipes).
//
//   f_i' = max(0, f_i * keep + w_i * dt * A * g * dH_i / l),  A = pipe_area * l^2
//   scaled by K = min(1, water volume / (sum f' * dt)) so a cell never ships more than it has.
// w = 0.8 axis / 0.2 diagonal, the isotropic 9-point Laplacian (4:1), so a slope drains the
// same way whatever its direction. (The 4-pipe variant was removed: it staircased every flow.)
//
// Momentum (P.momentum > 0): classic pipes keep each pipe's own flux in place, so water has
// inertia per pipe but momentum never travels with the water (no u.grad(u) term). With momentum,
// the carried-over part comes from upstream instead: the cell velocity field (written by the
// previous erode_advect) is traced back by dt and sampled bilinearly, and that momentum
// (v * depth * l, m^3/s) is deposited over the pipes in the gravity-response pattern (see main;
// the vector sum is exactly the momentum). The carried-over flux is
// mix(f_prev, f_adv, momentum). Manning bed friction slows the carried-over part only:
//   f_prev *= 1 / (1 + dt * g * n^2 * |v| / h^(4/3))
//
// Open boundary: outside the grid the surface is this cell's bare terrain, so water at the edge
// drains off the map instead of piling up against an invisible wall.
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/pipes.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux_in: texture_2d<f32>;
@group(0) @binding(3) var flux_in_d: texture_2d<f32>; // diagonal pipes (UL, UR, DL, DR)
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
    var f0 = textureLoad(flux_in, p, 0);
    var g0 = textureLoad(flux_in_d, p, 0);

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
        if (dot(m, m) > 0.0) {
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
        }
        f0 = mix(f0, fa, P.momentum);
        g0 = mix(g0, fd, P.momentum);
    }

    let k = P.dt * P.pipe_area * P.cell * P.gravity; // dt * (pipe_area * l^2) * g / l
    // 4:1 axis:diagonal conductance on the head difference, the isotropic 9-point Laplacian
    // weights. The momentum deposit above uses the same pattern.
    let ka = k * 0.8;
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
    var g = vec4<f32>(
        max(0.0, g0.x * keep + kd * (H - surface_at(p + DIAG_UL, n, s.x))),
        max(0.0, g0.y * keep + kd * (H - surface_at(p + DIAG_UR, n, s.x))),
        max(0.0, g0.z * keep + kd * (H - surface_at(p + DIAG_DL, n, s.x))),
        max(0.0, g0.w * keep + kd * (H - surface_at(p + DIAG_DR, n, s.x)))
    );

    let total = f.x + f.y + f.z + f.w + g.x + g.y + g.z + g.w;
    let volume = max(s.y, 0.0) * P.cell * P.cell;
    if (total > 0.0) {
        let K = min(1.0, volume / (total * P.dt));
        f = f * K;
        g = g * K;
    }
    textureStore(flux_out, p, f);
    textureStore(flux_out_d, p, g);
}
