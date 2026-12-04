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
