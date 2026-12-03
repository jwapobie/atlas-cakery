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
