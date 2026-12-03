// Paint one influence volume into the world layer mask. Dispatched over the volume's AABB only
// (origin + extent in mask texels), so placing a volume costs its area, not the volume count.
//
// mask = (rock w, cliff w, path w, path target delta). Combine is order-independent:
// rock/cliff take the max; path keeps the larger weight (with its delta), ties keep the old value.
// Reads mask_in, writes mask_out at the same texel; the host copies the AABB back into mask_in.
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

struct PaintParams {
    origin_x: u32,
    origin_y: u32,
    extent_x: u32,
    extent_y: u32,
    mask_size: u32,
    base_size: u32,
    reserved0: u32,
    reserved1: u32,
    mask_cell: f32,
    base_cell: f32,
    reserved2: f32,
    reserved3: f32,
    v0: vec4<f32>, // (x, y, z, shape 0 sphere / 1 box / 2 capsule A)
    v1: vec4<f32>, // (extents | radius | capsule B, falloff)
    v2: vec4<f32>, // (layer 1 rock / 2 cliff / 3 path, weight, path half-width, path depth)
    v3: vec4<f32>, // (path shoulder, 0, 0, 0)
};

@group(0) @binding(0) var<uniform> P: PaintParams;
@group(0) @binding(1) var base_state: texture_2d<f32>;
@group(0) @binding(2) var mask_in: texture_2d<f32>;
@group(0) @binding(3) var mask_out: texture_storage_2d<rgba16float, write>;

fn base_h(xz: vec2<f32>) -> f32 {
    let q = xz / P.base_cell - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let n = i32(P.base_size);
    let h00 = textureLoad(base_state, clamp_grid(i, n), 0).x;
    let h10 = textureLoad(base_state, clamp_grid(i + vec2<i32>(1, 0), n), 0).x;
    let h01 = textureLoad(base_state, clamp_grid(i + vec2<i32>(0, 1), n), 0).x;
    let h11 = textureLoad(base_state, clamp_grid(i + vec2<i32>(1, 1), n), 0).x;
    return mix(mix(h00, h10, a.x), mix(h01, h11, a.x), a.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.extent_x || gid.y >= P.extent_y) {
        return;
    }
    let t = vec2<u32>(P.origin_x, P.origin_y) + gid.xy;
    if (t.x >= P.mask_size || t.y >= P.mask_size) {
        return;
    }
    let p = vec2<i32>(t);
    var m = textureLoad(mask_in, p, 0);
    let xz = (vec2<f32>(t) + vec2<f32>(0.5)) * P.mask_cell;
    let h = base_h(xz);
    let layer = u32(P.v2.x);
    let fo = max(P.v1.w, 1e-3);
    let shape = u32(P.v0.w);

    if (layer == 3u) {
        let ab = P.v1.xz - P.v0.xz;
        let s = clamp(dot(xz - P.v0.xz, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
        let d = length(xz - (P.v0.xz + ab * s));
        let w = (1.0 - smoothstep(P.v2.z, P.v2.z + max(P.v3.x, 0.5), d)) * P.v2.y;
        if (w > m.z) {
            let target_h = base_h(P.v0.xz + ab * s) - P.v2.w;
            m = vec4<f32>(m.x, m.y, w, target_h - h);
        }
    } else {
        let pt = vec3<f32>(xz.x, h, xz.y);
        var w = 0.0;
        if (shape == 0u) {
            w = 1.0 - smoothstep(P.v1.x - fo, P.v1.x, length(pt - P.v0.xyz));
        } else {
            let q = abs(pt - P.v0.xyz) - P.v1.xyz;
            let sd = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
            w = 1.0 - smoothstep(-fo, 0.0, sd);
        }
        w = w * P.v2.y;
        if (layer == 1u) {
            m.x = max(m.x, w);
        } else if (layer == 2u) {
            m.y = max(m.y, w);
        }
    }
    textureStore(mask_out, p, m);
}
