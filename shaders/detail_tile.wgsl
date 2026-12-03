// Realtime detail layer: one tile of higher-density terrain on top of the baked cache.
//
// Pure function of (cache, volumes, tile placement): no state, no sim, so a host can evaluate any
// tile at any time in any order (D4). World coordinates run 0..base_size*base_cell on x and z,
// with base texel i centred at (i + 0.5) * base_cell.
//
// Layers come from the world layer mask painted by paint_volume.wgsl, sampled bilinearly, so the
// per-texel cost does not depend on how many volumes were placed:
//   mask = (rock w, cliff w, path w, path target height delta)
// Layer settings are per layer (P.rock_*, P.cliff_*). Fixed order: rock noise (rock surfaces
// only), cliff terraces, path (flatten to the painted target, material -> P.path_material).
// Output: (height, material id, packed weights r + g*256 + b*65536 in 0..255 each, 0).
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"

struct DetailParams {
    res: u32,
    base_size: u32,
    mask_size: u32,
    seed: u32,
    path_material: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    tile_x: f32,
    tile_z: f32,
    tile_size: f32,
    base_cell: f32,
    mask_cell: f32,
    rock_amp: f32,
    rock_freq: f32,
    cliff_step: f32,
    cliff_sharp: f32,
    reserved3: f32,
    reserved4: f32,
    reserved5: f32,
};

@group(0) @binding(0) var<uniform> P: DetailParams;
@group(0) @binding(1) var base_state: texture_2d<f32>;
@group(0) @binding(2) var base_mat: texture_2d<f32>;
@group(0) @binding(3) var mask: texture_2d<f32>;
@group(0) @binding(4) var tile_out: texture_storage_2d<rgba32float, write>;

fn base_h(i: vec2<i32>) -> f32 {
    return textureLoad(base_state, clamp_grid(i, i32(P.base_size)), 0).x;
}

fn catmull(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2
    );
}

// Interpolating bicubic, so the tile agrees with the cache at base texel centres.
fn height_at(xz: vec2<f32>) -> f32 {
    let q = xz / P.base_cell - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let wx = catmull(a.x);
    let wy = catmull(a.y);
    var acc = 0.0;
    for (var y = 0; y < 4; y = y + 1) {
        var row = 0.0;
        for (var x = 0; x < 4; x = x + 1) {
            row = row + wx[x] * base_h(i + vec2<i32>(x - 1, y - 1));
        }
        acc = acc + wy[y] * row;
    }
    return acc;
}

fn material_at(xz: vec2<f32>) -> u32 {
    let i = vec2<i32>(floor(xz / P.base_cell));
    let m = textureLoad(base_mat, clamp_grid(i, i32(P.base_size)), 0).x;
    return u32(round(m * 255.0));
}

// Bilinear fraction of rock (not loose, not special) around xz, so rock-only layers fade in over a
// base texel instead of stepping at 2 m texel edges.
fn rock_frac(xz: vec2<f32>) -> f32 {
    let q = xz / P.base_cell - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    var r = vec4<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let m = u32(round(textureLoad(base_mat, clamp_grid(i + o, i32(P.base_size)), 0).x * 255.0));
        r[k] = select(0.0, 1.0, m != 0u && m < P.path_material);
    }
    return mix(mix(r.x, r.y, a.x), mix(r.z, r.w, a.x), a.y);
}

fn mask_at(xz: vec2<f32>) -> vec4<f32> {
    let q = xz / P.mask_cell - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let n = i32(P.mask_size);
    let m00 = textureLoad(mask, clamp_grid(i, n), 0);
    let m10 = textureLoad(mask, clamp_grid(i + vec2<i32>(1, 0), n), 0);
    let m01 = textureLoad(mask, clamp_grid(i + vec2<i32>(0, 1), n), 0);
    let m11 = textureLoad(mask, clamp_grid(i + vec2<i32>(1, 1), n), 0);
    return mix(mix(m00, m10, a.x), mix(m01, m11, a.x), a.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.res || gid.y >= P.res) {
        return;
    }
    let texel = P.tile_size / f32(P.res);
    let xz = vec2<f32>(P.tile_x, P.tile_z) + (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * texel;
    var h = height_at(xz);
    var mat = material_at(xz);
    let m = mask_at(xz);

    // Rock noise: only where the cache says rock (sediment stays smooth).
    let wr = clamp(m.x, 0.0, 1.0) * rock_frac(xz);
    if (wr > 0.0) {
        let n = ridged2(xz * P.rock_freq, P.seed + 31u, 5u, 2.1, 0.5) - 0.35;
        h = h + wr * P.rock_amp * n;
    }
    // Cliff terraces: quantise height into steps with a steep riser.
    let wc = clamp(m.y, 0.0, 1.0);
    if (wc > 0.0) {
        let st = max(P.cliff_step, 0.1);
        let q = h / st;
        let fl = floor(q);
        let riser = smoothstep(clamp(P.cliff_sharp, 0.0, 0.98), 1.0, q - fl);
        h = mix(h, (fl + riser) * st, wc);
    }
    // Path: flatten toward the painted target (base + delta); the core becomes gravel.
    let wp = clamp(m.z, 0.0, 1.0);
    if (wp > 0.0) {
        h = mix(h, height_at(xz) + m.w, wp);
        if (wp > 0.97) {
            mat = P.path_material;
        }
    }
    let packed = floor(wr * 255.0 + 0.5) + floor(wc * 255.0 + 0.5) * 256.0 + floor(wp * 255.0 + 0.5) * 65536.0;
    textureStore(tile_out, gid.xy, vec4<f32>(h, f32(mat), packed, 0.0));
}
