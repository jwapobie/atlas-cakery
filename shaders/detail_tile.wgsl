// Realtime detail layer: one tile of higher-density terrain on top of the baked cache.
//
// Pure function of (cache, volumes, tile placement): no state, no sim, so a host can evaluate any
// tile at any time in any order (D4). World coordinates run 0..base_size*base_cell on x and z,
// with base texel i centred at (i + 0.5) * base_cell.
//
// Volumes are a storage buffer, 4 vec4 per record (all vec4 so WGSL, std430 and C# agree):
//   v0 = (x, y, z, shape)    shape 0 sphere, 1 box, 2 capsule (x,y,z = end A)
//   v1 = (ex, ey, ez, falloff) box half-extents / sphere radius in ex / capsule end B; falloff in m
//   v2 = (layer, weight, a, b)
//   v3 = (c, d, seed, 0)
// Layers: 1 rock_noise (a = amplitude m, b = frequency 1/m; rock surfaces only)
//         2 cliff      (a = step height m, b = sharpness 0..1)
//         3 path       (a = half-width m, b = depth m, c = shoulder m; material -> P.path_material)
// Volumes apply in list order. Output: (height, material id, total layer weight, 0).
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"

struct DetailParams {
    res: u32,
    base_size: u32,
    volume_count: u32,
    seed: u32,
    path_material: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    tile_x: f32,
    tile_z: f32,
    tile_size: f32,
    base_cell: f32,
};

@group(0) @binding(0) var<uniform> P: DetailParams;
@group(0) @binding(1) var base_state: texture_2d<f32>;
@group(0) @binding(2) var base_mat: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> VOL: array<vec4<f32>>;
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

// Distance from p to segment ab (xz) and the segment parameter.
fn seg_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    return vec2<f32>(length(p - (a + ab * t)), t);
}

// Shape weight in 0..1 with a linear-ish smooth falloff band at the boundary.
fn volume_weight(v: u32, p: vec3<f32>) -> f32 {
    let v0 = VOL[v * 4u];
    let v1 = VOL[v * 4u + 1u];
    let fo = max(v1.w, 1e-3);
    let shape = u32(v0.w);
    if (shape == 0u) {
        let d = length(p - v0.xyz);
        return 1.0 - smoothstep(v1.x - fo, v1.x, d);
    }
    if (shape == 1u) {
        let q = abs(p - v0.xyz) - v1.xyz; // > 0 outside along an axis
        let outside = length(max(q, vec3<f32>(0.0)));
        let inside = min(max(q.x, max(q.y, q.z)), 0.0);
        return 1.0 - smoothstep(-fo, 0.0, outside + inside);
    }
    // capsule: footprint only, width comes from the layer (path half-width + shoulder)
    return 1.0;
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
    let h0 = h;
    var wsum = 0.0;

    for (var v = 0u; v < P.volume_count; v = v + 1u) {
        let v0 = VOL[v * 4u];
        let v1 = VOL[v * 4u + 1u];
        let v2 = VOL[v * 4u + 2u];
        let v3 = VOL[v * 4u + 3u];
        let layer = u32(v2.x);
        let p = vec3<f32>(xz.x, h0, xz.y);
        var w = volume_weight(v, p) * v2.y;
        let vseed = P.seed ^ u32(v3.z);

        if (layer == 1u) {
            // Rock noise: only where the cache says rock (sediment stays smooth), and not on paths
            // laid by earlier volumes.
            w = w * rock_frac(xz);
            if (w > 0.0 && mat != P.path_material) {
                let n = ridged2(xz * v2.w, vseed + 31u, 5u, 2.1, 0.5) - 0.35;
                h = h + w * v2.z * n;
            } else {
                w = 0.0;
            }
        } else if (layer == 2u) {
            // Cliff terraces: quantise height into steps with a steep riser.
            if (w > 0.0) {
                let step = max(v2.z, 0.1);
                let s = h / step;
                let fl = floor(s);
                let k = clamp(v2.w, 0.0, 0.98);
                let riser = smoothstep(k, 1.0, s - fl);
                h = mix(h, (fl + riser) * step, w);
            }
        } else if (layer == 3u) {
            // Path along segment A-B: flat across, follows the terrain along its length.
            let sd = seg_dist(xz, v0.xz, v1.xz);
            let half_w = v2.z;
            let shoulder = max(v3.x, 0.5);
            let pw = 1.0 - smoothstep(half_w, half_w + shoulder, sd.x);
            w = pw * v2.y;
            if (w > 0.0) {
                let centre = mix(v0.xz, v1.xz, sd.y);
                let target_h = height_at(centre) - v2.w;
                h = mix(h, target_h, w);
                if (sd.x < half_w) {
                    mat = P.path_material;
                }
            }
        }
        wsum = wsum + w;
    }

    textureStore(tile_out, gid.xy, vec4<f32>(h, f32(mat), wsum, 0.0));
}
