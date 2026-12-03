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
// ---- begin common/noise.wgsl ----
// Shared math for all Terraforge kernels.
// Integer hashing + value noise. Integer-only hashing matters: sin()-based hashes differ between
// Metal and Vulkan, and the baked stage is supposed to produce the same terrain on both.

fn hash_u32(x: u32) -> u32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

fn hash_cell(ix: i32, iy: i32, seed: u32) -> u32 {
    let a = bitcast<u32>(ix) * 0x27d4eb2du;
    let b = bitcast<u32>(iy) * 0x165667b1u;
    return hash_u32(a ^ b ^ (seed * 0x9e3779b9u));
}

fn rand01(ix: i32, iy: i32, seed: u32) -> f32 {
    // top 24 bits -> [0,1)
    return f32(hash_cell(ix, iy, seed) >> 8u) * (1.0 / 16777216.0);
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Value noise in [-1,1].
fn valnoise(px: f32, py: f32, seed: u32) -> f32 {
    let fx = floor(px);
    let fy = floor(py);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = fade(px - fx);
    let ty = fade(py - fy);
    let v00 = rand01(ix, iy, seed);
    let v10 = rand01(ix + 1, iy, seed);
    let v01 = rand01(ix, iy + 1, seed);
    let v11 = rand01(ix + 1, iy + 1, seed);
    let a = mix(v00, v10, tx);
    let b = mix(v01, v11, tx);
    return mix(a, b, ty) * 2.0 - 1.0;
}

// Fractal Brownian motion in roughly [-1,1].
fn fbm2(p: vec2<f32>, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    var amp = 1.0;
    var freq = 1.0;
    var norm = 0.0;
    var sum = 0.0;
    let n = min(octaves, 12u);
    for (var i = 0u; i < n; i = i + 1u) {
        sum = sum + amp * valnoise(p.x * freq, p.y * freq, seed + i * 1013u);
        norm = norm + amp;
        amp = amp * gain;
        freq = freq * lacunarity;
    }
    return sum / max(norm, 1e-6);
}

// Ridged multifractal in [0,1]; sharp crests, good for mountain ranges.
fn ridged2(p: vec2<f32>, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    var amp = 1.0;
    var freq = 1.0;
    var norm = 0.0;
    var sum = 0.0;
    var prev = 1.0;
    let n = min(octaves, 12u);
    for (var i = 0u; i < n; i = i + 1u) {
        var v = 1.0 - abs(valnoise(p.x * freq, p.y * freq, seed + i * 7919u));
        v = v * v;
        v = v * prev;
        sum = sum + amp * v;
        norm = norm + amp;
        prev = clamp(v * 1.5, 0.0, 1.0);
        amp = amp * gain;
        freq = freq * lacunarity;
    }
    return clamp(sum / max(norm, 1e-6), 0.0, 1.0);
}

// ---- end common/noise.wgsl ----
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
