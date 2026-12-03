// Stage 1 of the baked base: seeded height field.
// Gather-only, one texel in -> one texel out. Portability rules (see docs/00-architecture.md):
//   - no push constants: everything lives in P at binding 0
//   - integer hashing only (Metal and Vulkan have to agree)
//   - writes only its own texel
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

struct BaseHeightParams {
    size: u32,
    seed: u32,
    octaves: u32,
    flags: u32,
    world_size: f32,
    amplitude: f32,
    frequency: f32,
    lacunarity: f32,
    gain: f32,
    ridge_mix: f32,
    warp_strength: f32,
    sea_level: f32,
    tilt: f32,
    tilt_dir_x: f32,
    tilt_dir_y: f32,
    continent: f32,
    continent_freq: f32,
    plateau: f32,
    plateau_step: f32,
    plateau_sharp: f32,
};

@group(0) @binding(0) var<uniform> P: BaseHeightParams;
@group(0) @binding(1) var height_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }

    let size_f = f32(P.size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / size_f;
    // Cells are world-scaled so features keep their size when the texel count changes.
    let p0 = uv * P.frequency;

    // Two-octave domain warp, one per axis, separate seeds.
    let warp = vec2<f32>(
        fbm2(p0 + vec2<f32>(1.7, 9.2), P.seed + 101u, 3u, 2.02, 0.5),
        fbm2(p0 + vec2<f32>(8.3, 2.8), P.seed + 202u, 3u, 2.02, 0.5)
    );
    let p = p0 + warp * P.warp_strength;

    let f = fbm2(p, P.seed, P.octaves, P.lacunarity, P.gain);
    let r = ridged2(p, P.seed + 7u, P.octaves, P.lacunarity, P.gain);

    let blended = mix(f * 0.5 + 0.5, r, P.ridge_mix);

    // Soft basin floor: a smooth max(x, 0) instead of a hard clamp, so lowlands keep a gentle
    // slope and water can drain instead of pooling on a perfectly flat plain.
    let sea = clamp(P.sea_level, 0.0, 0.95);
    let x = (blended - sea) / (1.0 - sea);
    let k = 0.06;
    let e = 0.5 * (x + sqrt(x * x + k * k));
    // Low rolling hills everywhere, so no region is flat before erosion.
    let hills = fbm2(p * 3.1 + vec2<f32>(4.1, 7.7), P.seed + 303u, 4u, 2.0, 0.5) * 0.5 + 0.5;
    var relief = pow(e, 1.35) + 0.05 * hills;

    // Continent mask: very low frequency, scales relief so there are broad lowlands and uplands
    // instead of one uniform mountain field. Lowlands keep 35% of their relief.
    let c = fbm2(uv * P.continent_freq + vec2<f32>(3.3, 1.9), P.seed + 505u, 3u, 2.0, 0.5) * 0.5 + 0.5;
    let mask = clamp(mix(1.0, smoothstep(0.3, 0.7, c), P.continent), 0.0, 1.0);
    relief = relief * mix(0.35, 1.0, mask);

    // Regional tilt: the whole field falls toward the edge the tilt direction points at, so most
    // noise basins open toward that coast and drainage reaches the map edge.
    let ramp = 0.5 - dot(uv - vec2<f32>(0.5), vec2<f32>(P.tilt_dir_x, P.tilt_dir_y));
    var height = (relief + P.tilt * ramp) * P.amplitude;

    // Plateau: terrace the height into flat benches with steep risers (caprock mesas).
    if (P.plateau > 0.0) {
        let st = max(P.plateau_step, 0.5);
        let q = height / st;
        let fl = floor(q);
        let riser = smoothstep(P.plateau_sharp, 1.0, q - fl);
        height = mix(height, (fl + riser) * st, P.plateau);
    }

    textureStore(height_out, gid.xy, vec4<f32>(height, 0.0, 0.0, 0.0));
}
