// Wind field lookup. Needs erosion_params.wgsl (P.size, P.wind_res).
//
// The wind lives on a fixed coarse grid (P.wind_res², written by wind_field.wgsl): per texel
// (wind vector, |v| <= ~1 in units of the full wind strength; moisture carried 0..1; rain factor).
// Rain factor = local rain-out relative to saturated air on flat ground, so 1 at the wet map edge,
// > 1 where air is forced uphill, < 1 in rain shadows and the dried-out interior.
// Fine kernels sample it bilinearly at their texel.

fn wind_at(wt: texture_2d<f32>, p: vec2<i32>) -> vec4<f32> {
    let r = i32(P.wind_res);
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / f32(P.size);
    let q = uv * f32(r) - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let lo = vec2<i32>(0);
    let hi = vec2<i32>(r - 1);
    let w00 = textureLoad(wt, clamp(i, lo, hi), 0);
    let w10 = textureLoad(wt, clamp(i + vec2<i32>(1, 0), lo, hi), 0);
    let w01 = textureLoad(wt, clamp(i + vec2<i32>(0, 1), lo, hi), 0);
    let w11 = textureLoad(wt, clamp(i + vec2<i32>(1, 1), lo, hi), 0);
    return mix(mix(w00, w10, a.x), mix(w01, w11, a.x), a.y);
}

// Rain multiplier from the wind's moisture, blended in by P.wind_moist (0 = off). Floored at
// 0.1: even the driest lee gets the odd storm, and zero rain would freeze erosion entirely.
fn wind_rain(w: vec4<f32>) -> f32 {
    return mix(1.0, max(w.w, 0.1), P.wind_moist);
}

// Unit wind direction (falls back to +x in dead calm) and strength.
fn wind_dir(w: vec4<f32>) -> vec2<f32> {
    let l = length(w.xy);
    if (l < 1e-4) {
        return vec2<f32>(1.0, 0.0);
    }
    return w.xy / l;
}
