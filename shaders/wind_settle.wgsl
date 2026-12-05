// Aeolian transport, pass 2: material lands wind_hop texels downwind of where it lifted (along
// the local wind field direction at the landing texel).
//
// Gather form: each texel loses its own lift and receives the lift field sampled (bilinearly)
// wind_hop texels upwind. Bilinear weights sum to 1, so mass is conserved away from the edges;
// material blowing off the upwind border is simply lost, nothing blows in from outside.
// Landed material is loose.
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/wind.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var lift: texture_2d<f32>;
@group(0) @binding(3) var state_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var wind: texture_2d<f32>; // wind field (coarse)

fn lift_at(q: vec2<i32>, n: i32) -> f32 {
    if (!in_grid(q, n)) {
        return 0.0;
    }
    return textureLoad(lift, q, 0).x;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);
    let own = textureLoad(lift, p, 0).xy;

    let src = vec2<f32>(p) - wind_dir(wind_at(wind, p)) * P.wind_hop; // local wind direction
    let f = floor(src);
    let a = src - f;
    let i = vec2<i32>(f);
    let land = mix(
        mix(lift_at(i, n), lift_at(i + vec2<i32>(1, 0), n), a.x),
        mix(lift_at(i + vec2<i32>(0, 1), n), lift_at(i + vec2<i32>(1, 1), n), a.x),
        a.y
    );
    let h = s.x - own.x + land;
    let l = max(s.w - own.y, 0.0) + land;
    textureStore(state_out, p, vec4<f32>(h, s.y, s.z, l));
}
