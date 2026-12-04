// Material cache: the per-texel output the realtime layers and renderers read.
//   r = surface material id / 255, g = loose depth / 8 m, b = water depth / 4 m, a = biome id / 255
// rgba8unorm because 8-bit storage in WebGPU means rgba8*; ids fit in a byte.
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/biome.wgsl"
//#include "common/material.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var ground: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> MATS: array<vec4<f32>>;
@group(0) @binding(4) var mat_out: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let s = textureLoad(state_in, p, 0);
    let b = biome_texel(p);
    let m = surface_material(s.x, s.w, textureLoad(ground, p, 0).y, b);
    textureStore(mat_out, p, vec4<f32>(f32(m) / 255.0, clamp(s.w / 8.0, 0.0, 1.0), clamp(s.y / 4.0, 0.0, 1.0), f32(b) / 255.0));
}
