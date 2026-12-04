// Moisture accumulator for the vegetation pass. Runs every few steps of the finest level and sums
// (water depth, unit outflow discharge) per texel, so derive_material sees where water *usually*
// is, not a single snapshot: a dry riverbank between pulses still reads as wet ground.
// Gather-only: one texel in, one out; ping-pongs moist_in -> moist_out.
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/pipes.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var flux_d: texture_2d<f32>;
@group(0) @binding(4) var moist_in: texture_2d<f32>;
@group(0) @binding(5) var moist_out: texture_storage_2d<rg32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let w = textureLoad(state_in, p, 0).y;
    // Outflow only (no neighbour gathers): m^3/s through the cell's faces / cell width = m^2/s.
    let q = outflow(flux, flux_d, p) / P.cell;
    let m = textureLoad(moist_in, p, 0).xy;
    textureStore(moist_out, p, vec4<f32>(m.x + w, m.y + q, 0.0, 0.0));
}
