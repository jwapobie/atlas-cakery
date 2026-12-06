// Moisture accumulator for the vegetation pass. Runs every few steps of the finest level and sums
// (water depth, unit outflow discharge) per texel, so derive_material sees where water *usually*
// is, not a single snapshot: a dry riverbank between pulses still reads as wet ground.
// It also tracks ground disturbance: the sum of |height change| between samples (erosion,
// deposition, slides). Ground that keeps moving (active fans, channel beds, scree) cannot hold
// vegetation; settled deposits can.
// Gather-only: one texel in, one out; ping-pongs moist_in -> moist_out. last_h and dist are
// read-write in place (same texel only). last_h holds height + LAST_H_OFFSET so 0 means "no
// sample yet" (the textures start zeroed).
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/pipes.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var flux_d: texture_2d<f32>;
@group(0) @binding(4) var moist_in: texture_2d<f32>;
@group(0) @binding(5) var moist_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(6) var last_h: texture_storage_2d<r32float, read_write>;
@group(0) @binding(7) var dist: texture_storage_2d<r32float, read_write>;

const LAST_H_OFFSET: f32 = 10000.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let s = textureLoad(state_in, p, 0);
    // Outflow only (no neighbour gathers): m^3/s through the cell's faces / cell width = m^2/s.
    let q = outflow(flux, flux_d, p) / P.cell;
    let m = textureLoad(moist_in, p, 0).xy;
    textureStore(moist_out, p, vec4<f32>(m.x + s.y, m.y + q, 0.0, 0.0));
    let hl = textureLoad(last_h, p).x;
    if (hl != 0.0) {
        let d = textureLoad(dist, p).x;
        textureStore(dist, p, vec4<f32>(d + abs(s.x + LAST_H_OFFSET - hl), 0.0, 0.0, 0.0));
    }
    textureStore(last_h, p, vec4<f32>(s.x + LAST_H_OFFSET, 0.0, 0.0, 0.0));
}
