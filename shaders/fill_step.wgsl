// Depression fill (Planchon–Darboux), gather form. One iteration.
//
// W is the spill surface: the lowest surface >= terrain on which every texel has a strictly
// descending path (by at least eps per metre) to the map edge.
//   fill_init: W = terrain on the border, +BIG inside
//   fill_step: W' = max(h, min(W, min_n(W_n + eps * dist)))
// W only ever decreases and the fixpoint is unique, so the result does not depend on dispatch
// order or on how many extra iterations run after convergence. `changed` is set when any texel
// moved, so the host can stop early; it is a termination hint only, never part of the result.
//#include "common/grid.wgsl"
//#include "common/fill_params.wgsl"

@group(0) @binding(1) var terrain: texture_2d<f32>;
@group(0) @binding(2) var fill_in: texture_2d<f32>;
@group(0) @binding(3) var fill_out: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var<storage, read_write> changed: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let h = textureLoad(terrain, p, 0).x;
    let w0 = textureLoad(fill_in, p, 0).x;
    var w = w0;
    if (w > h) {
        let e = P.eps_slope * P.cell;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let q = p + vec2<i32>(dx, dy);
                if (!in_grid(q, n)) {
                    continue;
                }
                var d = e;
                if (dx != 0 && dy != 0) {
                    d = e * 1.41421356;
                }
                w = min(w, textureLoad(fill_in, q, 0).x + d);
            }
        }
        w = max(w, h);
    }
    if (w != w0) {
        atomicMax(&changed, 1u);
    }
    textureStore(fill_out, p, vec4<f32>(w, 0.0, 0.0, 0.0));
}
