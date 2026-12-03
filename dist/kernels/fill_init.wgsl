// Depression fill (Planchon–Darboux), gather form. Init pass; see fill_step.wgsl for the iteration.
//
// W is the spill surface: the lowest surface >= terrain on which every texel has a strictly
// descending path (by at least eps per metre) to the map edge.
//   fill_init: W = terrain on the border, +BIG inside
//   fill_step: W' = max(h, min(W, min_n(W_n + eps * dist)))
// W only ever decreases and the fixpoint is unique, so the result does not depend on dispatch
// order or on how many extra iterations run after convergence. `changed` is set when any texel
// moved, so the host can stop early; it is a termination hint only, never part of the result.
// ---- begin common/fill_params.wgsl ----
// Params shared by fill_init and fill_step (manifest paramSets.fill).

struct FillParams {
    size: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    cell: f32,
    eps_slope: f32,
    big: f32,
    reserved3: f32,
};

@group(0) @binding(0) var<uniform> P: FillParams;

// ---- end common/fill_params.wgsl ----

@group(0) @binding(1) var terrain: texture_2d<f32>;
@group(0) @binding(2) var fill_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let last = P.size - 1u;
    let h = textureLoad(terrain, p, 0).x;
    var w = P.big;
    if (gid.x == 0u || gid.y == 0u || gid.x == last || gid.y == last) {
        w = h;
    }
    textureStore(fill_out, p, vec4<f32>(w, 0.0, 0.0, 0.0));
}

