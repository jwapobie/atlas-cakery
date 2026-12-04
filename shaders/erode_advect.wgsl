// Virtual pipes, step 3: carry suspended sediment with the water, evaporate, and apply
// hillslope transport (talus + creep).
//
// Hillslope transport is fused in here instead of being its own pass: this pass does not move
// height otherwise, so reading neighbour heights from state_in is exactly what a separate pass
// would see, and it saves a full read+write of the state every step.
//
// Semi-Lagrangian: each texel looks back along its own velocity by dt and bilinearly samples
// the sediment there. Gather-only. The backtrace is clamped to one texel so it stays local.
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/biome.wgsl"
//#include "common/material.wgsl"
//#include "common/pipes.wgsl"
//#include "common/thermal.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var ground: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> MATS: array<vec4<f32>>;
@group(0) @binding(5) var state_out: texture_storage_2d<rgba32float, write>;
// Momentum state for the next erode_flux: (net flux through this cell's +x face, through its +y
// face, cell velocity x, y). Written here because net_flow already loads the neighbour fluxes;
// f16 is plenty for a carried-over momentum estimate and halves the gather bandwidth.
@group(0) @binding(6) var vel_out: texture_storage_2d<rgba16float, write>;

fn sed_at(q: vec2<i32>, n: i32) -> f32 {
    return textureLoad(state_in, clamp_grid(q, n), 0).z;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);

    let v = velocity(net_flow(flux, p, n), s.y, P.cell, P.max_speed);
    if (P.momentum > 0.0) {
        let fc = flux_at(flux, p, n);
        let fx = select(0.0, fc.y - flux_at(flux, p + DIR_R, n).x, p.x < n - 1);
        let fy = select(0.0, fc.w - flux_at(flux, p + DIR_B, n).z, p.y < n - 1);
        textureStore(vel_out, p, vec4<f32>(fx, fy, v));
    }
    var back = v * (P.dt / P.cell);
    let bl = length(back);
    if (bl > 1.0) {
        back = back / bl;
    }
    let src = vec2<f32>(p) - back;
    let f0 = floor(src);
    let a = src - f0;
    let i = vec2<i32>(f0);
    let s00 = sed_at(i, n);
    let s10 = sed_at(i + vec2<i32>(1, 0), n);
    let s01 = sed_at(i + vec2<i32>(0, 1), n);
    let s11 = sed_at(i + vec2<i32>(1, 1), n);
    let sed = mix(mix(s00, s10, a.x), mix(s01, s11, a.x), a.y);

    let w = s.y * max(1.0 - P.evaporation * P.dt, 0.0);
    let hs = hillslope(state_in, ground, p, n, s.x, s.w, textureLoad(ground, p, 0).y, biome_texel(p));
    textureStore(state_out, p, vec4<f32>(s.x + hs.x, w, sed, max(s.w + hs.y, 0.0)));
}
