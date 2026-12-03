// Hillslope transport, gather form. Needs grid.wgsl and erosion_params.wgsl.
//
// Two terms on the height channel of `st`:
//   talus slumping: every neighbour pair exchanges max(0, |h_a - h_b| - talus * dist) downhill
//   creep:          linear diffusion (4-neighbour Laplacian), damps grid-scale rills
// Both are antisymmetric pairwise exchanges, so material is conserved and the result does not
// depend on dispatch order. Returns the height change for texel p.
fn hillslope_dh(st: texture_2d<f32>, p: vec2<i32>, n: i32, h: f32) -> f32 {
    var talus_dh = 0.0;
    var lap = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = p + vec2<i32>(dx, dy);
            if (!in_grid(q, n)) {
                continue;
            }
            let hn = textureLoad(st, q, 0).x;
            var d = P.cell;
            if (dx != 0 && dy != 0) {
                d = P.cell * 1.41421356;
            } else {
                lap = lap + (hn - h);
            }
            let t = P.talus * d;
            talus_dh = talus_dh + max(hn - h - t, 0.0) - max(h - hn - t, 0.0);
        }
    }
    // 1/16 keeps the explicit talus update stable with 8 neighbours; creep <= 0.25 likewise.
    return talus_dh * (P.thermal_rate * 0.0625) + lap * P.creep;
}
