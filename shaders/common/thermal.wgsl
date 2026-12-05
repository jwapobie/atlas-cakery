// Hillslope transport, gather form. Needs grid, erosion_params, noise, material and pipes (flag).
//
// Two terms on height:
//   talus slumping: every neighbour pair exchanges max(0, |h_a - h_b| - talus_pair * dist) downhill,
//                   talus_pair = P.talus * talus of the *higher* texel's surface material
//   creep:          linear diffusion (4-neighbour Laplacian), damps grid-scale rills
// Both terms are antisymmetric per pair (both texels pick the same "higher" texel, so they agree on
// talus_pair), so material is conserved and the result does not depend on dispatch order.
// Moved material is loose: gains add to L, losses come out of L first, then bedrock.
// Returns (dh, dL) for texel p.
fn hillslope(st: texture_2d<f32>, gr: texture_2d<f32>, p: vec2<i32>, n: i32, h: f32, l: f32, warp: f32, b: u32) -> vec2<f32> {
    let my_talus = MATS[surface_material(h, l, warp, b)].y;
    var gain = 0.0;
    var loss = 0.0;
    var lap = 0.0;
    // Isotropic mode (8 pipes): creep uses the isotropic 9-point Laplacian (axis 2/3, diagonal
    // 1/6) instead of the 4-neighbour one, which smooths x/y-aligned features fastest.
    let iso = pipes8();
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = p + vec2<i32>(dx, dy);
            if (!in_grid(q, n)) {
                continue;
            }
            let sn = textureLoad(st, q, 0);
            let hn = sn.x;
            var d = P.cell;
            if (dx != 0 && dy != 0) {
                d = P.cell * 1.41421356;
                if (iso) {
                    lap = lap + (hn - h) * (1.0 / 6.0);
                }
            } else {
                lap = lap + (hn - h) * select(1.0, 2.0 / 3.0, iso);
            }
            if (hn > h) {
                // Cheap reject first: MATS[0] (loose) has the lowest talus by convention, so if the
                // drop is under that, no material can slump; skips the strata lookup on most texels.
                if (hn - h > P.talus * MATS[0].y * d) {
                    let tn = MATS[surface_material(hn, sn.w, textureLoad(gr, q, 0).y, biome_texel(q))].y;
                    gain = gain + max(hn - h - P.talus * tn * d, 0.0);
                }
            } else {
                loss = loss + max(h - hn - P.talus * my_talus * d, 0.0);
            }
        }
    }
    // 1/16 keeps the explicit talus update stable with 8 neighbours; creep <= 0.25 likewise.
    let k = P.thermal_rate * 0.0625;
    let creep = lap * P.creep;
    let g = gain * k + max(creep, 0.0);
    let o = loss * k + max(-creep, 0.0);
    let dl = g - min(o, l + g);
    return vec2<f32>(g - o, dl);
}
