// Material cache: the per-texel output the realtime layers and renderers read.
//   mat_out: r = surface material id / 255, g = loose depth / 8 m, b = water depth / 4 m, a = biome id / 255
//   veg_out: r = ground cover 0..1, g = tree cover 0..1, b = soil moisture 0..1, a = bare material id / 255
// rgba8unorm because 8-bit storage in WebGPU means rgba8*; ids fit in a byte.
//
// Vegetation is decided here, after the sim, as continuous cover rather than a yes/no:
//   soil moisture = rain multiplier (incl. the wind's moisture) x how much water the soil holds
//                   (thin soil holds half; full at 2x the biome's min soil)
//                   + 2 x river wetness (time-averaged discharge, distance-weighted over P.riparian m)
//                   + 0.8 x sheet flow (local mean discharge: hollows and footslopes collect runoff)
//   cover = water(moisture vs the biome min moisture, a wide ramp from 0 to 1.3x)
//         x soil(loose depth vs min soil: thin soil gives sparse cover, not none)
//         x slope(fades past max slope) x height(down to 0.3 of itself over ~170 m below the treeline)
//         x standing water(lakes, channel beds) x stability(ground disturbance and how close
//           loose ground sits to its angle of repose: active fans and scree stay bare)
//         x patchiness (~60 m fBm), so edges break into clumps instead of contour lines.
// Trees (row 6.w = tree material, row 7.w = cover threshold) take over where cover is high.
// The material id is the dominant layer (trees > 0.5, else cover > 0.5 -> the biome's ground
// cover material) so the detail layers keep working; renderers blend with veg_out.
// Snow comes last and overrides rock and vegetation: a texel is snow when it is above its snowline
//   line = snow_line - snow_moist * (rain mult - 1) - snow_aspect * northness + 30 m jitter
// and its slope is under snow_slope (steep faces shed snow and stay bare). Rain multiplier already
// carries the biome's climate, so wet mountains get low snowlines and dry mesas rarely any.
// Northness = how much the slope faces map -y (toward texel row 0), scaled by steepness: shaded
// faces hold snow lower down.
// Static: nothing here feeds back into the sim.
//#include "common/noise.wgsl"
//#include "common/grid.wgsl"
//#include "common/erosion_params.wgsl"
//#include "common/biome.wgsl"
//#include "common/material.wgsl"
//#include "common/wind.wgsl"

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var ground: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> MATS: array<vec4<f32>>;
@group(0) @binding(4) var moist: texture_2d<f32>; // (sum water depth, sum discharge) over the samples
@group(0) @binding(5) var mat_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var wind: texture_2d<f32>; // wind field: rain factor scales moisture
@group(0) @binding(7) var dist: texture_2d<f32>; // summed |height change| between moisture samples
@group(0) @binding(8) var veg_out: texture_storage_2d<rgba8unorm, write>;

fn h_at(q: vec2<i32>, n: i32) -> f32 {
    return textureLoad(state_in, clamp_grid(q, n), 0).x;
}

// Wetness 0..1 near p: max over a 5x5 stencil spanning +-riparian metres, fading with distance.
fn wetness_near(p: vec2<i32>, n: i32) -> f32 {
    let stride = max(1, i32(round(P.riparian / (2.0 * P.cell))));
    let reach = f32(stride) * 2.0 * 1.41421356 + 1.0;
    var wet = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let q = clamp_grid(p + vec2<i32>(dx, dy) * stride, n);
            let qm = textureLoad(moist, q, 0).y * P.moist_norm;
            let fall = 1.0 - length(vec2<f32>(f32(dx), f32(dy)) * f32(stride)) / reach;
            wet = max(wet, smoothstep(0.25 * P.q_ref, P.q_ref, qm) * fall);
        }
    }
    return wet;
}

// Vegetation rules blended across Voronoi cell borders (rows 5-7 by the same distance weights as
// the height blend, over VEG_EDGE lattice units, on a lightly noise-warped position), so cover
// fades between biomes instead of switching along straight cell edges. Material ids can't blend:
// the ground cover material comes from the heaviest biome, the tree material from the heaviest
// biome that has trees, and tree_w = share of the weight that has trees.
const VEG_EDGE: f32 = 0.35;
struct VegRule {
    r5: vec4<f32>, // (ground cover material, min soil, max slope, treeline)
    r6: vec4<f32>, // (min moisture, max mean water, -, tree material)
    tree_cover: f32,
    tree_w: f32,
    rain: f32, // blended biome rain multiplier (the sim's ground.x steps at cell borders)
};

fn veg_rule(p: vec2<i32>, wpos: vec2<f32>) -> VegRule {
    var out: VegRule;
    if (P.biome_count <= 1u) {
        out.r5 = biome_row(0u, 5u);
        out.r6 = biome_row(0u, 6u);
        out.tree_cover = biome_row(0u, 7u).w;
        out.tree_w = select(0.0, 1.0, out.r6.w > 0.5);
        out.rain = biome_row(0u, 1u).y;
        return out;
    }
    let warp = vec2<f32>(valnoise(wpos.x / 300.0, wpos.y / 300.0, P.seed + 9041u), valnoise(wpos.x / 300.0, wpos.y / 300.0, P.seed + 9043u));
    let q = ((vec2<f32>(p) + vec2<f32>(0.5)) / f32(P.size)) * f32(P.biome_grid) + 0.08 * warp;
    let c0 = vec2<i32>(floor(q));
    var dist: array<f32, 9>;
    var d1 = 1e9;
    for (var k = 0; k < 9; k = k + 1) {
        let c = c0 + vec2<i32>(k % 3 - 1, k / 3 - 1);
        dist[k] = length(q - biome_seed(c));
        d1 = min(d1, dist[k]);
    }
    var ws = 0.0;
    var wt = 0.0;
    var best = 0.0;
    var best_t = 0.0;
    var r5 = vec4<f32>(0.0);
    var r6 = vec4<f32>(0.0);
    var tc = 0.0;
    var rain = 0.0;
    var gmat = 0.0;
    var tmat = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        let w = 1.0 - smoothstep(0.0, VEG_EDGE, dist[k] - d1);
        if (w <= 0.0) {
            continue;
        }
        let b = biome_cell(c0 + vec2<i32>(k % 3 - 1, k / 3 - 1));
        let a5 = biome_row(b, 5u);
        let a6 = biome_row(b, 6u);
        r5 = r5 + w * a5;
        r6 = r6 + w * a6;
        rain = rain + w * biome_row(b, 1u).y;
        ws = ws + w;
        if (w > best) {
            best = w;
            gmat = a5.x;
        }
        if (a6.w > 0.5) {
            wt = wt + w;
            tc = tc + w * biome_row(b, 7u).w;
            if (w > best_t) {
                best_t = w;
                tmat = a6.w;
            }
        }
    }
    out.r5 = vec4<f32>(gmat, r5.yzw / ws);
    out.r6 = vec4<f32>(r6.xyz / ws, tmat);
    out.tree_cover = select(0.0, tc / max(wt, 1e-6), wt > 0.0);
    out.tree_w = wt / ws;
    out.rain = rain / ws;
    return out;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);
    var g = textureLoad(ground, p, 0);
    let b = ground_biome(ground, p);
    let wpos0 = (vec2<f32>(p) + vec2<f32>(0.5)) * P.cell;
    let rule = veg_rule(p, wpos0);
    // Rain multiplier incl. the wind's moisture, with the biome climate blended across borders.
    g.x = g.x / max(biome_row(b, 1u).y, 1e-3) * rule.rain * wind_rain(wind_at(wind, p));
    var m = surface_material(s.x, s.w, g.y, b);

    let wpos = (vec2<f32>(p) + vec2<f32>(0.5)) * P.cell;
    let j = valnoise(wpos.x / 25.0, wpos.y / 25.0, P.seed + 9001u); // -1..1, shared edge jitter
    let gx = (h_at(p + DIR_R, n) - h_at(p + DIR_L, n)) / (2.0 * P.cell);
    let gy = (h_at(p + DIR_B, n) - h_at(p + DIR_T, n)) / (2.0 * P.cell);
    let slope = sqrt(gx * gx + gy * gy);

    let bare = m;
    let veg = rule.r5; // (ground cover material, min soil, max slope, treeline)
    let vm = rule.r6;  // (min moisture, max mean water, -, tree material)
    let tr = rule.tree_cover; // tree cover threshold
    var cover = 0.0;
    var trees = 0.0;
    var soil_m = 0.0;
    if (P.moist_norm > 0.0) {
        let mean_w = textureLoad(moist, p, 0).x * P.moist_norm;
        let mean_q = textureLoad(moist, p, 0).y * P.moist_norm;
        let disturb = textureLoad(dist, p, 0).x * P.moist_norm; // m moved per sample
        let wet = wetness_near(p, n);
        let sheet = smoothstep(0.02 * P.q_ref, 0.25 * P.q_ref, mean_q);
        let soil_min = max(veg.y, 0.02);
        let hold = smoothstep(0.0, 2.0 * soil_min, s.w);
        let moisture = g.x * (0.5 + 0.5 * hold) + 2.0 * wet + 0.8 * sheet;
        soil_m = clamp(moisture / 2.5, 0.0, 1.0);
        let clump = 0.7 * fbm2(wpos / 60.0, P.seed + 9013u, 3u, 2.0, 0.5) + 0.3 * j; // -1..1
        let mmin = vm.x * (1.0 + 0.2 * clump);
        let f_water = smoothstep(0.0, 1.3 * mmin, moisture); // semi-arid ground still holds sparse dry grass
        // Thin soil still carries some cover (grass on a few cm, cracks in bare rock).
        let f_soil = 0.4 + 0.6 * smoothstep(0.0, soil_min, s.w);
        let f_slope = 1.0 - smoothstep(veg.z, 1.8 * veg.z, slope);
        // Above the treeline only sparse alpine cover remains (snow takes over higher up).
        let f_height = 1.0 - 0.7 * smoothstep(veg.w - 170.0, veg.w + 30.0, s.x + 40.0 * j);
        let f_pond = 1.0 - smoothstep(0.4 * vm.y, 1.4 * vm.y, mean_w);
        // Unstable ground: steady erosion/deposition, worst on loose slopes near repose (live scree).
        let repose = MATS[0].y; // loose talus tan
        // Only loose ground counts: bedrock still lowering under the sim is not a moving surface.
        let shaky = select(0.0, disturb * (1.0 + 2.0 * smoothstep(0.6 * repose, repose, slope)), s.w > P.loose_min);
        let f_stable = 1.0 - smoothstep(0.2 * P.veg_disturb, P.veg_disturb, shaky);
        let site = f_water * f_slope * f_height * f_pond * f_stable; // everything but soil depth
        cover = site * f_soil;
        cover = clamp(cover * (1.0 + 0.35 * clump), 0.0, 1.0);
        if (veg.x < 0.5) {
            cover = 0.0;
        }
        if (vm.w > 0.5 && tr > 0.0) {
            // Stands thin out into scattered trees over a wide band, broken up by ~20 m clumps.
            let stand = valnoise(wpos.x / 20.0, wpos.y / 20.0, P.seed + 9029u);
            // Roots reach into cracks: trees care less about soil depth than ground cover does,
            // so wet rocky ground carries open woodland instead of hard-edged soil-pocket stands.
            let tsite = site * (0.75 + 0.25 * f_soil) * (1.0 + 0.35 * clump);
            trees = smoothstep(tr - 0.1, tr + 0.4, tsite * (0.8 + 0.2 * soil_m) + 0.15 * clump + 0.2 * stand);
            trees = trees * smoothstep(0.1, 0.9, rule.tree_w + 0.15 * stand);
        }
        if (trees > 0.5) {
            m = u32(vm.w + 0.5);
        } else if (cover > 0.5 + 0.1 * j) {
            m = u32(veg.x + 0.5);
        }
    }

    if (P.snow_material > 0u) {
        let north = select(0.0, gy / slope, slope > 1e-4) * min(slope * 3.0, 1.0);
        let line = P.snow_line - P.snow_moist * (g.x - 1.0) - P.snow_aspect * north + 30.0 * j;
        if (s.x >= line && slope <= P.snow_slope * (1.0 + 0.15 * j)) {
            m = P.snow_material;
        }
    }
    if (m == P.snow_material && P.snow_material > 0u) {
        cover = 0.0;
        trees = 0.0;
    }
    textureStore(veg_out, p, vec4<f32>(cover, trees, soil_m, f32(bare) / 255.0));
    textureStore(mat_out, p, vec4<f32>(f32(m) / 255.0, clamp(s.w / 8.0, 0.0, 1.0), clamp(s.y / 4.0, 0.0, 1.0), f32(b) / 255.0));
}
