// Stage 1 of the baked base: seeded height field.
// Gather-only, one texel in -> one texel out. Portability rules (see docs/00-architecture.md):
//   - no push constants: everything lives in P at binding 0
//   - integer hashing only (Metal and Vulkan have to agree)
//   - writes only its own texel
//#include "common/noise.wgsl"
//#include "common/biome.wgsl"

struct BaseHeightParams {
    size: u32,
    seed: u32,
    octaves: u32,
    flags: u32,
    world_size: f32,
    amplitude: f32,
    frequency: f32,
    lacunarity: f32,
    gain: f32,
    ridge_mix: f32,
    warp_strength: f32,
    sea_level: f32,
    tilt: f32,
    tilt_dir_x: f32,
    tilt_dir_y: f32,
    continent: f32,
    continent_freq: f32,
    plateau: f32,
    plateau_step: f32,
    plateau_sharp: f32,
    biome_base: u32,
    biome_grid: u32,
    biome_count: u32,
    biome_edge: f32, // seam width as a fraction of a biome cell; 0 = hard step
    micro: f32, // metres of 30-200 m micro-relief, so slopes are not planar below the base octaves
};

@group(0) @binding(0) var<uniform> P: BaseHeightParams;
@group(0) @binding(1) var height_out: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<storage, read> MATS: array<vec4<f32>>; // materials + biome table

// One biome's base height from the shared noise fields. The noise itself is shared so biomes
// differ in shape, not in where their ridges are; neighbouring biomes then line up at seams.
fn biome_height(b: u32, cell: vec2<i32>, uv: vec2<f32>, f: f32, r: f32, hills: f32, mask: f32, ramp: f32) -> f32 {
    let r0 = biome_row(b, 0u); // relief scale, ridge mix, plateau, base offset
    let r1 = biome_row(b, 1u); // plateau step
    let r2 = biome_row(b, 2u); // .w = hills
    let blended = mix(f * 0.5 + 0.5, r, r0.y);

    // Soft basin floor: a smooth max(x, 0) instead of a hard clamp, so lowlands keep a gentle
    // slope and water can drain instead of pooling on a perfectly flat plain.
    let sea = clamp(P.sea_level, 0.0, 0.95);
    let x = (blended - sea) / (1.0 - sea);
    let k = 0.06;
    let e = 0.5 * (x + sqrt(x * x + k * k));
    // Low rolling hills everywhere, so no region is flat before erosion.
    var relief = pow(e, 1.35) * r0.x + r2.w * hills + r0.w;
    // Continent mask: lowlands keep 35% of their relief.
    relief = relief * mix(0.35, 1.0, mask);

    // Massif: a broad envelope around the cell's Voronoi seed over the cell's own
    // ridged noise at cell scale, so a mountain cell always has ridges and peaks in it even where
    // the shared (km-scale) noise is low. The envelope falls to zero before the cell edge, so
    // seams stay smooth. Not scaled by the continent mask.
    let massif = biome_row(b, 6u).z;
    if (massif > 0.0) {
        let centre = biome_seed(cell) / f32(P.biome_grid);
        let d = length(uv - centre) * f32(P.biome_grid) / 0.75; // 1 at 0.75 cell from the centre
        let env = 1.0 - smoothstep(0.15, 1.0, d);
        // Ridged noise with ~1/3-cell features, domain-warped by the shared warp so ridges bend.
        let pm = uv * f32(P.biome_grid) * 2.7 + vec2<f32>(f32(cell.x) * 1.37, f32(cell.y) * 2.11);
        let rm = ridged2(pm, P.seed + 911u, 5u, 2.0, 0.5);
        relief = relief + massif * env * (0.25 + rm);
    }

    // Tableland: a raised plateau with an irregular (noise-bent) outline inside the cell, falling
    // to zero before the cell edge. Raising the whole cell instead made its seams straight
    // escarpments along the biome grid. The terracing below then cuts cliffs along its contours.
    let table = biome_row(b, 7u).z;
    if (table > 0.0) {
        let centre = biome_seed(cell) / f32(P.biome_grid);
        let d = length(uv - centre) * f32(P.biome_grid) / 0.8;
        let pm = uv * f32(P.biome_grid) * 3.0 + vec2<f32>(f32(cell.x) * 1.91, f32(cell.y) * 0.73);
        let wob = fbm2(pm, P.seed + 977u, 4u, 2.0, 0.5);
        let env = 1.0 - smoothstep(0.55, 0.95, d + 0.45 * wob);
        relief = relief + table * env;
    }

    // Plateau: with an outer ring biome, every other biome is lifted, so the interior stands
    // over the lowlands and the ring's Voronoi border becomes an escarpment.
    let bm = biome_meta();
    if (bm.x > 0.5 && b != u32(bm.x - 0.5)) {
        relief = relief + bm.y;
    }

    // Regional tilt: the whole field falls toward the edge the tilt direction points at, so most
    // noise basins open toward that coast and drainage reaches the map edge.
    var height = (relief + P.tilt * ramp) * P.amplitude;

    // Plateau: terrace the height into flat benches with steep risers (caprock mesas).
    if (r0.z > 0.0) {
        let st = max(r1.x, 0.5);
        let q = height / st;
        let fl = floor(q);
        let riser = smoothstep(biome_row(b, 7u).x, 1.0, q - fl);
        height = mix(height, (fl + riser) * st, r0.z);
    }
    return height;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }

    let size_f = f32(P.size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / size_f;
    // Cells are world-scaled so features keep their size when the texel count changes.
    let p0 = uv * P.frequency;

    // Two-octave domain warp, one per axis, separate seeds.
    let warp = vec2<f32>(
        fbm2(p0 + vec2<f32>(1.7, 9.2), P.seed + 101u, 3u, 2.02, 0.5),
        fbm2(p0 + vec2<f32>(8.3, 2.8), P.seed + 202u, 3u, 2.02, 0.5)
    );
    let p = p0 + warp * P.warp_strength;

    let f = fbm2(p, P.seed, P.octaves, P.lacunarity, P.gain);
    let r = ridged2(p, P.seed + 7u, P.octaves, P.lacunarity, P.gain);

    let hills = fbm2(p * 3.1 + vec2<f32>(4.1, 7.7), P.seed + 303u, 4u, 2.0, 0.5) * 0.5 + 0.5;
    // Continent mask: very low frequency, scales relief so there are broad lowlands and uplands
    // instead of one uniform mountain field.
    let c = fbm2(uv * P.continent_freq + vec2<f32>(3.3, 1.9), P.seed + 505u, 3u, 2.0, 0.5) * 0.5 + 0.5;
    let mask = clamp(mix(1.0, smoothstep(0.3, 0.7, c), P.continent), 0.0, 1.0);
    let ramp = 0.5 - dot(uv - vec2<f32>(0.5), vec2<f32>(P.tilt_dir_x, P.tilt_dir_y));

    // Biomes: Voronoi cells, blended across seams. Weight of each nearby seed falls from 1 to 0
    // as its distance exceeds the nearest seed's by 0..biome_edge (lattice units), so a texel on
    // a boundary is an even mix and one biome_edge/2-ish inside a cell is pure. Seeds whose weight
    // is 0 are skipped, so away from seams only one biome is evaluated.
    var height = 0.0;
    if (P.biome_count <= 1u) {
        height = biome_height(0u, vec2<i32>(0), uv, f, r, hills, mask, ramp);
    } else {
        let q = uv * f32(P.biome_grid);
        let c0 = vec2<i32>(floor(q));
        var dist: array<f32, 9>;
        var d1 = 1e9;
        for (var k = 0; k < 9; k = k + 1) {
            let c = c0 + vec2<i32>(k % 3 - 1, k / 3 - 1);
            dist[k] = length(q - biome_seed(c));
            d1 = min(d1, dist[k]);
        }
        let e = max(P.biome_edge, 1e-4);
        var wsum = 0.0;
        for (var k = 0; k < 9; k = k + 1) {
            let w = 1.0 - smoothstep(0.0, e, dist[k] - d1);
            if (w > 0.0) {
                let c = c0 + vec2<i32>(k % 3 - 1, k / 3 - 1);
                height = height + w * biome_height(biome_cell(c), c, uv, f, r, hills, mask, ramp);
                wsum = wsum + w;
            }
        }
        height = height / wsum;
    }

    if (P.micro > 0.0) {
        // Micro-relief in world metres (resolution independent): bumps that deflect water on
        // otherwise planar slopes, so channels wander instead of running dead straight.
        let wp = uv * P.world_size;
        let mr = 0.6 * fbm2(wp / 180.0, P.seed + 6007u, 2u, 2.0, 0.5) + 0.4 * fbm2(wp / 45.0, P.seed + 6011u, 2u, 2.0, 0.5);
        height = height + P.micro * mr;
    }

    textureStore(height_out, gid.xy, vec4<f32>(height, 0.0, 0.0, 0.0));
}
