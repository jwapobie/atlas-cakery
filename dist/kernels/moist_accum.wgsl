// Moisture accumulator for the vegetation pass. Runs every few steps of the finest level and sums
// (water depth, unit outflow discharge) per texel, so derive_material sees where water *usually*
// is, not a single snapshot: a dry riverbank between pulses still reads as wet ground.
// Gather-only: one texel in, one out; ping-pongs moist_in -> moist_out.
// ---- begin common/grid.wgsl ----
// Grid helpers shared by the bake kernels.
// Coordinates are texel indices (i32). The grid is square, P.size texels across.

fn in_grid(q: vec2<i32>, n: i32) -> bool {
    return q.x >= 0 && q.y >= 0 && q.x < n && q.y < n;
}

fn clamp_grid(q: vec2<i32>, n: i32) -> vec2<i32> {
    return clamp(q, vec2<i32>(0), vec2<i32>(n - 1));
}

// Pipe directions, fixed order everywhere: L(-x), R(+x), T(-y), B(+y).
// Flux textures store outflow in that order: .x=L .y=R .z=T .w=B.
const DIR_L = vec2<i32>(-1, 0);
const DIR_R = vec2<i32>(1, 0);
const DIR_T = vec2<i32>(0, -1);
const DIR_B = vec2<i32>(0, 1);

// ---- end common/grid.wgsl ----
// ---- begin common/erosion_params.wgsl ----
// One parameter block shared by every per-step bake kernel (erode_*, wind_*, derive_material).
// Field order must match manifest.json paramSets.erosion; tools/build-shaders.mjs checks it.
// Units: metres, seconds. Constant for a whole level, so the host uploads it once per level.

struct ErosionParams {
    size: u32,
    seed: u32,
    flags: u32,
    rock_count: u32,
    cell: f32,
    dt: f32,
    gravity: f32,
    pipe_area: f32,
    flux_damping: f32,
    rain_rate: f32,
    evaporation: f32,
    capacity: f32,
    erosion: f32,
    deposition: f32,
    min_slope: f32,
    flow_exp: f32,
    max_erode: f32,
    max_speed: f32,
    talus: f32,
    thermal_rate: f32,
    creep: f32,
    strata_thickness: f32,
    loose_min: f32,
    wind_dir_x: f32,
    wind_dir_y: f32,
    wind_lift: f32,
    wind_hop: f32,
    wind_shelter: f32,
    wind_abrasion: f32,
    wet_limit: f32,
    biome_base: u32,
    biome_grid: u32,
    biome_count: u32,
    moist_norm: f32, // 1 / moisture samples (derive_material)
    riparian: f32, // how far river moisture reaches sideways, in metres
    snow_material: u32, // material id for snow; 0 = no snow pass
    snow_line: f32, // snowline in metres at rain multiplier 1 on a flat, unshaded texel
    snow_moist: f32, // metres the snowline drops per +1 of rain multiplier (wetter = lower)
    snow_slope: f32, // max slope tan that holds snow; steeper faces stay bare rock
    snow_aspect: f32, // metres the snowline drops on fully north-facing (shaded) slopes
    q_ref: f32,
    momentum: f32, // 0 = classic pipes (flux persists in place); 1 = flux carried along the flow (semi-Lagrangian)
    manning: f32, // Manning bed roughness n (s/m^(1/3)); 0 = off, only flux_damping // mean discharge in m^2/s that counts as fully wet; wetness ramps up from q_ref / 4
};

@group(0) @binding(0) var<uniform> P: ErosionParams;

// ---- end common/erosion_params.wgsl ----

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var flux: texture_2d<f32>;
@group(0) @binding(3) var moist_in: texture_2d<f32>;
@group(0) @binding(4) var moist_out: texture_storage_2d<rg32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let w = textureLoad(state_in, p, 0).y;
    let f = textureLoad(flux, p, 0);
    // Outflow only (no neighbour gathers): m^3/s through the cell's faces / cell width = m^2/s.
    let q = (f.x + f.y + f.z + f.w) / P.cell;
    let m = textureLoad(moist_in, p, 0).xy;
    textureStore(moist_out, p, vec4<f32>(m.x + w, m.y + q, 0.0, 0.0));
}
