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
    manning: f32,
    hetero: f32, // +- fraction of erodibility varied by 20-200 m noise (rock heterogeneity); 0 = uniform // Manning bed roughness n (s/m^(1/3)); 0 = off, only flux_damping // mean discharge in m^2/s that counts as fully wet; wetness ramps up from q_ref / 4
};

@group(0) @binding(0) var<uniform> P: ErosionParams;
