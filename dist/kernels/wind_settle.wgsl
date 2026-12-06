// Aeolian transport, pass 2: material lands wind_hop texels downwind of where it lifted (along
// the local wind field direction at the landing texel).
//
// Gather form: each texel loses its own lift and receives the lift field sampled (bilinearly)
// wind_hop texels upwind. Bilinear weights sum to 1, so mass is conserved away from the edges;
// material blowing off the upwind border is simply lost, nothing blows in from outside.
// Landed material is loose.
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
    wind_turb: f32, // wind field turbulence, max rotation of the inward direction in units of pi
    wind_inertia: f32, // wind field, share of the wind carried from upwind per iteration (0..1)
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
    wind_res: u32, // wind field grid size (coarse, fixed for all levels)
    wind_moist: f32, // 0 = rain ignores the wind's moisture, 1 = rain times the wind's rain factor
    wind_oro: f32, // orographic rain, x(1 + wind_oro x climb tan) on windward slopes
    wind_rain_base: f32, // moisture lost per coarse wind texel travelled on flat ground
    veg_disturb: f32, // mean height change in metres per moisture sample at which vegetation cannot hold
};

@group(0) @binding(0) var<uniform> P: ErosionParams;

// ---- end common/erosion_params.wgsl ----
// ---- begin common/wind.wgsl ----
// Wind field lookup. Needs erosion_params.wgsl (P.size, P.wind_res).
//
// The wind lives on a fixed coarse grid (P.wind_res², written by wind_field.wgsl): per texel
// (wind vector, |v| <= ~1 in units of the full wind strength; moisture carried 0..1; rain factor).
// Rain factor = local rain-out relative to saturated air on flat ground, so 1 at the wet map edge,
// > 1 where air is forced uphill, < 1 in rain shadows and the dried-out interior.
// Fine kernels sample it bilinearly at their texel.

fn wind_at(wt: texture_2d<f32>, p: vec2<i32>) -> vec4<f32> {
    let r = i32(P.wind_res);
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / f32(P.size);
    let q = uv * f32(r) - vec2<f32>(0.5);
    let f = floor(q);
    let a = q - f;
    let i = vec2<i32>(f);
    let lo = vec2<i32>(0);
    let hi = vec2<i32>(r - 1);
    let w00 = textureLoad(wt, clamp(i, lo, hi), 0);
    let w10 = textureLoad(wt, clamp(i + vec2<i32>(1, 0), lo, hi), 0);
    let w01 = textureLoad(wt, clamp(i + vec2<i32>(0, 1), lo, hi), 0);
    let w11 = textureLoad(wt, clamp(i + vec2<i32>(1, 1), lo, hi), 0);
    return mix(mix(w00, w10, a.x), mix(w01, w11, a.x), a.y);
}

// Rain multiplier from the wind's moisture, blended in by P.wind_moist (0 = off). Floored at
// 0.1: even the driest lee gets the odd storm, and zero rain would freeze erosion entirely.
fn wind_rain(w: vec4<f32>) -> f32 {
    return mix(1.0, max(w.w, 0.1), P.wind_moist);
}

// Unit wind direction (falls back to +x in dead calm) and strength.
fn wind_dir(w: vec4<f32>) -> vec2<f32> {
    let l = length(w.xy);
    if (l < 1e-4) {
        return vec2<f32>(1.0, 0.0);
    }
    return w.xy / l;
}

// ---- end common/wind.wgsl ----

@group(0) @binding(1) var state_in: texture_2d<f32>;
@group(0) @binding(2) var lift: texture_2d<f32>;
@group(0) @binding(3) var state_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var wind: texture_2d<f32>; // wind field (coarse)

fn lift_at(q: vec2<i32>, n: i32) -> f32 {
    if (!in_grid(q, n)) {
        return 0.0;
    }
    return textureLoad(lift, q, 0).x;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size || gid.y >= P.size) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let n = i32(P.size);
    let s = textureLoad(state_in, p, 0);
    let own = textureLoad(lift, p, 0).xy;

    let src = vec2<f32>(p) - wind_dir(wind_at(wind, p)) * P.wind_hop; // local wind direction
    let f = floor(src);
    let a = src - f;
    let i = vec2<i32>(f);
    let land = mix(
        mix(lift_at(i, n), lift_at(i + vec2<i32>(1, 0), n), a.x),
        mix(lift_at(i + vec2<i32>(0, 1), n), lift_at(i + vec2<i32>(1, 1), n), a.x),
        a.y
    );
    let h = s.x - own.x + land;
    let l = max(s.w - own.y, 0.0) + land;
    textureStore(state_out, p, vec4<f32>(h, s.y, s.z, l));
}
