# 00 — Architecture

## Shape of the thing

```
shaders/*.wgsl        single source of truth (plain WGSL, no TSL, no GLSL)
shaders/manifest.json bindings + param layout + dispatch rules, machine-readable
        │
        ├── tools/build-shaders.mjs ──► dist/kernels/*.wgsl   (includes expanded)
        │                              dist/manifest.json      (offsets resolved)
        │
        ├── web/  three.js WebGPU demo   (raw GPUDevice for compute, three for display)
        └── addons/atlas_cakery/  Godot 4.7 C#
                                  WGSL → SPIR-V via naga at build time,
                                  loaded with rd.ShaderCreateFromSpirV()
```

Why plain WGSL and not three's TSL: TSL is convenient but its generated WGSL has no stable
contract across three releases, and its bindings/struct layout are emitted for you. Since the same
bytes have to satisfy Godot's `RenderingDevice` and a browser `GPUDevice`, the kernel text must be
the contract. three is used only for camera, scene and drawing the mesh.

Two layers per platform, deliberately split:

- **Compute layer** (portable): kernels + bindings + params + dispatch order. Identical intent in
  both hosts; the host code differs because the APIs differ, but it is thin and mechanical.
- **Render layer** (per platform, not shared): three's node materials vs Godot shaders. Flat color
  means this stays small.

## Measured device budget (Apple M-series, headless Chrome for Testing, 2026-12-03)

Raw `requestAdapter()` reports 8 storage textures/stage and 16384 max 2D texture, but the device
three actually creates is narrower:

```
maxTextureDimension2D             8192
maxStorageTexturesPerShaderStage  4
maxStorageBuffersPerShaderStage   8
maxComputeInvocationsPerWorkgroup 256
```

So: design to **4 storage textures, 8 storage buffers, 64–256 invocations/workgroup**, and treat
8192 as the hard texture ceiling (4000² fits, 8000² would not without tiling). These are the
numbers the kernels must stay inside; SwiftShader's fallback device matches them for storage
textures, so the same shaders run there for CI.

## World and densities

| stage | coverage | density | texels | output |
|---|---|---|---|---|
| baked base | whole field, 8000×8000 m | 1 texel / 2 m | 4000×4000 | height, water/flux, material map |
| detail | per influence volume | 1 texel / 0.5 m (configurable) | tile-local | detail height delta + material override |

All sizes are parameters, not constants: `size_texels = world_size / texel_meters`.

## Channels (baked stage) — as built in CP2

| texture | format | contents | notes |
|---|---|---|---|
| `state` ×2 | `rgba32float` | height, water depth, suspended sediment, rain multiplier | ping-pong, 2 writes/step |
| `flux` ×2 | `rgba32float` | outflow L/R/T/B (m³/s) | ping-pong, 1 write/step |
| `base` | `r32float` | un-eroded noise height for this level | kept one level for upsampling |

Inputs are bound as `texture_2d<f32>` (`unfilterable-float`) and read with `textureLoad`; each
kernel writes exactly one `texture_storage_2d<…, write>`. So every kernel uses **1 storage
texture slot**, and nothing needs read-write storage textures (an optional WGSL feature).
Bind group layouts are built explicitly from the manifest, never `layout: 'auto'`, so the web and
Godot hosts declare identical bindings. Material map comes in CP3.

## Simulation model — as built in CP2

Coarse-to-fine levels (default 3: N/4, N/2, N; steps 2400/300/100). Per level:

1. `base_height` — noise height at this level's resolution (resolution independent in uv space).
   Coarsest level only: `fill_init` + `fill_step` (Planchon–Darboux depression fill, gather-only,
   unique fixpoint; an atomic `changed` flag read every 64 iterations stops it early, and is a
   termination hint only). 1000²: ~1000 iterations, ~150 ms.
2. `level_init` — first level: depth = spill − base; terrain is raised by min(depth, fill_depth)
   and the remainder starts as lake water at spill level, so deep basins overflow through their
   outlet and pits shallower than fill_depth vanish (jwap's option 2; per-texel approximation of a
   per-basin rule, which would need a second flood pass). Later levels:
   base_fine + cubic-B-spline(coarse_h − coarse_base), plus filtered water/sediment. Upsampling
   the *erosion delta* keeps the fine level's own noise; the B-spline low-passes grid-scale noise
   so it is not magnified into blocks.
3. per step, 3 dispatches:
   - `erode_flux` — virtual pipes, open boundary (water drains off the map edge).
   - `erode_water` — water update, then stream-power capacity
     `C = capacity · max(sinθ, min_slope) · q^flow_exp`, q = unit discharge (m²/s).
     θ is the steepest 8-neighbour descent; erosion is capped so a texel never drops below its
     lowest neighbour (no pit digging). Rain added last.
   - `erode_advect` — semi-Lagrangian sediment advection, evaporation, and hillslope transport
     (talus + linear creep) fused in, since this pass does not otherwise move height.

`dt = cfl · sqrt(cell / (4 g pipe_area))` per level (the pipe model's stability bound scales
with sqrt(cell), so coarse levels take bigger steps). Creep is physical (κ m²/s) and converted to a
per-step coefficient κ·dt/cell² on the host, so it is the same process at every level.

Measured on Apple M4 (Chrome, Metal): **~1.55 ns per texel-step**, linear in texel count.
4000²: 1000²×2400 = 3.9 s, 2000²×300 = 1.9 s, 4000²×100 = 2.6 s → 8.4 s sim, 8.5 s incl. readback.

Lessons from tuning (each one was a visible artifact):
- velocity-based capacity → pockmarks everywhere (thin films hit max speed). Use discharge.
- central-difference slope → checkerboard. Use steepest descent over 8 neighbours.
- 4-neighbour descent → axis-aligned rills at 2 m. 8 neighbours + creep.
- bilinear level upsampling → blocky terraces. Cubic B-spline.
- creep as a per-step texel constant → coarse levels flattened. Make it physical (κ).
- rain/evaporation ratio is the equilibrium sheet depth on slow ground: at 0.002/0.004 (0.5 m)
  every plain and filled basin flooded into marsh. 0.002/0.02 (0.1 m) keeps rivers connected.
- One entry point per WGSL file, named `main`: Godot's SPIR-V path expects that.

## Materials and wind — as built in CP3

- `state` = (height, water, sediment, **loose depth L**); bedrock = h − L. Static per level:
  `ground` (`rg32float`) = (rain multiplier, strata warp), written by `level_init`.
- Material table: read-only storage buffer `array<vec4f>` = (erodibility, talus tan, wind abrasion,
  0; rock pick weights moved to the biome rows in CP5.7). Id 0 = loose sediment and must have the lowest talus (the
  hillslope kernel uses it as a cheap reject bound). Ids 1..R = rock.
- Rock at a texel = strata(bedrock z + warp): layer = floor(z′ / strata_thickness), hashed with
  the seed, picked by cumulative weight. Cutting down exposes different layers; no 3D volume stored.
  Surface material = loose if L > loose_min, else that rock.
- Hydraulic erosion × erodibility; takes L first; deposition adds to L. Talus pair angle = the
  higher texel's material talus × `talus` (antisymmetric, so still conservative). Slumped/crept
  material lands as loose.
- Wind every `windEvery` (8) hydraulic steps: `wind_lift` (dry ground; exposure from windward
  slope, lee shelter from one upwind height sample; lifts L, abrades exposed rock) → `rg32float`
  lift; `wind_settle` lands it `wind_hop` texels downwind via a bilinear gather. Wind flips the
  state parity, so the host keeps bind groups for both parities.
- `derive_material` → `rgba8unorm` material cache: (id, L/8 m, water/4 m, biome id). This is the cache
  the realtime layers and renderers read. Since CP5.14 also `veg_out` (cover, trees, soil moisture,
  bare id), see Vegetation cover.
- Presets (`web/bake.js` `PRESETS`): alpine (granite/limestone, wet, calm) and mesa (sandstone/
  shale, thin strata, dry, windy).
- Cost: strata lookups add ~12%, wind ~2.5%. Coarse steps cut 2400 → 2000 to hold the budget:
  4000² = 9.15 s sim on an M4.

## Biomes — as built in CP5.7

(Since CP5.15 biomes, rocks and vegetation come from a project folder: see docs/authoring.md.)

- The material buffer is also the biome table: material rows (erodibility, talus, abrasion, 0), then
  5 rows per biome from `biome_base`: (relief, ridge, plateau, base) · (plateau step, rain×, soil×,
  warp×) · (strata m, cover, wind×, hills) · cumulative rock weights 1–4 · 5–8.
- Biome layout (CP5.12): Voronoi. One hash-jittered seed per square of a biome_grid² lattice; a
  texel belongs to its nearest seed (3×3 search) and the seed's square picks the biome by hash
  (`common/biome.wgsl`, `biome_texel`). `level_init` caches the id in ground.z (ground is now
  rgba32float) and sim kernels read it with `ground_biome`, since the lookup is 9 hashes.
- `base_height` evaluates the shared noise once, then shapes it per biome and blends nearby seeds:
  weight = 1 − smoothstep(0, biome_edge, d_i − d_nearest) in lattice units, normalised (0 = hard).
  Massif and tableland envelopes are centred on the cell's seed.
- MATS row 7 per biome (BIOME_ROWS 8): plateau riser sharpness, caprock fraction, tableland height.
  `flags` bit 1 (`FLAG_CAP_BIOMES`) tells the hillslope kernel to read neighbour biomes for the
  caprock no-creep rule; without caprock biomes it skips those reads.
- `level_init`: rain, soil and strata warp × the biome's multipliers. `erode_water`: erodibility ×
  cover. `wind_lift`: lift and abrasion × wind. `rock_at`: biome's strata thickness and rock weights.
- Material cache alpha = biome id. The classic presets are a single neutral biome (grid 1, edge 0),
  equal to the pre-biome code up to float rounding.
- Cost: none measurable. 4000²: biome grid 9.16 s, alpine 9.11 s sim on an M4.

## Vegetation — as built in CP5.8 (post-sim, static)

- `moist_accum` runs every `moistEvery` (8) steps of the finest level only: sums (water depth,
  outflow discharge / cell) into an `rg32float` ping-pong pair. ~0.15 s at 4000².
- `derive_material` (biome rows 5–6): vegetation material if loose soil ≥ vegSoil, slope ≤ vegSlope,
  h ≤ treeline, mean water ≤ vegWet, and moisture ≥ vegMoist, where moisture = ground.x (rain mult)
  + 2 × wetness; wetness = distance-faded max over a 5×5 stencil spanning ±`riparian` m of
  smoothstep(q_ref/4, q_ref, mean discharge). Thresholds jittered by 25 m value noise.
- Calibration (seed 1337): mean discharge median ~0.1–0.2 m²/s (sheet flow), p90 ~2, p99 ~8–18;
  `q_ref` = 4 m²/s.
- Grass and forest floor are special material ids after the path, so `rock_frac` treats them as
  non-rock. Nothing feeds back into the sim (vegetation off leaves the state hash unchanged).

## Vegetation cover — as rebuilt in CP5.14 (continuous, still post-sim)

- `moist_accum` also tracks disturbance: two `r32float` read-write textures, last height (+10⁴ m so
  0 = unset) and Σ|Δh| between samples. +128 MB at 4000², no ping-pong.
- `derive_material` writes a second `rgba8unorm` texture `veg_out` = (ground cover, tree cover, soil
  moisture, bare material id). The material id is still written (trees > 0.5 → tree material, else
  cover > 0.5 → ground cover material) for the detail layers; renderers blend with veg_out.
- moisture = rain× (wind-moistened, biome rain blended across borders) × (0.5 + 0.5 soil holding)
  + 2 wetness + 0.8 sheet flow (local mean discharge). cover = water ramp (0 … 1.3 × vegMoist) ×
  soil (0.4 floor) × slope (fades vegSlope … 1.8×) × height (to 0.3× above the treeline) × ponding
  × stability (loose ground only; Σ|Δh| per sample ×3 near repose vs `veg_disturb` 0.3 m) × ~60 m
  fBm patchiness.
- Rows 5–7 are blended across Voronoi borders (weights over 0.35 lattice units on a 300 m-warped
  position); ids from the heaviest biome. Row 6.w = tree material, 7.w = tree cover threshold
  (forest: grass + 'forest floor' at 0.45). Trees ramp over threshold −0.1 … +0.4 with 20 m stand
  noise, and depend less on soil depth than ground cover (open woodland on wet rock).
- Display (`groundColor` in index.html): bare colour (loose sediment darkened by soil moisture) →
  grass (dry yellow-green … lush by moisture) by cover → forest by tree cover. Snow/path flat.

## Snow and massifs — as built in CP5.9

- Snow (`derive_material`, last; overrides rock and vegetation): snow if h ≥ snow_line −
  snow_moist·(ground.x − 1) − snow_aspect·northness + 30·jitter and slope ≤ snow_slope (±15%).
  Northness = slope facing map −y, scaled by min(3·slope, 1). Defaults 600 m / 250 m / 1.2 / 80 m.
  Static; snow off leaves the state hash unchanged.
- Massif (biome row 6.z, mountains 0.8): relief += massif · env(d) · (0.25 + ridged(cell-scale)).
  env = 1 − smoothstep(0.15, 1, d / 0.75 cell) around a centre jittered ±0.2 cell. Ridges come from
  noise with ~1/3-cell features. The shared km-scale base noise is too coarse for 667 m cells.
- 4000²: biome grid 9.36–9.50 s, alpine 9.17 s sim.

## 8-direction pipes — CP5.10b

- Second flux texture holding the diagonal pipes (UL, UR, DL, DR). Since CP5.12 the only
  implementation (the 4-pipe path and the `PIPES8` flag are gone). Gravity conductance is 0.8 axis / 0.2 diagonal: the isotropic 9-point Laplacian
  (4:1), scaled to keep the total. Velocity sums f·d with unnormalised d, because diagonal water
  travels √2·l.
- Momentum advects the cell velocity vector (bilinear at the backtrace) and deposits v·h·l over the
  pipes in the gravity-response pattern (CP5.10d; the 2-pipe D∞ split locked rivers to 8 axes).
- Without diagonals, momentum stretched the 4-pipe staircase into right-angle bends (isotropy
  0.564 at 4000², vs 0.595 classic).
- Cost: ~2× flux bandwidth. Biome map 4000²: ~13.5 s vs ~10 s classic.

## Water momentum (spike) — CP5.10 (superseded in part by CP5.10b)

- `erode_advect` writes (net flux through its +x face, through its +y face, cell velocity) to an
  `rgba16float` texture. It already loads the neighbour fluxes for `net_flow`, so this costs no
  extra reads.
- `erode_flux`: f_prev ← mix(f_prev, f_adv, momentum). f_adv takes each face's net flux, traced back
  by dt with the cell velocity (≤ 1 texel) and sampled bilinearly on the face grid of the same
  orientation; each pipe takes the outgoing sign. Manning friction divides the carried-over part
  only: 1 + dt·g·n²·|v|/h^(4/3).
- `erode_water`: with momentum and n > 0, slope term = max(sinθ, S_f · smoothstep(0.1, 0.5 m, h)).
- Dead ends we hit: (1) projecting a cell-centred velocity onto the pipes made diagonal streaks.
  (2) Friction on the whole new flux stalled thin films into bands, wet area 14% → 27%. (3) Ungated
  friction-slope erosion rilled every hillslope, because pipe sheet velocities are not
  Manning-limited. (4) The first face sampler did 38 scattered 16-byte loads/texel/step: +3.7 s.
- `momentumLevels` exists, but meanders only form when the coarse level runs momentum.

## Params: no push constants

Every kernel takes one `var<uniform> P` at `@group(0) @binding(0)`, flat scalars only (no nested
structs, no arrays — those drag in WGSL uniform alignment rules that differ from std140 and are the
one thing most likely to silently corrupt a port). `tools/build-shaders.mjs` computes each field's
byte offset and emits it into `dist/manifest.json`; the TS and C# hosts read those offsets instead
of hardcoding a struct. Adding a param = edit WGSL + manifest, regenerate, both hosts pick it up.

Specialization constants (the `constant_id` trick in the shooty-battler shaders) are avoided for
now: WGSL `override` exists, but dispatch-by-parameter is simpler to keep in sync across two hosts.

## Cache format (`.tfc`, draft)

```
magic "TFC1" | u32 header_len | JSON header | realm blocks
header: { world_size, texel_meters, seed, params{...}, layers:[{name,format,w,h,offset,bytes}], checksum }
```
Raw little-endian blobs, no compression initially (add zstd later if a 4000² cache is annoying on
disk: 4000²×16 B = 256 MB for `state_a` alone, so compression is probably mandatory for the
on-disk Godot case — plan a `zstd` variant in CP6). Godot maps the header into a dictionary and
uploads the blobs; web does the same and can mirror to IndexedDB.

## Detail stage — as built in CP5 (realtime, no sim)

`detail_tile` evaluates one tile (`res`² texels over `tile_size` m at any world origin; default
1024² over 512 m = 0.5 m/texel) from the baked cache. It is a pure function of (cache, volume list,
tile placement), so tiles can be built in any order, at any time, by any host.

- Base: Catmull-Rom bicubic of cache height (interpolating, so it agrees with the cache at texel
  centres), material nearest; rock-only layers use a bilinear rock fraction so they fade over a
  base texel instead of stepping.
- Volumes: storage buffer, 4 vec4 per record (`packVolumes` in `web/bake.js`):
  v0 (x, y, z, shape 0 sphere / 1 box / 2 capsule A), v1 (extents | capsule B, falloff m),
  v2 (layer, weight, a, b), v3 (c, d, seed, 0). Sphere/box weights test the 3D point on the base
  surface; capsules test xz distance to the segment.
- Layers, applied in list order: 1 rock_noise (ridged noise, rock only), 2 cliff (terraces),
  3 path (flat across the segment at the centreline height minus depth, shoulder blend, sets the
  special `gravel path` material). Output rgba32float (height, material id, Σ weight, 0).
- Measured (M4): 1024² tile ~3–4 ms GPU, ~7 ms including a 16 MB readback (the readback is a demo
  artifact; a game keeps the tile on the GPU).
- Tests: a volume outside the tile changes nothing; texels outside a volume are bit-identical to
  the no-volume tile; inside, the layer applies; same inputs → identical tile.

Special materials (`special: true` in `MATERIALS`) sit after the rocks and are never picked by the
strata; the last real rock's cumulative weight is pinned to 1.

## Determinism and parity

- Bake: gather-only, fixed iteration count, all constants in params. Integer indices and `f32`
  math only. No `fma`-sensitive reassociation if we can help it.
- Parity is checked by tolerance, not equality: Metal and Vulkan differ in rounding and in
  transcendental implementations. Acceptance: max |Δheight| < 1 cm at 8000 m scale, plus matching
  drainage topology (visual).
- If parity fails for chaotic accumulators (flow accumulation is the suspect), the fallback is
  fixed-point (`u32` millimetres) for those channels — same integer math everywhere. Do it for the
  one channel that needs it rather than the whole sim.

## Verification

- `web/test.js` (playwright, real GPU): boots, renders non-black, heights finite/in range, same
  seed → same hash, timings.
- `timestamp-query` for per-pass GPU timing once CP2 lands.
- CP4 adds `tools/parity.mjs`: run the same bake in Godot headless and in the browser, diff the
  caches.

## Outer lowlands + wind field — CP5.13

- Biome meta row at MATS[biome_base − 1]: (outer biome id + 1 or 0, interior lift, outer radius, 0).
  Cells whose Voronoi seed is outside the circle get the outer biome (last in the list); the others are
  lifted by `lift` × amplitude in base_height, so the map is a plateau over a lowland ring.
- Wind: `wind_field` iterates a fixed 256² rgba32float field (vx, vy, moisture, rain factor) shared by all
  levels; heights come from the current level's state. Inward target + turbulence, semi-Lagrangian carry
  (inertia), contour deflection on steep upslopes, moisture rain-out with an orographic term. Fine kernels
  sample it bilinearly (`common/wind.wgsl`): rain (erode_water), moisture for veg/snow (derive_material),
  direction/strength for aeolian transport (wind_lift, wind_settle).
