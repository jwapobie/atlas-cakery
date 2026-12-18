# LOG — append-only progress + checkpoints

Newest at the bottom. Each entry: what I did, what I verified, what's next, anything jwap needs
to decide. If a session dies mid-work, the state is recoverable from here plus `PLAN.md`.

---

## 2026-12-03 13:0x EST — CP0: plan + skeleton

**Context.** New project, not a port of shooty-battler's pipeline. Three.js/WebGPU demo first,
Godot 4.7 addon second, one shader source for both. Bake stage (2 m/texel over 8000 m) then
runtime detail layers driven by influence volumes. Flat-color materials for now.

**Done**
- Wrote `PLAN.md` (checkpoints CP0–CP6, open questions O1–O5, risks) and
  `docs/00-architecture.md` (channels, kernels, bindings, cache format, cross-compile).
- Verified the test path: headless Chromium (playwright-core + the local Chrome for Testing)
  exposes WebGPU on the Apple GPU. Reported: `metal-3`, `maxTextureDimension2D=16384`,
  `maxStorageTexturesPerShaderStage=8`, `maxStorageBuffers=10`, `maxComputeInvocationsPerWorkgroup=1024`,
  `timestamp-query` and `subgroups` features present. SwiftShader fallback gives 4 storage
  textures/stage, so kernels are designed to the WebGPU default of 4.
- `tools/build-shaders.mjs`: expands `//#include` in `.wgsl`, validates against
  `shaders/manifest.json`, computes uniform param offsets, emits `dist/`.
- `shaders/base_height.wgsl`: ridged fBm height seed, gather-only, no push constants.

**Verified**
- Probe page (above). Nothing else yet.

**Next** — CP1: demo page + readback + screenshot test.

**Needs jwap** — O1 (approve `brew install rust` + `cargo install naga-cli` for the Godot step),
O2 (virtual pipes vs droplets for the bake), O3 (4000² memory budget / tiling).

---

## 2026-12-03 13:5x EST — CP1: base heightfield renders in the browser

**Done**
- `web/index.html`: three r187 (`three/webgpu` + TSL node material) for scene/camera/orbit, and a
  *raw* `GPUDevice` (borrowed from `renderer.backend.device`) for compute. Kernel compute is
  deliberately outside three's node system so the exact WGSL text is what ships to Godot.
- Display path: storage texture → `copyTextureToBuffer` (256-byte-padded rows) → CPU
  `Float32Array` → `DataTexture` → `positionNode` displaces, `normalNode` derives normals from
  neighbour texel deltas. Dumb and backend-safe; also the readback code a cache writer will reuse.
- UI: resolution (256²…4000²), seed, amplitude, frequency, ridge/warp mix, octaves; stats line
  shows bake ms, hash, height range, effective m/texel. URL params for tests.
- `web/test.js`: self-hosted static server + playwright on the real GPU. Asserts boot, finite
  heights, range, same-seed determinism, different-seed divergence, 1024² bake, screenshot.

**Verified (headless, Apple GPU)**
- `node web/test.js` → all green.
- 256² bake 6 ms, 1024² bake 6–12 ms (noise only; the pass is not the bottleneck).
- Same seed twice → identical FNV hash. Different seed → different hash.
- Screenshot: whole 8000 m field, ridged geometry with correct-looking lighting (`web/preview.png`).
- Device budget measured: 8192 max 2D texture, 4 storage textures/stage, 8 storage buffers,
  256 invocations/workgroup. Recorded in the architecture doc; kernels are written to that budget.

**Problems / tuning todos**
- Sea-level clamp flattens a large share of the field to exactly 0 m (mean height 21 m at
  amplitude 900). Needs a proper highland/basin distribution — that belongs with the rainfall and
  material seed pass, not the noise pass.
- Relief reads soft: 8 km field vs sub-kilometre amplitude, and lighting is ambient-heavy. Cosmetic
  for now; will look right once erosion carves drainage.
- The resolution dropdown and the heightfield disagree in the test screenshot (test overrides
  `cfg.size` directly); harmless, UI sync is cosmetic.

**Next** — CP2 hydraulic erosion. Needs O2 (model choice) and O3 (memory/tiling) answered, or I
pick defaults (virtual pipes, 2048² tiles with an 8-texel halo) and document them.

---

## 2026-12-03 13:1x EST — decisions from jwap

- Rust approved: `brew install rust` + `cargo install naga-cli` (running).
- Virtual pipes for the erosion bake.
- No tiling: desktop target, bake ≤ 10 s, one full-grid pass. The O3 tiling idea was about peak
  memory only, not compute, and desktop VRAM covers it.
- "Runtime layers" means realtime layers: no sim after the bake. Detail = pure function of cache +
  volumes + position.
- `terraforge/` is now its own git repo (`main`, local only; workspace `.gitignore` excludes it).
  The remote comes later from jwap.

**Next** — CP2: pipe erosion, then timing at 4000² and the coarse-to-fine experiment (O4).
- Toolchain installed: rust 1.100.1 (Homebrew), naga-cli 30.0.2 at `~/.cargo/bin/naga` (not on PATH;
  call by full path). Smoke test: `base_height.wgsl` → SPIR-V (8.3 KB) and → GLSL compute both
  compile clean.

---

## 2026-12-03 13:2x EST — CP2 started (jwap: "go ahead")

**Design being built** (so a dropped session can resume):
- State textures, all `rgba32float`, ping-ponged: `state` = (height, water, sediment, rain mult),
  `flux` = outflow L/R/T/B in m³/s. Inputs read as `texture_2d<f32>` + `textureLoad`, output is
  one write-only storage texture per pass, so each kernel uses 1 storage slot. No read-write storage
  (that needs an optional WGSL feature).
- Kernels: `level_init` (first level: seed state from base height + rain noise; later levels:
  base_fine + bilinear(coarse_h − coarse_base), plus upsampled water/sediment), `thermal` (symmetric
  pairwise talus exchange over 8 neighbours, conserves mass), `erode_flux` (virtual pipes, open
  boundary), `erode_water` (water update, velocity, capacity, erode/deposit, rain),
  `erode_advect` (semi-Lagrangian sediment advection + evaporation).
- One shared `ErosionParams` uniform per level, constant across steps → no per-step uploads.
  The manifest gets `paramSets` so kernels share one param list.
- Step order: thermal → flux → water → advect. 3 state writes per step, so the parity flips each
  step; two prebuilt bind-group sets.
- Coarse-to-fine schedule: e.g. N/4 for many steps → N/2 → N for a short refine. Upsampling adds the
  coarse *erosion delta* onto the fine base noise, so high-frequency detail is kept.

---

## 2026-12-03 14:0x EST — CP2: hydraulic erosion bake works, 4000² in 8.4 s

**Done**
- Kernels `level_init`, `erode_flux`, `erode_water`, `erode_advect` (+ `common/grid|pipes|thermal|
  erosion_params.wgsl`). Standalone `thermal` kernel was folded into `erode_advect` (3 passes/step).
  All 5 kernels compile WGSL → SPIR-V through naga.
- `web/bake.js`: `Baker` host — explicit bind group layouts from the manifest, params at manifest
  offsets, coarse-to-fine levels, chunked submits with progress. Written to be transliterated to C#.
- Manifest `paramSets` (kernels share `ErosionParams`); new binding kind `texture`.
- Base noise: soft basin floor + low rolling hills (the hard sea clamp made ~half the map flat).
- Demo UI: erosion toggle, step scale, rain, capacity, thermal, water overlay; stats show per-level
  timing and carve/fill vs the un-eroded base. `web/topdown.js` = top-down hillshade for review.
- `web/rig.js` shared test rig; `web/shot.js` ad-hoc bake+screenshot for tuning.

**Verified** (`node web/test.js --big`, all green, Apple M4)
- noise + erosion: finite, carves (−72 m / +48 m at 512²), same seed → identical full-state hash.
- 4000²: 8.40 s sim, 8.48 s with readback (1000²×2400 + 2000²×300 + 4000²×100). Linear cost,
  ~1.55 ns per texel-step. Under the 10 s budget on a laptop GPU; a desktop card should have room
  for more fine-level steps.
- Tuning lessons are recorded in docs/00-architecture.md.

**Known issues / for jwap**
- Lots of standing water (~22–34% "wet"): every noise pit is a lake. Either a parallel
  depression-fill pre-pass on the coarsest level, or more evaporation. Taste call.
- The fine level only gets 100 steps; detail at 2 m is mostly inherited from 4 m.
- Not yet: GPU timestamp queries (timing is wall clock around onSubmittedWorkDone).

**Next** — CP3 wind + materials, unless jwap steers.

---

## 2026-12-03 14:2x EST — CP2.1: depression fill (jwap chose option 2)

**Done**
- `fill_init` / `fill_step` kernels (Planchon–Darboux, gather-only, atomic `changed` flag as an
  early-stop hint). Runs on the coarsest level only. Kernels are split one-entry-per-file (`main`)
  because Godot's SPIR-V loader expects that.
- `level_init`: raise terrain by min(spill depth, fill_depth); leftover depth starts as lake water at
  spill level. Per-texel version of "fill shallow pits, keep deep basins as lakes" (a per-basin
  max-depth flood would be a second iterative pass; told jwap, offered later).
- UI slider "pit fill m" (default 15). Manifest binding kind `storage_buffer`.
- Evaporation 0.004 → 0.02. This was the real cause of the standing water: rain/evap sets the
  equilibrium sheet depth, and 0.5 m flooded every plain. With fill alone at 4000², wet went *up*
  (34% → 39–44%) because filled bowls became flat marsh.

**Verified** (`node web/test.js --big`, all green)
- 4000²: fill 1024 it / 151 ms, total 8.55 s sim, 8.62 s with readback.
- 512² wet 17.7% (was 22.5%); 4000² wet ~30% (was 34%), rivers connected end to end.
- Same-seed full-state hash still identical.

**Open** — big filled bowls still read as braided wetland at 4000². The real fix is base noise with
large-scale drainage (e.g. a tilted/ridged continent mask), which is also what CP3's material +
rain seeding touches.

---

## 2026-12-03 14:3x EST — CP3 started: materials + wind (jwap: continent mask later, continue)

**Design** (for resume):
- `state` channels become (height, water, sediment, **loose depth L**). Bedrock = h − L.
  Rain moves to a new static per-level `rg32float` texture `ground` = (rain mult, strata warp),
  written by `level_init` (2nd storage slot) and only read afterwards.
- Materials = storage buffer `array<vec4f>`: (erodibility, talus, wind abrasion, cumulative pick
  weight). id 0 = loose sediment; 1..R = rock types. Rock at a texel = strata(bedrock z + warp):
  layer = floor(z'/strata_thickness), hashed and picked by cumulative weight. So erosion exposes
  different rock as it cuts down, without storing a 3D volume. Surface material = 0 if L > loose_min.
- Hydraulic: erosion rate × erodibility(surface material); erosion takes L first; deposition adds
  to L. Talus pair angle = talus of the higher texel's material (keeps the exchange antisymmetric).
  Gains go to L, losses come out of L first.
- Wind every `wind_every` steps, 2 passes: `wind_lift` (dry ground only; exposure from windward
  slope, shelter from an upwind height sample; lifts L, abrades exposed rock by its abrasion)
  → `rg32float` lift; `wind_settle` (h, L lose own lift, gain bilinear lift from `hop` texels
  upwind). Gather-only, mass-conserving away from edges.
- `derive_material` → `rgba8unorm` material cache (id, loose depth, water); display colours from it.
- Presets "alpine" vs "mesa" via material weights, rain, wind.
- Budget watch: 8.55 s now; wind every 8 steps should cost ~+8%.

---

## 2026-12-03 14:5x EST — CP3: materials + wind done

**Done** — as designed in the CP3-start entry. New kernels `wind_lift`, `wind_settle`,
`derive_material`; `common/material.wgsl`; hillslope now material-aware and tracks loose depth.
Demo: preset dropdown (alpine/mesa), wind direction + strength, material colours from the cache,
material % in stats. Test covers material coverage, presets, wind determinism, wind effect.

**Verified** (`node web/test.js --big`, all green, M4)
- 512²: alpine exposes shale/limestone/granite, mesa shale/sandstone/limestone (no granite).
- Same seed → identical state and material hashes with wind on. Wind off → different state.
- 4000² alpine: 9.15 s sim / 9.27 s with readback (coarse steps 2400 → 2000 to pay for the
  ~12% strata-lookup cost; wind itself ~2.5%).

**Known / for jwap**
- Sediment covers ~45–65% of the surface: initial soil + deposition. Rock shows on steep ground
  and in cut channels. Taste knob: `initialSoil`, `loose_min`.
- The "mesa" preset is a material/climate preset, not real mesa landforms: the base noise has no
  plateaus. Caprock-over-soft-layer mesas would need the continent/terrace base work (deferred).
- Budget headroom on the M4 is now ~0.8 s.

**Next** — CP4: Godot addon skeleton + parity test.

---

## 2026-12-03 15:0x EST — demo published; Godot on hold

- jwap: hold CP4 (Godot) until the tooling is solid.
- `tools/publish.sh` → `filesrv/terraforge/` (web/ + dist/ layout, root index redirects to web/).
  Live at https://files.jwapobie.nya.je/terraforge/ — verified in headless Chrome against the live
  URL: boots, 512² alpine bake, no console errors.

---

## 2026-12-03 15:1x EST — CP5 started (jwap: CP5 now, continent/tilt mask right after)

**Design** (for resume):
- Bake output stays on the GPU as the cache: final `state` (rgba32float) + `material` (rgba8unorm).
- `detail_tile` kernel: one tile = `res`² texels over `tile_size` m at an arbitrary world origin
  (default 1024² over 512 m = 0.5 m/texel). Base height via Catmull-Rom bicubic of the cache,
  material nearest. Then every volume in list order applies its layer with a weight from its shape.
  Output rgba32float (height, material id, total layer weight, 0). Pure function, no sim (D4).
- Volumes: storage buffer, 4 vec4 per record:
  v0 (x, y, z, shape 0 sphere / 1 box / 2 capsule[A]), v1 (extents xyz | capsule B, falloff m),
  v2 (layer, weight, a, b), v3 (c, d, seed, 0). Sphere/box test 3D against the base surface point;
  capsule tests the xz distance to segment AB.
- Layers: 1 rock_noise (ridged noise, amp a, freq b, only on rock), 2 cliff (terraces, step a,
  sharpness b), 3 path (flatten across the segment to the centreline height, half-width a,
  depth b, material → gravel).
- Demo: click to place the selected layer, list + delete, detail tile follows the last placement,
  base mesh drops inside the tile so the detail mesh shows. Timing per tile update.

---

## 2026-12-03 15:3x EST — CP5: realtime detail layers done

**Done** — `detail_tile` kernel + `Baker.detailTile` + `packVolumes`; demo "Realtime layers"
panel: click tool (rock noise / cliff terraces / path in 2 clicks), radius, tile size
(256/512/1024 m), show toggle, clear. The bake's state + material textures now stay on the GPU
as the cache. Base mesh sinks inside the active tile so the detail mesh shows. Gizmo rings/lines
per volume. CPU heightmap ray-march for picking (three's raycaster only sees the flat plane).

**Verified** (`node web/test.js`, all green): volume outside tile → tile bit-identical; outside a
volume → bit-identical to no-volume tile; inside → 80k texels changed; deterministic;
1024² tile ~3–4 ms GPU, 6.6 ms incl. readback. Visual check: terraces + rock noise + path groove.

**Known** — material colours in the tile are still the cache's (2 m at 4000², ~8 m at 1024²
bakes), so colour patches look blocky up close. A detail-side material blend would fix it later.

**Next** — continent/tilt base mask (D8).

---

## 2026-12-03 15:4x EST — CP5.5 started: continent / tilt base mask

**Design** — all in `base_height` (still a pure per-texel function, so every level agrees):
- Regional tilt: + amplitude · tilt · (0.5 − dot(uv − 0.5, dir)) so the whole field falls toward
  one edge; most noise basins open up toward that coast.
- Continent mask: very-low-frequency fbm scales the relief (lowlands keep 35% of it), giving
  broad lowlands/uplands instead of uniform mountains.
- Plateau: blend toward terraced height (step `plateau_step`, sharp risers). With the mesa preset's
  thin hard strata this is what makes caprock mesas possible.
- New params in BaseHeightParams, UI sliders, preset defaults (mesa gets plateau).

**Done / verified** (`node web/test.js --big`, all green)
- `base_height` gained tilt (+dir), continent mask (+freq), plateau (+step, sharpness). UI sliders
  for tilt, tilt dir, continent, plateau; presets carry base-shape defaults (mesa: plateau 0.75,
  44 m benches = 2 strata layers) and move the plateau slider when picked.
- Alpine with tilt 0.25 / continent 0.6: long trunk rivers reaching the map edge instead of chains
  of closed lakes. Mesa: terraced benches and sandstone tablelands.
- Fill now converges faster (704 iterations at 1000² vs ~1000) because tilted basins are shallower.
- 4000²: 9.54 s sim / 9.64 s with readback. Headroom on the M4 is down to ~0.5 s; run-to-run
  spread is ~±0.3 s. If more work lands in the bake, the next lever is rgba16float flux.

---

## 2026-12-03 18:3x EST — jwap: tooltips + O(1) layer masks

Asks: hover tooltips on every parameter; realtime layers only show the last placement (the one
detail tile follows it); want unlimited volumes painted into a per-layer mask so evaluation is
~O(1) in volume count.

**Design**
- World-covering layer mask `rgba16float` at `maskCell` (default 2 m): r = rock weight,
  g = cliff weight, b = path weight, a = path target height *delta* (target − base; f16 keeps cm
  precision on a delta, not on an absolute height).
- `paint_volume` kernel: one volume per dispatch, dispatched over that volume's AABB only, reads
  mask (texture) writes a scratch storage texture, host copies the AABB back. Combine is order-
  independent: rock/cliff = max; path keeps whichever weight is larger (ties keep the old value).
  Placement cost ∝ the volume's area; removal = clear + repaint all.
- `detail_tile` drops the volume loop and samples the mask bilinearly → per-texel cost is O(1)
  in volume count. Per-volume layer params (rock amp/freq, cliff step/sharp) become per-layer
  globals in the layer panel; per-volume control is weight + shape. Fixed order: rock, cliff, path.
- Demo: the whole map is re-evaluated through detail_tile at display res after each paint, so every
  volume shows; the 0.5 m tile still follows the last click. Mask overlay toggle.

## 2026-12-03 — CP5.6: tooltips + per-layer world mask (verified)
- Every UI control has a hover tooltip (`TIPS` map in index.html → row/element `title`).
- Realtime volumes now paint a world rgba16float mask at 2 m (rock w, cliff w, path w, path target Δ) via `paint_volume.wgsl`, dispatched over each volume's AABB only. `detail_tile` reads the mask → evaluation cost independent of volume count.
- Whole map is relayered at display res, so every placed volume shows (previously only the latest). Mask overlay toggle added.
- Tradeoff: rock amp / cliff step are per-layer globals now; per-volume = shape + weight (strength) + path width.
- Verified: test.js all green (no change outside volume, deterministic, order-independent); tile 1 vol 42 ms vs 300 vols 65 ms (diff = paint cost); 38-volume screenshot OK, no console errors.

## 2026-12-03 — CP5.7: multi-biome seeding (verified)
- jwap: seed mesas/forests/mountains/plains into the base before the sim; 12×12 grid, random biome per cell, no blending yet.
- `common/biome.wgsl`: biome = hash(grid cell, seed) % count, a pure function, so no texture is needed and every kernel agrees. The biome table sits in the material buffer after the materials, 5 rows per biome.
- Per biome: base shape (relief, ridge, plateau+step, base offset, hills), rock weights and strata thickness, rain×, soil×, strata warp×, cover (erodibility×), wind×. Defined in `BIOMES` in bake.js.
- Height seam between cells: `biome_edge`, default 0.3 cell, 0 = hard steps. Materials are hard per cell. Material cache alpha = biome id; "show biomes" tint in the UI.
- Classic presets = one neutral biome. Same terrain up to 1-ulp float rounding in the base (FMA ordering); erosion amplifies that to ≤0.7 m locally. Not bit-identical to ed4faf7.
- Verified: test.js 30/30 (new: all 4 biomes placed, granite only in mountain cells, deterministic, seam 0 bakes). 4000²: biome 9.16 s, alpine 9.11 s sim, so no regression.

## 2026-12-04 — CP5.8: post-sim vegetation (verified)
- jwap chose option 1: vegetation decided after the sim, with a time-averaged moisture channel. Sim coupling comes later only if needed.
- New kernel `moist_accum` sums (water, discharge) every 8 finest-level steps. `derive_material` applies per-biome rules: forest → forest floor; plains/mountains/mesa → grass. Mountains have a 650 m treeline; mesa needs river moisture.
- First try used q_ref 0.05 and gave 41% grass, mesas included: median sheet flow is already ~0.2 m²/s. Recalibrated to q_ref = 4 with a ramp from q_ref/4.
- Cost: ~0.15–0.25 s at 4000² (9.24–9.38 s vs 9.12–9.15 s without). 12 samples give the same coverage as 25.
- Verified: test.js 35/35. New checks: veg grows; forest floor only in forest cells; mesa 9.5% grass; toggle off leaves the sim hash unchanged.

## 2026-12-04 — CP5.9: snow + mountain massifs (verified)
- jwap asked for snow deposition from biome moisture and altitude. Post-sim, in derive_material: the snowline drops with the rain multiplier (biome climate) and on north faces; steep faces stay bare.
- The default 850 m snowline gave 0.4% snow. Cause: mountain cells had no reliable mountains, because the shared base noise is km-scale and peaks fell to 200–300 m in its troughs.
- Massif attempt 1 (an additive dome) made smooth sand cones with bullseye strata. Attempt 2: an envelope over cell-scale ridged noise gives rugged peaks. Snowline default is now 600 m; snow covers 15–35% of mountain area depending on seed.
- Verified: test.js 38/38. New checks: snow mostly on mountains (88%, the rest on high wet forest); mesas bare; higher line means less snow; toggle off leaves the sim unchanged. 4000²: 9.36–9.50 s biome, 9.17 s alpine.

## 2026-12-04 — CP5.10: water momentum spike (verified, default off)
- jwap asked whether the pipes can represent momentum. Spike: advect the staggered face fluxes semi-Lagrangian inside the pipe model (`momentum` 0..1), with Manning friction and channel-gated friction-slope erosion.
- Fixed along the way: diagonal streaks from cell-centred projection; banding and doubled wet area from friction on the full flux; hillslope rilling from ungated S_f; +3.7 s from the scattered face sampler, fixed by precomputing faces in advect into rgba16float.
- Result at 4000²: clear meanders. They only appear with momentum on the coarse level. Cost about +0.6–1.0 s; machine noise is about ±0.4 s (classic measured 9.35–10.1 s), so the bake is over budget at ~10–11 s.
- Verified: test.js 42/42. New checks: momentum finite, deterministic, changes the result; 0 = classic exactly.

## 2026-12-04 — CP5.10b: 8-direction pipes fix momentum's right angles (verified)
- jwap: a longer bake is fine. He saw a strong x/y lock with right-angle bends in the momentum shot.
- Cause: 4 pipes make diagonal rivers an x/y staircase, and momentum lengthens each leg. New metric: mean |sin 2θ| of the water-surface flow direction on channels (isotropic 0.637). At 4000²: classic 0.595, 4-pipe momentum 0.564.
- Fix: 8-direction pipes (second flux texture, isotropic 0.8/0.2 stencil) plus D∞ momentum splitting. At 4000²: 0.644 with momentum, 0.637 without. Rivers bend smoothly and networks branch diagonally.
- UI default is now momentum 1 + 8 pipes. 4000²: 13.5 s biome map, 9.7 s alpine (--big). Classic path unchanged (tested).
- Verified: test.js all green incl. --big. New: isotropy beats classic; classic hash stable across momentum runs.

## 2026-12-04 — CP5.10c: residual 8-axis look → wander (verified)
- Metrics already near-isotropic after CP5.10b (channel c8 ≈ 0.006 at 4000², classic 0.11), so the leftover "8-axis"
  look is long *straight* runs: base noise is planar below ~100 m, so water has no reason to turn and the straight
  run reads as snapped to a grid direction.
- D∞ (Tarboton facet) slope for erosion when 8 pipes are on, plus isotropic 9-point creep Laplacian in hillslope.
  Both are correctness fixes; visually negligible on their own.
- New `micro` (base_height, metres of 45–180 m fbm bumps, world-space) and `hetero` (erode_water, ±fraction
  erodibility valnoise at 160/45 m). UI defaults micro 5, hetero 0.5; DEFAULT_EROSION/raw bake keep 0 so classic
  hashes are unchanged. 4000² biome map: channels visibly wander, the straight diagonal runs break up; isotropy
  unchanged (c8 0.006→0.008), bake 14.4→15.3 s (noise ±0.4).
- Tests: classic-vs-momentum isotropy test pins micro/hetero 0; new test for micro+hetero finite/deterministic/isotropic.

## 2026-12-04 — CP5.10d: momentum no longer locks rivers onto the 8 pipe directions (verified)
- jwap: with momentum 1 rivers still favour the diagonals; momentum 0 looks better. My earlier metric (water-surface
  slope) missed it. New diagnostic `keepFlux` → `__tf.flowStats`: discharge-vector directions from the final pipe
  fluxes (c4/c8/hist, q > 0.5 and q > 5 m²/s). 2048² rivers: momentum 0 c8 0.02–0.05, momentum 1 c8 0.13–0.15
  (3 seeds), peaks at 0° and 45°.
- Cause: the advected momentum was split D∞-style into the 2 bracketing pipes. Flow exactly along a pipe goes to ONE
  neighbour (no spreading) while in-between angles split over two, so 8-direction channels stayed sharpest and won.
- Fix: deposit momentum in the same pattern a surface slope along it would push water: pipe k gets
  c_k·max(0, m̂·o_k) (0.8 axis / 0.2 diagonal, the isotropic 9-point weights), scaled to |m|/1.2. Vector sum is exactly
  m and the spread is the same at every angle. Rivers c8 0.05–0.07 (3 seeds). Manning speed now uses the vector speed.
- Tried and rejected: unit/half diagonal vector weights and slope-equal conductances (swapped the bias to diagonals
  or axes, and broke momentum-0 isotropy); a (1+cos)² kernel over 8 pipes (still diagonal-heavy).
- Tests: --big adds the 2048² river-direction check (c8 < 0.1); the 512² surface-slope check is just a sanity bound now.

## 2026-12-04 — CP5.11: mesas with caprock cliffs and carved canyons (verified)
- jwap: mesa biome has no steep cliff faces and canyons don't look carved. Causes: (1) terrace risers spanned 20% of
  each 44 m step, so initial "cliffs" were ~45° ramps; (2) strata were random soft rocks, nothing held an edge;
  (3) creep diffused bare rock, rounding every rim; (4) mesa cells were low, flat and sediment-buried (rain 0.4).
- New rock `caprock` (last rock, never picked by weights): erodibility 0.12, talus 5 (79°), bedrock creep 0.
  Materials now carry a bedrock creep factor in MATS .w (1 = old behaviour). Material ids after granite shift by one
  (path 6, grass 7, forest floor 8, snow 9); index.html uses PATH_MATERIAL, tests updated.
- BIOME_ROWS 8; row 7 = (plateau riser sharpness, cap fraction, tableland height, 0). Cap: top `cap` fraction of
  every stratum is caprock (material.wgsl). Hillslope creep is per pair × the higher texel's creep factor unless it
  has ≥ 0.5 m loose cover; neighbour material is only looked up in cap biomes, so other biomes are bit-identical.
- Tableland: noise-bent plateau envelope inside each cap cell (base_height), instead of raising the whole cell,
  which made straight escarpments along the biome grid.
- Mesa biome: strata 48 = plateau step 48, cap 0.25, sharpness 0.96, plateau 0.9, relief 0.35, table 0.3, rain 0.6.
  Result: flat-topped tablelands with cap cliffs, scree slopes below and dendritic canyons cut into the tops;
  >70° texels in a mesa crop 0.14% → 2.3%. Bake time unchanged within noise (4000² ~15 s on the biome map).
- Tests: material ids, "dry mesas stay bare" now < 1% of snow (a raised tableland catches a few texels at seams),
  micro/hetero surface-isotropy bound 0.6 (512² noise).

## 2026-12-04 — CP5.12: Voronoi biome cells; 8-direction pipes only (verified)
- jwap: biome grid → Voronoi cells; make 8-dir pipes the only implementation.
- Voronoi: one jittered seed per lattice square (5–95% of the square), nearest seed wins (3×3 search),
  seeds outside the map exist so edge cells aren't clipped squares. Height blend over the 9 nearby
  seeds, weight 1 − smoothstep(0, edge, d_i − d1), normalised; massif/tableland centred on the seed.
  Single-biome presets skip all of it (bit-identical path). Test: share of x-direction biome changes in
  the 12 busiest columns 0.094 (grid: ~1).
- biome_texel became 9 hashes, and the caprock creep rule calls it for all 8 neighbours each step
  (18.2 s biome map). Now cached in ground.z (rgba32float) by level_init; hillslope only reads
  neighbour biomes when FLAG_CAP_BIOMES is set. Biome map 4000²: 15.7 s vs 15.0 s on the grid (A/B,
  same session; the GPU runs ~40% slower than earlier today, alpine A/B 14.5 s on both HEAD and new,
  so --big at 14.5 s is machine state, not a regression).
- 4-pipe path removed: PIPES8 flag, FD stubs, the bracketing momentum split, D8 drop, 4-neighbour
  creep, `pipes8` cfg and the UI checkbox. Momentum-0 bakes now run on 8 pipes.
- UI: "biome grid" → "biome cells"; tooltips updated.

## 2026-12-05 — CP5.13: outer lowlands ring + plateau; wind field with moisture (verified)
- jwap: cells outside the unit circle → special lowland grassland, map becomes a plateau; wind travels freely from
  the outside toward the centre with turbulence and terrain blocking, carrying moisture.
- Lowlands: new biome `lowlands` (last in the list; low relief, grass anywhere). Biome meta row before the biome rows
  (MATS[biome_base − 1]) = (outer id + 1, interior lift, radius, 0). biome_cell: seed outside the circle → outer,
  else hash among the rest. base_height lifts every non-outer biome by `lift` (0.2 × amplitude = 180 m), so the
  ring's Voronoi border is an escarpment. UI "plateau lift" slider.
- Wind field (wind_field.wgsl, common/wind.wgsl): fixed 256² grid shared by all levels, rgba32float ping-pong
  (vx, vy, moisture, rain factor). Per iteration: inward target rotated by turbulence fBm (wind_turb × π), mixed with
  the wind carried from upwind (semi-Lagrangian, wind_inertia 0.8) so deflections persist; uphill component turned
  along contours on slopes > ~0.03–0.3; moisture enters saturated from off-map, loses wind_rain_base × (1 + wind_oro ×
  climb) per texel. Rain factor = (1 + q)/2 × (1 + oro·climb)/(1 + oro/2·descent): fully q-limited rain made the
  interior a sediment desert with unrivered peaks. 512 iterations before level 0, 32 before later levels, 2 per wind
  step (always even, result in W[0]).
- Consumers: erode_water rain × rain factor (wind_moist blends it in), derive_material moisture (veg + snow) × the
  same, wind_lift/wind_settle use the local direction and strength instead of the global wind_angle (removed,
  wind_dir_x/y → wind_turb/wind_inertia). UI: wind dir → wind turbulence; new wind moisture slider.
- Snowline default 600 → 800 m (everything inside sits 180 m higher). Snow mesa test bound 3%.
- Tests: five biomes, lowlands ring/plateau check, wind field finite/inward/drying. 4000² biome map 16.0 s
  (Voronoi alone 15.7 s); alpine --big 14.7 s (machine still in its slow state).
- Gotchas: `meta` and `target` are reserved words in WGSL; no "name:" patterns in erosion_params comments.

## 2026-12-06 — CP5.14: continuous vegetation cover from moisture + soil condition (verified)
- jwap: huge mounds of dry dead sediment around the mountains, and the dark-green vegetation boundary is sharp and
  unnatural; generate coverage from wind moisture, ground moisture and the thickness/condition of the sediment.
- Was: a per-texel AND of hard thresholds (soil ≥, slope ≤, moisture ≥ …) → one material id, rendered flat.
- Now `derive_material` computes cover 0..1 and tree cover 0..1 into a new `veg_out` texture (+ soil moisture, bare
  id); the material id is the dominant layer. Factors: moisture (wind-moistened rain blended across cell borders ×
  soil holding + river wetness + sheet flow), soil depth (floor 0.4), slope, altitude (alpine cover above the
  treeline instead of none), ponding, stability, fBm patchiness. See docs/00-architecture.md "Vegetation cover".
- Sediment condition: `moist_accum` sums |Δh| between moisture samples (read-write r32float pair). Loose ground
  that keeps moving (×3 near repose) loses cover against `veg_disturb` 0.3 m/sample. Bedrock still lowering under
  the sim doesn't count (it made whole mountain cells bare at 0.05).
- Hard edges fixed at the source: veg rules and the biome rain multiplier are blended across Voronoi borders
  (they stepped along straight cell edges); forest = grass ground cover + trees ramping in over a wide band with
  stand noise, and trees lean less on soil depth (the old forest was dark blobs on soil pockets).
- Mountains treeline 650 → 780 m (was set before the +180 m plateau lift).
- Renderer: groundColor blends bare → grass (dry … lush by moisture) → forest; loose sediment darkens when damp.
- Finding, not fixed: the biggest tan domes are plains/mountain cells buried under 80–155 m of loose sediment, made by
  the hillslope/thermal pass (thermal 0 → mountain mean loose 21.7 → 4.2 m, plains 24.9 → 10.9 m; wind off: no
  change). They also sit in the wind's rain shadow (rain × 0.25–0.4), so they stay sparse dry grass.
- 2048² biome map: bare-sediment texels 37.6% → 28.5%, grass 18.5% → 29.3%. 4000² biome map 16.1 s (16.1 before,
  same session). Tests: forest may spill < 10% over borders (3.2%), mesa snow < 5% (blended climate: 4.4%), new
  continuous-cover / disturbance / toggle-clears-cover checks. All pass incl. --big.
- Gotcha: `patch` is a reserved word in WGSL too.

## 2026-12-09 — CP5.15: project folders for biome / rock / vegetation authoring (verified)
- jwap: authoring like EffectOven: open a local folder as a project; define biomes (base noise, sediment layers, base
  moisture), rock types, vegetation types; existing ones as presets; preview a biome alone or in the cell view.
- New `web/project.js` (FIELDS schema, presets from BIOMES/MATERIALS, clean, rename refs, compile → materials +
  biome list), `web/projectfs.js` (File System Access folder, IndexedDB handle, .trash), `web/projectpanel.js`
  (right panel: Layout / Biomes / Rocks / Vegetation tabs, inspector, + New from preset, duplicate, rename, delete,
  Preview alone / Preview in cells). Design + decisions: docs/authoring.md.
- Shaders unchanged. Vegetation rules now live on vegetation types (5 ground types named after the old biomes' rules +
  'broadleaf forest' trees); materials are compiled per project, so the page uses the bake's material list
  (`__tf.materials`, palette, groundColor per-biome veg colours, path id via `cache.pathMaterial`).
- Left panel: biome cells / seam / plateau lift sliders moved into the project layout; preset select gains
  "one biome (project)" with a biome picker. Regenerate overrides biomeGrid/biomeEdge/plateauLift still apply per call.
- Rock order changes strata picks, so project.json stores the definition order (first test run caught it: files
  loaded alphabetically baked differently).
- Default project bakes bit-identically to before (stateHash 8562e634). Tests: folder round-trip in OPFS, edit saved
  + changes bake, one-biome preview, custom rock used by a new biome, rename updates refs/layout, delete → .trash.
  Material-id tests now look ids up by name (snow 9 → 13). All pass.
- publish.sh copies the three new modules.

## 2026-12-17 — Renamed to ATLAS Cakery; pushed to GitHub
- jwap: rename the project "ATLAS Cakery" and upload it to https://github.com/jwapobie/atlas-cakery (public).
- Renamed user-facing name (page title/header, README, PLAN, docs, shader/JS header comments), Godot addon path in
  docs → `addons/atlas_cakery/`, local dir `terraforge/` → `atlas-cakery/`, publish target → `filesrv/atlas-cakery/`
  (live at https://files.jwapobie.nya.je/atlas-cakery/; old /terraforge/ URL now redirects there).
- Project file format tag → `atlas-cakery-project` (not checked on load, so older project.json files still open);
  IndexedDB/picker ids renamed too, so a previously remembered folder must be re-opened once.
- Earlier LOG entries keep the old name as history.

## 2026-12-17 — Collapsible panels + touch / small-tablet pass (verified)
- jwap: panels collapse by clicking their titles; check touchscreen / small-tablet compatibility.
- Left panel is two foldable sections ("ATLAS Cakery · bake", "Realtime layers"; Rebake + stats stay visible); the
  Project panel folds from its title. ▾/▸ markers, keyboard Enter/Space, state kept in localStorage
  (`atlas-cakery.folded`). First visit on ≤ 900 px wide screens starts with Project folded; ≤ 600 px also folds layers.
- Touch: `(pointer: coarse)` CSS gives finger-sized rows/buttons/list items/number fields; selects and number inputs
  are 16 px so iOS doesn't zoom on focus; panels scroll with overscroll contained; canvas `touch-action: none`;
  dvh heights for mobile toolbars. ≤ 720 px wide: Project panel docks at the bottom, bake panel at the top, each ≤ half height.
- Tooltips were hover-only: tapping a label now shows its tip in a toast for 5 s.
- Terrain taps: touch dead zone 12 px (mouse 4 px); a gesture that ever had two fingers down never places a volume.
- Fix (also desktop): selects in the left panel could overflow its edge.
- New `web/test-touch.js` (emulated touch tablet landscape/portrait, phone, desktop): folds, tip, tap places 1
  volume, pinch places 0, fold state persists, no horizontal overflow, no errors. All pass; web/test.js all good.
- Not testable here: real iPad Safari / Android Chrome. Project folders need desktop Chrome/Edge (no File System
  Access directory picker on iOS/Android), so on tablets edits stay in the tab. Big bakes (2048²+) may exceed tablet GPU memory.

## 2026-12-17 — Stats foldable too
- jwap: make the bottom statistics collapsible. Stats is now a third foldable section ("Stats") in the left panel, same
  as the others (remembered; starts folded on ≤ 600 px screens). test-touch.js checks it folds; test.js all good.
