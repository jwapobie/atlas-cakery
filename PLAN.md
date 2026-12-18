# PLAN — ATLAS Cakery terrain pipeline

Working title. Folder/name is cheap to change; say the word and I'll rename.

Goal: one WGSL kernel set + one manifest that drives **both** a Three.js/WebGPU demo page and a
Godot 4.7 addon (Vulkan RenderingDevice). Bake stage runs once per world, detail stage runs at
runtime on top of the baked cache.

Status legend: `[ ]` todo, `[~]` in progress, `[x]` done, `[!]` blocked/needs a decision from jwap.

---

## Non-goals (for now)

- Textured/PBR terrain. Flat color per material only.
- GPU-driven mesh generation (chunked LOD, indirect draws). Demo renders one displaced grid; the
  addon will hand heights to whatever mesh scheme the host project wants.
- Water rendering, vegetation, snow sim. Water is a sim channel only.
- Editing terrain in-engine (brushes, painting). Read-only consumption of the baked cache.

## Hard constraints

- Rust only as a build tool for naga (D1); no glslang.
- Kernels must be valid WGSL *and* valid SPIR-V after naga, with identical bindings.
- ≤4 storage textures and ≤4 storage buffers bound per kernel (WebGPU spec default; Chrome on
  Apple gives 8/10, SwiftShader gives 4/10 — design to the default so it also runs on other
  browsers and so Godot's Vulkan bindings stay simple).
- No push constants anywhere (WGSL has none, and they are the one thing that does not
  round-trip through SPIR-V into a portable params block).
- Sim must be **gather-based** (each output texel reads its inputs) wherever feasible. Atomics
  and scatter loops make results ordering-dependent, which kills cross-backend reproducibility.

---

## Checkpoints

Each checkpoint = a working, testable artifact + a LOG.md entry + a Discord note. jwap can steer
at any of them.

### CP0 — plan + skeleton `[x]` (2026-12-03)
- Docs: this file, `docs/00-architecture.md`, `LOG.md`, `README.md`.
- Build tool: `tools/build-shaders.mjs` (include expansion + manifest validation + dist emit).
- First kernel: `shaders/base_height.wgsl` (ridged fBm height seed).
- WebGPU probe: confirmed headless Chromium on the Apple GPU exposes WebGPU (Metal 3,
  8 storage textures/stage, 16k textures, `timestamp-query` available). Test path is viable.
- Exit: docs written; nothing rendered yet.

### CP1 — demo page renders a seeded base heightfield `[x]` (2026-12-03)
- `web/index.html`: three r187 WebGPU renderer, orbit camera, flat-shaded displaced grid,
  controls for resolution/seed/world size/amplitude/frequency.
- Readback path: GPU storage texture → `copyTextureToBuffer` → `DataTexture` → material samples it
  in `positionNode`/`normalNode`. Deliberately dumb and backend-safe.
- Playwright test `web/test.js`: page boots, heights finite and non-constant, same seed twice
  gives the same hash, screenshot is not black.
- Exit: `node web/test.js` green; screenshot in `preview.png`.

### CP2 — hydraulic erosion bake (the real physics) `[x]` (2026-12-03)
- Virtual-pipe / flux model: height `h`, water `w`, 4-direction outflow `f`, sediment `s`,
  deposition/erosion params per texel from the material map.
- Discrete step decomposition flagged as "potential race" (outflow read from previous step only
  for the first passes) — this needs a design decision, see open questions.
- Uniform-buffer params + progress via chunked dispatch (N rows per submit) so the page stays
  responsive and reports a progress bar.
- Golden hash + timing table at 512²/1024²/2000²/4000². Budget: full 4000² bake ≤ 10 s on desktop.
- Coarse-to-fine schedule (O4): e.g. 1000² long run → upsample → 4000² short refine.
- Exit: visible valleys/drainage networks, deterministic across runs, timing documented.

### CP3 — wind / aeolian pass + materials `[x]` (2026-12-03)
- Wind: directional advection of a loose-material field with slope- and material-dependent
  entrainment, plus an abrasion term that lowers exposed rock on the windward side.
- Material map (`rgba8unorm`): material id + hardness + stability + rainfall; per-material
  properties in a storage buffer of 16-byte records.
- Exit: two presets (e.g. "mesa" and "alpine") look materially different; erosion params read
  from the material map, not from a single global.

### CP4 — cross-compile + Godot addon skeleton `[ ]` (on hold: jwap wants the tooling solid first)
- WGSL → SPIR-V for Godot via `naga` (D1).
- `addons/atlas_cakery/`: Godot 4.7 C# addon that loads the SPIR-V, creates the same uniform sets,
  dispatches the same kernels, and writes the same cache file format.
- Parity test: same seed+params on web and in Godot → heightmap diff stats (max/mean abs diff).
  Float ops are *not* bit-identical across Metal/Vulkan, so the acceptance criterion is a
  tolerance (target: max |Δ| < 1 cm over an 8000 m field), not equality.
- Exit: Godot runs the bake headlessly and produces a cache the demo page can also load.

### CP5 — realtime detail layers + influence volumes `[x]` (2026-12-03, no sim, D4)
- Detail kernels at higher texel density (e.g. 0.5 m) over masked regions only.
- Influence volumes: spheres/boxes with a layer id + blend weight, evaluated in the kernel by
  world-space AABB test, so dispatch is bounded to touched tiles.
- Layers: extra rocky noise, cliff carving, path flattening. Each is a small kernel writing a
  sparse detail cache.
- Exit: demo lets you place a volume and see the layer appear inside it only.

### CP5.5 — continent / tilt base mask `[x]` (2026-12-03, D8)
- Large-scale drainage in the base: a continent/tilt mask so basins drain to a coast instead of
  filling into marsh; plateau/terrace shaping so caprock mesas are possible.

### CP5.7 — multi-biome seeding `[x]` (2026-12-03, D9)
- Biomes seeded into the base before the sim: mountains, mesa, forest, plains. Each has its own base
  shape, rocks, strata, rain, soil, cover and wind (`BIOMES` in `web/bake.js`).
- Layout v1: 12×12 grid, hash-picked biome per cell. Materials hard per cell; height has a tunable
  seam (default 0.3 cell, 0 = hard step).
- Next: jittered/noisy borders and material blending into neighbours (jwap: "no blending for now").

### CP5.8 — vegetation materials, post-sim `[x]` (2026-12-04, D10)
- Grass / forest floor decided after the sim in `derive_material` from per-biome rules (soil, slope,
  treeline, moisture, standing water). Moisture = rain multiplier + 2 x wetness near time-averaged
  river discharge (`moist_accum`, every 8 steps of the finest level).
- Static: does not feed back into erosion. Coupled vegetation (option 2) only if the flat per-biome
  `cover` reads wrong.

### CP5.9 — snow pass + mountain massifs `[x]` (2026-12-04)
- Post-sim snow in `derive_material`, after vegetation, overriding it. A texel is snow when it is above
  line = snow_line − 250 m·(rain mult − 1) − 80 m·northness ± 30 m jitter, and its slope is under ~50°.
- Mountain biome `massif`: a per-cell envelope over cell-scale ridged noise, so every mountain cell
  has peaks (before this, cells in shared-noise troughs topped out at 200–300 m).

### CP5.10 — water momentum + 8-direction pipes `[x]` (2026-12-04)
- Semi-Lagrangian advection of the staggered face fluxes (momentum density hu) inside the pipe
  model, blended by `momentum` (0 = classic pipes exactly). Manning friction on the carried-over
  part. Friction-slope erosion only in channels ≥ 0.1–0.5 m deep.
- Result: rivers meander at 4000². The meanders form on the coarse level, so momentum has to run on
  all levels. Cost about +0.6–1.0 s at 4000², which puts the bake at ~10–11 s: over budget.
- jwap: a longer bake is OK; he spotted right-angle bends. Cause: the 4-pipe staircase, which
  momentum stretches out. Fix: 8-direction pipes (`pipes8`, isotropic 4:1 stencil) and D∞ momentum
  split. Flow isotropy |sin2θ| at 4000² went from 0.595 (classic) to 0.644; ideal 0.637.
- UI default is now momentum 1 + 8 pipes. 4000²: biome map ~13.5 s, alpine ~9.7 s. Next lever:
  rgba16float flux.

### CP6 — caches, streaming, and packaging `[ ]`
- Cache format `.tfc` (see architecture doc), on-disk in Godot, in-memory + IndexedDB option on web.
- Tile/streaming plan for 4000² base + detail caches.
- Exit: reload from disk cache is <1s and byte-identical to the freshly baked result.

---

## Decisions (jwap, 2026-12-03)

- **D1 (was O1) — naga.** Approved: Rust via Homebrew + `cargo install naga-cli`. WGSL is the single
  source, and naga emits SPIR-V for Godot as a build step.
- **D2 (was O2) — erosion model.** Virtual pipes for the bake.
- **D3 (was O3) — no tiling.** Bake the whole grid in one pass. Cost per step is O(texels), and
  tiling does not reduce it; it only lowers peak memory, which a desktop GPU does not need. Target is
  desktop PC, with **bake ≤ 10 s at 4000²**. Memory budget: channel-split r32float (h, w, s,
  4-dir flux), about 0.5–0.9 GB with ping-pong. Use f16 for flux if that gets tight.
- **D4 — the "runtime" layers are realtime layers.** No sim after the bake. Detail layers are pure
  functions of (baked cache, influence volumes, world position), evaluated on demand at higher
  density. CP5 is written against that.
- **D5 (was O5) — repo.** Its own git repo at `atlas-cakery/` (`main`), pushed to
  <https://github.com/jwapobie/atlas-cakery> (public). Commit and push straight to `main`, no PRs (jwap, 2026-12-17).

- **D10 — vegetation as a post-sim pass first** (option 1), with a time-averaged moisture channel;
  sim-coupled vegetation later if needed (jwap, 2026-12-04).
- **D9 — multi-biome seeding** at the bake stage, before erosion; 12×12 random grid first, blending
  later (jwap, 2026-12-03).
- **D8 — order:** CP5 realtime layers next, then the continent/tilt base mask (jwap, 2026-12-03).
- **D7 — Godot addon on hold** until the web tooling is solid (jwap, 2026-12-03).
- **D6 — continent/tilt base mask: later** (jwap, 2026-12-03). Big filled bowls reading as wetland is
  accepted for now.

## Open questions for jwap

**O4 — coarse-to-fine.** Still open; I'm planning to try it inside the 10 s budget (see CP2).
A pipe sim moves water about one texel per step, so draining a 4000-texel field takes thousands
of steps at full res: total cost ≈ texels × steps, and steps grow with resolution. Solving the
long-range drainage at 1000² then upsampling and refining at 4000² for a few hundred steps
should fit the budget. Will measure both.
