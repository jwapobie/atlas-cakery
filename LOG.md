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
