# ATLAS Cakery

Terrain pipeline with one WGSL kernel set driving two hosts: a Three.js/WebGPU demo page and a
Godot 4.7 addon (Vulkan `RenderingDevice`). Two stages: a baked erosion pass at 2 m/texel over an
8000 m field, then runtime detail layers masked by influence volumes. Flat-color rendering.

Everything here is a work in progress; see `PLAN.md` for checkpoints and open questions, `LOG.md`
for where the last session stopped, `docs/00-architecture.md` for the design.

## Layout

```
shaders/        WGSL kernels + manifest.json (the source of truth for both hosts)
tools/          build-shaders.mjs — include expansion, manifest validation, param offsets
dist/           generated (do not edit)
web/            three.js WebGPU demo + playwright test; project.js/projectfs.js/projectpanel.js
                = biome/rock/vegetation authoring in a project folder (docs/authoring.md)
addons/         Godot 4.7 addon (CP4+, not written yet)
```

## Live demo

<https://files.jwapobie.nya.je/atlas-cakery/> — republish with `tools/publish.sh` (copies
`web/index.html`, `web/bake.js`, the three `web/project*.js`, `dist/kernels.js` into the workspace `filesrv/atlas-cakery/`).

## Run the demo

```
python3 -m http.server 8848            # from the repo root, serves web/ + dist/
open http://localhost:8848/web/
```
Needs a WebGPU browser (Chrome/Edge 113+, Safari 18+). The page says so if it's missing.

## Build shaders / test

```
node tools/build-shaders.mjs           # wgsl -> dist/, manifest offsets resolved
node web/test.js                       # headless GPU test, needs playwright-core in NODE_PATH
```

Tests use the local Chrome for Testing at `~/Library/Caches/ms-playwright/chromium-1243` and
`NODE_PATH=/tmp/castcheck/node_modules`, same rig as the `erosion/` bench.
