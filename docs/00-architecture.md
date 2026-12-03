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
        └── addons/terraforge/  Godot 4.7 C#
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

## Channels (baked stage)

State is split across separate textures because WebGPU gives 4 storage texture slots per stage and
because half of these don't need 32-bit:

| texture | format | contents | notes |
|---|---|---|---|
| `state_a` | `rgba32float` | height, water depth, sediment, flow accumulation | ping-ponged |
| `state_b` | `rgba32float` | outflow L/R/B/T (virtual pipes) | ping-ponged, only during the hydraulic pass |
| `material` | `rgba8unorm` | material id, hardness, stability, spare | written by seed pass, read-only during sim |
| `normal` | `rgba16float` | derived normal xz + AO | derived after bake |

`r32float` cannot be filtered in WebGPU without `float32-filterable`; everything samples by
`textureLoad` at integer coords, so that's not a limitation, but the *display* path uses
`r32float` + nearest and does its own bilinear in the vertex/normal code where needed.

**r8flipmask-style single-channel 8-bit storage is not a valid WebGPU storage format.** 8-bit
storage means `rgba8*`. Any place we want a 1-byte mask, it's either `rgba8unorm` (wasteful but
fine) or `r32uint` bit-packed (channels share one 32-bit word — the cheapest option for the
material map once there are 4+ 8-bit fields).

## Simulation model

Baked stage, in dispatch order per iteration:

1. `seed_height` — noise base (fBm + ridged, per-material blend factors). Once.
2. `seed_rain` — rainfall from an orographic proxy (upwind slope + a low-frequency noise mask). Once.
3. `hydraulic` — virtual pipes:
   - compute outflow to the 4 neighbours from water depth + slope, scaled by `dt * A * g / l`
   - total outflow cannot exceed available water (scale down by `min(1, w / sum_out)`)
   - flux in = sum of neighbour outflows to me → `dw`
   - sediment capacity ∝ `slope * flux * velocity`; erode/deposit with a material hardness term
   - update `h`, `w`, `s` (`state_a`), and `outflow` (`state_b`)
   - 2 textures in, 2 out, 1 uniform buffer, one material texture read → 3 storage slots.
4. `thermal` — talus slumping: move excess above the material's angle of repose to the steepest
   neighbours. Gather form; equal split, no atomics.
5. `wind` — directional advection of the loose-material field, entrainment ∝ exposure (normal
   against the wind), deposition in the lee. Implemented as a semi-Lagrangian gather along the wind
   vector, so it is order-independent.
6. `derive` — normals, flow accumulation shading data, AO bake.

Every step is a **gather**: an invocation reads its own texel plus neighbours and writes only its
own texel. No `atomic<u32>`, no random writes. That is what makes tiling with a halo valid and
makes Metal-vs-Vulkan parity plausible.

Tileability: hydraulic/thermal/wind are all local within `dt`-bounded flow distance, so a bake over
a tile needs a halo of ~8–16 texels (flow speed × iterations). Stitch tiles on write.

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

## Detail stage

Detail layers are kernels that take (baked height, material, volume list, seeds) and produce a
*tile-local* height delta. Influence volumes live in a storage buffer of records
`{ center.xyz, extents.xyz, layer_id, weight, falloff }`, and the host dispatches only the tiles
whose AABB intersects a volume. Each layer kernel tests containment in-world space, so an
unaffected tile costs nothing.

Layer kernels are free to be less portable-strict than the bake (they run where the artifact is,
not as a shared cache), but they stay WGSL so the Godot side keeps working.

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
