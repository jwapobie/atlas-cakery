# Authoring: project folders

Biomes, rock types and vegetation types as files in a project folder, edited in the Project panel (right side of the
demo). Code: `web/project.js` (model, presets, compiler; no DOM), `web/projectfs.js` (folder), `web/projectpanel.js` (UI).
Same approach as EffectOven's catalog.

## Folder layout

```
<project>/project.json                  cell layout + definition order
<project>/biomes/mountains.biome.json   one file per definition; the file name is the name
<project>/rocks/granite.rock.json
<project>/vegetation/prairie.veg.json
<project>/.trash/                       deleted files, with the time in their names
```

## What each kind holds

Field tables live in `FIELDS` in `project.js`; the inspector, the defaults and the cleaner all read them.

- **Biome**: map colour; base shape (relief ×, ridge, rolling hills, base offset, massif, terracing, terrace step,
  riser sharpness, tableland); sediment & rock layers (loose soil ×, stratum m, strata warp ×, caprock fraction, rock
  weights by rock name); climate (base moisture × = rain multiplier, wind ×, ground cover × on erodibility); vegetation
  (a ground cover type and an optional tree type, by name).
- **Rock type**: role (`rock`, `caprock`: at most one, the hard top of strata in biomes with a caprock fraction;
  `sediment`: exactly one, the loose layer), colour, erodibility, talus tan, wind abrasion, creep.
- **Vegetation type**: kind (`ground` or `trees`), lush and dry colours; ground: moisture for full cover, soil depth,
  max slope, treeline, max standing water; trees: the ground-cover density above which trees take over.
- **project.json**: which biomes are in the cells (and their order: the hash picks by list position), the outer ring
  biome, cells per side, seam width, ring radius, plateau lift, and `order` per kind.

## Decisions

- The compiler (`compile`) turns a project into what `Baker.bake` already took: `materials` (sediment, rocks in
  order, caprock last, gravel path, every vegetation type, snow) and the biome list with bake.js's field names. The
  shaders did not change. Vegetation rules move from biomes to vegetation types; the compiler copies a biome's ground
  type's rules into its rows 5–6 and the tree type's threshold into row 7.w.
- The built-in project (`defaultProject`) is the old `BIOMES`/`MATERIALS` split into files. It bakes bit-identically to
  the pre-project biome cells (test). Every preset can seed a new item ("+ New… → from preset").
- Rock order is part of the result (strata pick by cumulative weight in order), so `project.json` records each kind's
  order; files alone have none.
- Names are ids. Rename rewrites every reference (biome rock weights, vegetation refs, the layout) and moves the file;
  delete clears references and moves the file to `.trash`. Vegetation and rock names share the material namespace, so
  they can't clash with each other or with `gravel path` / `snow`.
- Every edit is saved to its file 0.4 s later. ⟳ Reload reads the folder again after outside edits.
- Problems that still bake (missing refs, a cap fraction without a caprock, no rock weights) show as warnings under the
  panel; ones that can't (no sediment, two caprocks, > 8 rocks) as errors, and the bake fails with the message.
- Previews: "Preview alone" bakes one biome over every cell (compiled as the biome twice so the base takes the Voronoi
  path and every cell gets its own massif/tableland; no plateau lift). "Preview in cells" / "Preview cells" bakes the
  layout. The left panel's preset select has the same two modes (`biome cells (project)`, `one biome (project)`).
- No folder: the panel edits the built-in project in memory. Folders need the File System Access API (Chromium);
  the handle lives in IndexedDB, Reconnect re-asks permission after a reload. Tests use the browser's private file
  system, remembered by path in localStorage (reading such a handle from IndexedDB closes the page in Chromium).
- Global world noise (amplitude, frequency, octaves, warp, tilt, continent) and sim settings stay on the left panel,
  not in the project.
