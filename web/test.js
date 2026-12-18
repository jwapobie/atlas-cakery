// ATLAS Cakery headless test.
//
//   NODE_PATH=/tmp/castcheck/node_modules node web/test.js [--big]
//
// Drives the page on the real GPU (Metal via Chrome for Testing) and asserts:
//   noise-only bake: finite, in range, same seed -> same hash, different seed -> different hash
//   erosion bake:    finite, actually carves, deterministic, timing reported per level
//   --big:           full 4000² (8 km at 2 m) bake under the 10 s budget
// Writes web/preview.png (3D view) and web/preview_top.png (top-down hillshade + water).

const fs = require('node:fs');
const path = require('node:path');
const { serve, launch } = require('./rig.js');
const topdown = require('./topdown.js');

const BIG = process.argv.includes('--big');
let fails = 0;
const ok = (cond, msg, extra = '') => {
  if (!cond) fails++;
  console.log(`  ${cond ? 'ok  ' : 'FAIL'} ${msg}${extra ? ' — ' + extra : ''}`);
  return cond;
};

(async () => {
  const server = await serve();
  const { browser, page, errs } = await launch();
  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${server.address().port}/web/index.html?noboot=1`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() => window.__tf && window.__tf.ready !== undefined, null, { timeout: 120000 });
  const ready = await page.evaluate(() => ({ ready: window.__tf.ready, error: window.__tf.error, adapter: window.__tf.adapter }));
  console.log('boot in', Date.now() - t0, 'ms  adapter', JSON.stringify(ready.adapter));
  if (!ok(ready.ready === true, 'page boots with WebGPU', ready.error || '')) process.exit(1);

  const bake = (o) => page.evaluate(async (o) => {
    window.__tf.stats = null;
    await window.__tf.regenerate(o);
    const s = window.__tf.stats;
    return s ? { ...s } : { error: window.__tf.error };
  }, o);

  // ---- noise only
  const n1 = await bake({ size: 256, seed: 1337, erode: false });
  ok(n1.bad === 0, 'noise: no NaN/Inf', `${n1.bad} bad`);
  ok(n1.max > n1.min && n1.min >= 0 && n1.max <= 900.5 * 1.05, 'noise: heights vary within amplitude', `${n1.min.toFixed(1)}..${n1.max.toFixed(1)}`);
  const n1b = await bake({ size: 256, seed: 1337, erode: false });
  ok(n1b.hash === n1.hash, 'noise: same seed is deterministic', `${n1.hash} vs ${n1b.hash}`);
  const n2 = await bake({ size: 256, seed: 4242, erode: false });
  ok(n2.hash !== n1.hash, 'noise: different seed changes terrain');

  // ---- erosion
  const e1 = await bake({ size: 512, seed: 1337, erode: true });
  ok(e1.bad === 0, 'erosion: no NaN/Inf', `${e1.bad} bad`);
  ok(e1.delta && e1.delta.carve < -10 && e1.delta.meanAbs > 1, 'erosion: carves the terrain', JSON.stringify(e1.delta));
  ok(e1.wetFrac > 0.01 && e1.wetFrac < 0.6, 'erosion: water present but not flooding', `${(e1.wetFrac * 100).toFixed(1)}% wet`);
  console.log('  levels', e1.timings.map((t) => `${t.size}²×${t.steps}=${t.ms.toFixed(0)}ms`).join('  '));
  const e1b = await bake({ size: 512, seed: 1337, erode: true });
  ok(e1b.stateHash === e1.stateHash, 'erosion: same seed is deterministic (full state)', `${e1.stateHash} vs ${e1b.stateHash}`);

  // ---- materials + presets
  const alp = await bake({ size: 512, seed: 1337, erode: true, preset: 'alpine' });
  const mes = await bake({ size: 512, seed: 1337, erode: true, preset: 'mesa' });
  const rocks = (m) => m.matFrac.slice(1).filter((f) => f > 0.005).length;
  ok(alp.matFrac && Math.abs(alp.matFrac.reduce((a, b) => a + b, 0) - 1) < 1e-3, 'materials: cache covers every texel', JSON.stringify(alp.matFrac.map((f) => +f.toFixed(3))));
  ok(rocks(alp) >= 2 && rocks(mes) >= 2, 'materials: several rock types exposed', `alpine ${rocks(alp)}, mesa ${rocks(mes)}`);
  ok(alp.matFrac[4] > 0.01 && mes.matFrac[4] === 0, 'presets: granite in alpine only', `alpine ${alp.matFrac[4].toFixed(3)}, mesa ${mes.matFrac[4]}`);
  ok(alp.hash !== mes.hash, 'presets: produce different terrain');
  const mes2 = await bake({ size: 512, seed: 1337, erode: true, preset: 'mesa' });
  ok(mes2.stateHash === mes.stateHash && mes2.matHash === mes.matHash, 'wind + materials: deterministic', `${mes.stateHash}/${mes.matHash}`);
  const calm = await bake({ size: 512, seed: 1337, erode: true, preset: 'mesa', windMul: 0 });
  ok(calm.stateHash !== mes.stateHash, 'wind: changes the result');

  // ---- biome grid: hash-picked biome per cell, per-biome rocks; deterministic
  const bio = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', biomeGrid: 12, biomeEdge: 0.3 });
  const bioInfo = await page.evaluate(() => {
    const m = window.__tf.lastMat, seen = new Set(); let granite = 0, graniteOutside = 0;
    for (let i = 0; i < m.length; i += 4) { seen.add(m[i + 3]); if (m[i] === 4) { granite++; if (m[i + 3] !== 0) graniteOutside++; } }
    return { biomes: [...seen].sort(), granite, graniteOutside };
  });
  ok(!bio.error && bio.bad === 0, 'biomes: bake is finite', bio.error || '');
  ok(bioInfo.biomes.length === 5, 'biomes: all five biomes placed (incl. the outer lowlands)', JSON.stringify(bioInfo.biomes));
  const ring = await page.evaluate(() => {
    // Outer lowlands (id 4) own the corners and never the centre; the interior stands higher.
    const m = window.__tf.lastMat, st = window.__tf.lastState, N = window.__tf.stats.size; let cornerLow = 0, corner = 0, centreLow = 0, hIn = 0, nIn = 0, hOut = 0, nOut = 0;
    for (let y = 0; y < N; y += 2) for (let x = 0; x < N; x += 2) {
      const i = (y * N + x) * 4, r = Math.hypot((x + 0.5) / N - 0.5, (y + 0.5) / N - 0.5), low = m[i + 3] === 4;
      if (r > 0.66) { corner++; if (low) cornerLow++; }
      if (r < 0.3 && low) centreLow++;
      if (low) { hOut += st[i]; nOut++; } else { hIn += st[i]; nIn++; }
    }
    return { cornerShare: cornerLow / corner, centreLow, hIn: hIn / nIn, hOut: hOut / nOut };
  });
  ok(ring.cornerShare > 0.9 && ring.centreLow === 0 && ring.hIn > ring.hOut + 100, 'biomes: lowlands ring outside the circle, plateau inside', JSON.stringify(ring, (k, v) => typeof v === 'number' ? +v.toFixed(2) : v));
  await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', keepWind: true });
  const wind = await page.evaluate(() => {
    // Wind field: flows inward, wet at the map edge, drier toward the centre.
    const { R, data } = window.__tf.windField; let inward = 0, nEdge = 0, qEdge = 0, qMid = 0, nMid = 0, bad = 0;
    for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) {
      const j = (y * R + x) * 4, rx = (x + 0.5) / R - 0.5, ry = (y + 0.5) / R - 0.5, r = Math.hypot(rx, ry);
      if (!data.slice(j, j + 4).every(Number.isFinite)) bad++;
      if (r > 0.42 && r < 0.5) { inward += -(data[j] * rx + data[j + 1] * ry) / r / (Math.hypot(data[j], data[j + 1]) || 1); qEdge += data[j + 2]; nEdge++; }
      if (r < 0.1) { qMid += data[j + 2]; nMid++; }
    }
    return { bad, inward: inward / nEdge, qEdge: qEdge / nEdge, qMid: qMid / nMid };
  });
  ok(wind.bad === 0 && wind.inward > 0.5 && wind.qEdge > wind.qMid + 0.1, 'wind field: finite, blows inward from the edge, dries toward the centre', JSON.stringify(wind, (k, v) => typeof v === 'number' ? +v.toFixed(2) : v));
  const colShare = await page.evaluate(() => {
    // Voronoi, not a square grid: share of x-direction biome changes in the 12 busiest columns
    // (a 12x12 grid puts ~all of them on 11 column lines).
    const m = window.__tf.lastMat, N = window.__tf.stats.size, col = new Array(N - 1).fill(0); let tot = 0;
    for (let y = 0; y < N; y++) for (let x = 0; x < N - 1; x++) if (m[(y * N + x) * 4 + 3] !== m[(y * N + x + 1) * 4 + 3]) { col[x]++; tot++; }
    return col.sort((a, b) => b - a).slice(0, 12).reduce((a, b) => a + b, 0) / tot;
  });
  ok(colShare < 0.3, 'biomes: Voronoi cells, not grid squares', colShare.toFixed(3));
  ok(bioInfo.granite > 0 && bioInfo.graniteOutside === 0, 'biomes: granite only in mountain cells', JSON.stringify(bioInfo));
  const bio2 = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', biomeGrid: 12, biomeEdge: 0.3 });
  ok(bio2.stateHash === bio.stateHash && bio2.matHash === bio.matHash, 'biomes: deterministic', `${bio.stateHash}/${bio.matHash}`);
  const bioHard = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', biomeGrid: 12, biomeEdge: 0 });
  ok(bioHard.stateHash !== bio.stateHash && bioHard.bad === 0, 'biomes: seam 0 (hard steps) bakes and differs');
  // ---- vegetation (post-sim): grass/forest floor only where the biome allows it, toggle removes it
  await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', biomeGrid: 12, biomeEdge: 0.3 });
  const vegInfo = await page.evaluate(() => {
    // Project materials: ground cover types are named per biome, trees are 'broadleaf forest'.
    const names = window.__tf.materials, M = (n) => names.indexOf(n);
    const ground = new Set(['alpine meadow', 'desert grass', 'woodland grass', 'prairie', 'lowland grass'].map(M)), tree = M('broadleaf forest');
    const m = window.__tf.lastMat; const c = { grass: 0, forest: 0, forestOutside: 0, mesaGrass: 0, mesaTexels: 0 };
    for (let i = 0; i < m.length; i += 4) {
      if (ground.has(m[i])) c.grass++;
      if (m[i] === tree) { c.forest++;
      if (m[i + 3] !== 2) c.forestOutside++; }
      if (m[i + 3] === 1) { c.mesaTexels++; if (ground.has(m[i])) c.mesaGrass++; }
    }
    return c;
  });
  ok(vegInfo.grass > 0 && vegInfo.forest > 0, 'vegetation: grass and forest floor grow', JSON.stringify(vegInfo));
  // Vegetation rules blend across cell borders, so woodland may spill a little past the forest cells.
  ok(vegInfo.forestOutside < 0.1 * vegInfo.forest, 'vegetation: forest floor (almost) only in forest cells, spilling over borders', (vegInfo.forestOutside / vegInfo.forest).toFixed(3));
  ok(vegInfo.mesaGrass / vegInfo.mesaTexels < 0.3, 'vegetation: mesa stays mostly bare (riparian only)', (vegInfo.mesaGrass / vegInfo.mesaTexels).toFixed(3));
  // Continuous cover (veg texture: cover, trees, soil moisture, bare id): edges are ramps, not steps.
  const coverStats = () => page.evaluate(() => {
    const v = window.__tf.lastMat.veg; let any = 0, mid = 0, sum = 0, max = 0;
    for (let i = 0; i < v.length; i += 4) { const c = v[i] / 255; sum += c; max = Math.max(max, c); if (c > 0.1) { any++; if (c < 0.9) mid++; } }
    return { mean: +(sum / (v.length / 4)).toFixed(3), max, partial: +(mid / any).toFixed(3) };
  });
  const cov = await coverStats();
  ok(cov.mean > 0.2 && cov.partial > 0.3, 'vegetation: continuous cover with soft transitions', JSON.stringify(cov));
  const shaky = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', biomeGrid: 12, biomeEdge: 0.3, erosionX: { veg_disturb: 0.002 } });
  const covShaky = await coverStats();
  ok(shaky.stateHash === bio.stateHash && covShaky.mean < cov.mean - 0.02, 'vegetation: unstable (disturbed) ground holds less cover, sim untouched', `${covShaky.mean} < ${cov.mean}`);
  const noVeg = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', biomeGrid: 12, biomeEdge: 0.3, vegetation: false });
  ok(noVeg.stateHash === bio.stateHash && noVeg.matFrac.slice(7, 13).every((f) => f === 0), 'vegetation: toggle off removes it and does not touch the sim');
  const covOff = await coverStats();
  ok(covOff.max === 0, 'vegetation: toggle off clears the cover too', JSON.stringify(covOff));
  await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', vegetation: true });
  // ---- project authoring: folder round-trip, edits drive the bake, one-biome preview, custom rocks
  const proj = await page.evaluate(async () => {
    const P = window.__tf.project();
    const root = await navigator.storage.getDirectory();
    try { await root.removeEntry('tf-test-project', { recursive: true }); } catch { /* first run */ }
    const dir = await root.getDirectoryHandle('tf-test-project', { create: true });
    await P.folder.attach(dir);
    await P.adoptFolder(true); // empty folder -> the presets
    const files = {};
    for (const k of ['biomes', 'rocks', 'vegetation']) { files[k] = []; for await (const [n] of (await dir.getDirectoryHandle(k)).entries()) files[k].push(n); }
    const before = JSON.stringify(P.project);
    await P.loadFolder();
    const roundTrip = JSON.stringify(P.project) === before;
    let layoutFile = null;
    try { layoutFile = JSON.parse(await (await (await dir.getFileHandle('project.json')).getFile()).text()); } catch { /* missing */ }
    return { files, roundTrip, layoutBiomes: layoutFile?.biomes };
  });
  ok(proj.files.biomes.length === 5 && proj.files.rocks.length === 6 && proj.files.vegetation.length === 6 && proj.roundTrip && proj.layoutBiomes?.length === 5,
    'project: an empty folder starts from the presets, one file per definition, reloads identically', JSON.stringify({ ...proj.files, roundTrip: proj.roundTrip }));
  const projBio = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes' });
  ok(projBio.stateHash === bio.stateHash, 'project: the preset project bakes exactly like the built-in biome cells', projBio.stateHash);
  // Edit a biome through the panel: saved to its file, changes the bake.
  const edited = await page.evaluate(async () => {
    const P = window.__tf.project();
    P.set('biome', 'mountains', 'rain', 0.4);
    await P.flush();
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle('tf-test-project');
    const f = JSON.parse(await (await (await (await dir.getDirectoryHandle('biomes')).getFileHandle('mountains.biome.json')).getFile()).text());
    return f.rain;
  });
  const projDry = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes' });
  ok(edited === 0.4 && projDry.stateHash !== bio.stateHash, 'project: an edit is saved to its file and changes the bake', String(edited));
  // One biome over the whole map.
  await bake({ size: 512, seed: 1337, erode: true, preset: 'biome', previewBiome: 'mesa' });
  const solo = await page.evaluate(() => {
    const m = window.__tf.lastMat, names = window.__tf.biomeNames; let other = 0;
    for (let i = 3; i < m.length; i += 4) if (names[m[i]] !== 'mesa') other++;
    return { other, names, bad: window.__tf.stats.bad };
  });
  ok(solo.other === 0 && solo.bad === 0, 'project: one-biome preview covers the map with that biome', JSON.stringify(solo));
  // A new rock type, used by a new biome made from a preset; rename and delete keep references straight.
  const custom = await page.evaluate(async () => {
    const P = window.__tf.project();
    P.add('rock', 'granite', 'basalt');
    P.set('rock', 'basalt', 'color', [0.1, 0.1, 0.12]);
    P.add('biome', 'plains', 'volcanic');
    P.set('biome', 'volcanic', 'rocks', { basalt: 1 });
    await P.rename('rock', 'black basalt');
    const refOk = P.project.biome.volcanic.rocks['black basalt'] === 1 && !('basalt' in P.project.biome.volcanic.rocks);
    P.sel.biome = 'volcanic';
    await P.rename('biome', 'lava fields');
    const layoutOk = P.project.layout.biomes.includes('lava fields') && !P.project.layout.biomes.includes('volcanic');
    await P.flush();
    return { refOk, layoutOk };
  });
  await bake({ size: 512, seed: 1337, erode: true, preset: 'biome', previewBiome: 'lava fields' });
  const lava = await page.evaluate(async () => {
    const id = window.__tf.materials.indexOf('black basalt'), m = window.__tf.lastMat; let n = 0, rock = 0;
    for (let i = 0; i < m.length; i += 4) { const v = m.veg[i + 3]; if (v === id) n++; if (v > 0) rock++; }
    const P = window.__tf.project();
    P.sel.biome = 'lava fields';
    await P.remove('biome', false);
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle('tf-test-project');
    let trashed = 0; for await (const [nm] of (await (await dir.getDirectoryHandle('.trash')).getDirectoryHandle('biomes')).entries()) if (nm.startsWith('lava fields')) trashed++;
    let stillThere = true; try { await (await dir.getDirectoryHandle('biomes')).getFileHandle('lava fields.biome.json'); } catch { stillThere = false; }
    return { id, n, rock, trashed, stillThere, inLayout: P.project.layout.biomes.includes('lava fields') };
  });
  ok(custom.refOk && custom.layoutOk, 'project: renames update the biomes and the layout that refer to them', JSON.stringify(custom));
  ok(lava.id > 0 && lava.n > 0.9 * lava.rock, 'project: a custom rock type shows up where its biome uses it', JSON.stringify(lava));
  ok(lava.trashed === 1 && !lava.stillThere && !lava.inLayout, 'project: delete moves the file to .trash and drops it from the layout', JSON.stringify(lava));
  await page.evaluate(async () => { const P = window.__tf.project(); await P.closeFolder(); P.project = (await import('./project.js')).defaultProject(); P.render(); });

  // ---- momentum + 8-direction pipes: finite, deterministic, isotropic; classic path untouched
  const classic = { size: 512, seed: 1337, erode: true, preset: 'biomes', momentum: 0, micro: 0, hetero: 0 };
  const clA = await bake(classic);
  const iso = () => page.evaluate(() => {
    // Mean |sin 2θ| of the water-surface flow direction on channels: isotropic 2/π ≈ 0.637, axis-locked 0.
    const st = window.__tf.lastState, N = window.__tf.stats.size; let num = 0, den = 0;
    const H = (x, y) => { const j = (y * N + x) * 4; return st[j] + st[j + 1]; };
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      if (st[(y * N + x) * 4 + 1] < 0.3) continue;
      const gx = H(x + 1, y - 1) + 2 * H(x + 1, y) + H(x + 1, y + 1) - H(x - 1, y - 1) - 2 * H(x - 1, y) - H(x - 1, y + 1);
      const gy = H(x - 1, y + 1) + 2 * H(x, y + 1) + H(x + 1, y + 1) - H(x - 1, y - 1) - 2 * H(x, y - 1) - H(x + 1, y - 1);
      const g = gx * gx + gy * gy; if (g < 1e-8) continue; num += Math.abs(2 * gx * gy) / g; den++;
    }
    return num / den;
  });
  const isoClassic = await iso();
  const momA = await bake({ ...classic, momentum: 1, manning: 0.03 });
  const isoMom = await iso();
  const momB = await bake({ ...classic, momentum: 1, manning: 0.03 });
  ok(!momA.error && momA.bad === 0 && momA.wetFrac < 0.3, 'momentum: bake is finite, no flooding', `${momA.error || ''} wet ${(momA.wetFrac * 100).toFixed(1)}%`);
  ok(momA.stateHash === momB.stateHash, 'momentum: deterministic', momA.stateHash);
  ok(momA.stateHash !== clA.stateHash, 'momentum: changes the result');
  ok(isoMom > 0.6, 'momentum: flow directions isotropic (no x/y lock)', `${isoMom.toFixed(3)} vs classic ${isoClassic.toFixed(3)}, ideal 0.637`);
  const wig = { ...classic, momentum: 1, manning: 0.03, micro: 5, hetero: 0.5 };
  const wA = await bake(wig); const isoWig = await iso(); const wB = await bake(wig);
  ok(!wA.error && wA.bad === 0 && wA.stateHash === wB.stateHash && wA.stateHash !== momA.stateHash && isoWig > 0.6, 'micro-relief + rock heterogeneity: finite, deterministic, still isotropic', `${isoWig.toFixed(3)} ${wA.stateHash}`);
  if (BIG) {
    // Where the water actually goes (discharge vectors with q > 5 m^2/s, i.e. rivers), at 2048² where
    // there are enough rivers to measure: momentum must not lock them onto the 8 pipe directions.
    // 2-pipe momentum split: c8 0.13-0.15 over 3 seeds; gravity-pattern deposit 0.05-0.07; no momentum ~0.02-0.05.
    await bake({ ...classic, size: 2048, momentum: 1, manning: 0.03, keepFlux: true });
    const fs8 = await page.evaluate(() => window.__tf.flowStats);
    ok(fs8[5].c8 < 0.1, 'momentum (2048²): rivers not locked onto the 8 axes', JSON.stringify({ c4: fs8[5].c4, c8: fs8[5].c8 }));
  }
  const clB = await bake(classic);
  ok(clB.stateHash === clA.stateHash, 'momentum 0 bake unchanged after momentum runs', clA.stateHash);

  // ---- snow (post-sim): on high mountain ground, toggle and snowline behave, sim untouched
  const snowAt = () => page.evaluate(() => {
    const m = window.__tf.lastMat; const c = { snow: 0, mtnSnow: 0, mesaSnow: 0 };
    const snowId = window.__tf.materials.indexOf('snow');
    for (let i = 0; i < m.length; i += 4) if (m[i] === snowId) { c.snow++; if (m[i + 3] === 0) c.mtnSnow++; if (m[i + 3] === 1) c.mesaSnow++; }
    return c;
  });
  const sn = await snowAt();
  ok(sn.snow > 0 && sn.mtnSnow / sn.snow > 0.8, 'snow: falls, mostly on mountain cells (the rest on high wet forest)', JSON.stringify(sn));
  ok(sn.mesaSnow < 0.05 * sn.snow, 'snow: dry mesas stay (almost) bare — lifted tableland tops and borders with wetter cells (blended climate) catch a little', String(sn.mesaSnow));
  const snHigh = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', snowLine: 800 });
  const snHighC = await snowAt();
  ok(snHighC.snow < sn.snow, 'snow: a higher snowline means less snow', `${snHighC.snow} < ${sn.snow}`);
  const noSnow = await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', snowLine: 600, snow: false });
  ok(noSnow.matFrac[13] === 0 && noSnow.stateHash === snHigh.stateHash, 'snow: toggle off removes it and does not touch the sim');
  await bake({ size: 512, seed: 1337, erode: true, preset: 'biomes', snow: true });
  await bake({ size: 256, seed: 1337, erode: false, preset: 'alpine' }); // later checks use the classic preset path

  // ---- base shape (CP5.5): tilt/continent/plateau must change the terrain, and stay deterministic
  const flat = await bake({ size: 256, seed: 1337, erode: false, tilt: 0, continent: 0, plateau: 0 });
  const tilted = await bake({ size: 256, seed: 1337, erode: false, tilt: 0.4, continent: 0, plateau: 0 });
  const plat = await bake({ size: 256, seed: 1337, erode: false, tilt: 0, continent: 0, plateau: 0.8 });
  const plat2 = await bake({ size: 256, seed: 1337, erode: false, tilt: 0, continent: 0, plateau: 0.8 });
  ok(flat.hash !== tilted.hash && flat.hash !== plat.hash, 'base: tilt and plateau change the terrain');
  ok(plat.hash === plat2.hash, 'base: deterministic with plateau');

  // ---- realtime detail layers (CP5)
  const det = await page.evaluate(async () => {
    const tf = window.__tf;
    await tf.regenerate({ size: 1024, seed: 1337, erode: true, preset: 'alpine' });
    const tile = { x: 3000, z: 3000, size: 512, res: 1024 };
    const c = [3256, 3256];
    const h0 = tf.cfg ? null : null;
    const base = await tf.tileData([], tile);
    const far = await tf.tileData([{ shape: 'sphere', at: [500, 0, 500], radius: 100, falloff: 20, layer: 'cliff' }], tile);
    const vol = { shape: 'sphere', at: [c[0], 0, c[1]], radius: 100, falloff: 20, layer: 'cliff' };
    // y of the sphere centre = surface height there, so the sphere actually touches the ground
    const mid = (512 * 1024 + 512) * 4;
    vol.at[1] = base[mid];
    const one = await tf.tileData([vol], tile);
    const one2 = await tf.tileData([vol], tile);
    let outsideDiff = 0, insideChanged = 0, bad = 0;
    for (let y = 0; y < 1024; y++) for (let x = 0; x < 1024; x++) {
      const i = (y * 1024 + x) * 4;
      const mx = tile.x + (x + 0.5) * 0.5, mz = tile.z + (y + 0.5) * 0.5;
      const dx = mx - c[0], dz = mz - c[1], dy = base[i] - vol.at[1];
      const d = Math.hypot(dx, dy, dz);
      if (!Number.isFinite(one[i])) bad++;
      if (d > vol.radius + 4) outsideDiff = Math.max(outsideDiff, Math.abs(one[i] - base[i]));
      else if (d < vol.radius - vol.falloff && Math.abs(one[i] - base[i]) > 0.01) insideChanged++;
    }
    let farDiff = 0;
    for (let i = 0; i < base.length; i += 4) farDiff = Math.max(farDiff, Math.abs(far[i] - base[i]));
    let same = true;
    for (let i = 0; i < one.length; i++) if (one[i] !== one2[i]) { same = false; break; }
    // Order independence: same volumes painted in a different order give the same tile.
    const v2 = { shape: 'sphere', at: [c[0] + 60, vol.at[1], c[1]], radius: 80, falloff: 20, layer: 'rock', weight: 0.7 };
    const v3 = { shape: 'capsule', at: [c[0] - 200, 0, c[1] - 40], b: [c[0] + 200, 0, c[1] + 40], layer: 'path', halfWidth: 3 };
    const ab = await tf.tileData([vol, v2, v3], tile), ba = await tf.tileData([v3, v2, vol], tile);
    let orderSame = true;
    for (let i = 0; i < ab.length; i++) if (ab[i] !== ba[i]) { orderSame = false; break; }
    // O(1): tile cost with 1 vs 300 painted volumes.
    const many = [];
    for (let k = 0; k < 300; k++) many.push({ shape: 'sphere', at: [tile.x + (k % 20) * 25, vol.at[1], tile.z + Math.floor(k / 20) * 30], radius: 40, falloff: 10, layer: k % 2 ? 'rock' : 'cliff' });
    const time = async (vs) => { const t0 = performance.now(); for (let k = 0; k < 5; k++) await tf.tileData(vs, tile); return (performance.now() - t0) / 5; };
    await time([vol]);
    const one1 = await time([vol]), many1 = await time(many);
    return { outsideDiff, insideChanged, farDiff, same, bad, orderSame, one1, many1 };
  });
  ok(det.bad === 0, 'detail: finite');
  ok(det.farDiff === 0, 'detail: a volume outside the tile changes nothing', String(det.farDiff));
  ok(det.outsideDiff === 0, 'detail: no change outside the volume', String(det.outsideDiff));
  ok(det.insideChanged > 1000, 'detail: layer applies inside the volume', `${det.insideChanged} texels changed`);
  ok(det.same, 'detail: deterministic');
  ok(det.orderSame, 'detail: volume paint order does not matter');
  console.log(`  detail tile 1024² incl. paint + readback: 1 volume ${det.one1.toFixed(1)} ms, 300 volumes ${det.many1.toFixed(1)} ms`);

  if (BIG) {
    const b = await bake({ size: 4000, seed: 1337, erode: true, preset: 'alpine' });
    console.log('  4000² levels', b.timings.map((t) => `${t.size}²×${t.steps}=${t.ms.toFixed(0)}ms`).join('  '));
    ok(b.bad === 0, '4000²: no NaN/Inf');
    ok(b.gpuMs < 15000, '4000²: sim under 15 s (8-dir pipes + momentum; jwap OK\'d > 10 s)', `${(b.gpuMs / 1000).toFixed(2)} s sim, ${(b.ms / 1000).toFixed(2)} s incl. readback`);
  }

  await page.waitForTimeout(1200);
  const shot = path.join(__dirname, 'preview.png');
  await page.screenshot({ path: shot });
  const url = await page.evaluate(topdown);
  fs.writeFileSync(path.join(__dirname, 'preview_top.png'), Buffer.from(url.split(',')[1], 'base64'));
  ok(fs.statSync(shot).size > 20000, 'screenshot written', `${(fs.statSync(shot).size / 1024).toFixed(0)} KB`);

  ok(errs.length === 0, 'no console errors', errs.slice(0, 4).join(' | '));
  await browser.close();
  server.close();
  console.log(fails ? `\n${fails} FAILED` : '\nall good');
  process.exit(fails ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });
