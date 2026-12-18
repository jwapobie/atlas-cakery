// ATLAS Cakery bake host for WebGPU. Mirrors what the Godot host will do with RenderingDevice:
// explicit bind group layouts built from the manifest (no 'auto' layouts), params written at
// manifest offsets, same dispatch order. Keep this file boring and mechanical so the C# port is
// a transliteration.

import { kernelSource, manifest } from '../dist/kernels.js';

export const DEFAULT_EROSION = {
	gravity: 9.81,
	pipe_area: 1.0,
	flux_damping: 0.002,
	rain_rate: 0.002, // m/s at rain multiplier 1
	evaporation: 0.02, // 1/s. rain/evap = equilibrium sheet depth on slow ground; keep it small or plains flood
	capacity: 1.0,
	erosion: 0.3,
	deposition: 0.3,
	min_slope: 0.01,
	flow_exp: 0.5, // capacity ∝ slope * q^flow_exp, q = unit discharge (m²/s)
	max_erode: 0.05, // m per step
	max_speed: 10, // m/s
	talus: 1.0, // global multiplier on each material's talus
	thermal_rate: 0.5,
	strata_thickness: 40, // m per rock layer
	loose_min: 0.3, // m of loose material before the surface counts as sediment
	// Wind field (wind_field.wgsl): air flows in from the map edge toward the centre.
	wind_turb: 0.35, // turbulence: max rotation of the inward direction, x pi
	wind_inertia: 0.8, // share of the wind carried from upwind per iteration: deflections persist downwind
	wind_moist: 1.0, // 0 = rain ignores the wind's moisture; 1 = rain x the wind's rain factor
	wind_oro: 4.0, // orographic rain: x(1 + this x climb tan) on windward slopes, lee dries by half that
	wind_rain_base: 0.002, // moisture lost per coarse wind texel on flat ground (256 texels across)
	wind_lift: 0.01, // m lifted per wind step at full exposure
	wind_hop: 1.5, // texels per wind step
	wind_shelter: 1.0, // lee shelter: rise of hop*cell*this fully shelters
	wind_abrasion: 0.004, // m of rock per wind step at full windward exposure, x material abrasion
	wet_limit: 0.05, // m of water above which ground does not blow
	creep_kappa: 0.3, // hillslope diffusivity, m²/s; host converts to the per-step 'creep' = kappa*dt/cell²
	riparian: 30, // m: how far river moisture reaches sideways for vegetation
	snow_line: 800, // m at rain multiplier 1; drops snow_moist m per +1 rain mult, snow_aspect m on north faces
	snow_moist: 250,
	snow_slope: 1.2, // tan (~50°): steeper faces shed snow
	snow_aspect: 80,
	momentum: 0, // 0 = classic pipes; 1 = flux carried along the flow (semi-Lagrangian momentum)
	manning: 0,
	hetero: 0, // ± erodibility variation from 20-200 m noise; breaks dead-straight channels // Manning n bed friction (s/m^(1/3)); also turns on friction-slope erosion with momentum
	veg_disturb: 0.3, // m of mean height change per moisture sample (8 steps) at which loose ground is too unstable for vegetation
	q_ref: 4, // m²/s: mean discharge that counts as fully wet (river); wetness ramps from q_ref/4. Sheet flow is ~0.2
};

// Material table. Id 0 is loose sediment; the rest are rock picked per strata layer by weight.
// Id 0 must have the lowest talus: the hillslope kernel uses it as a cheap lower bound.
// Fields map to the shader record (erodibility, talus tan, wind abrasion, cumulative weight).
export const MATERIALS = [
	{ name: 'sediment', color: [0.70, 0.62, 0.45], erodibility: 1.0, talus: 0.6, abrasion: 0.0 },
	{ name: 'shale', color: [0.42, 0.44, 0.47], erodibility: 0.9, talus: 0.8, abrasion: 1.0 },
	{ name: 'sandstone', color: [0.72, 0.42, 0.26], erodibility: 0.5, talus: 1.2, abrasion: 0.8 },
	{ name: 'limestone', color: [0.80, 0.78, 0.70], erodibility: 0.3, talus: 1.6, abrasion: 0.4 },
	{ name: 'granite', color: [0.55, 0.50, 0.52], erodibility: 0.15, talus: 2.2, abrasion: 0.15 },
	// Caprock: must stay the LAST rock (material.wgsl puts it at the top of each stratum in biomes
	// with cap > 0; never picked by rock weights). Hard, near-vertical talus, and bare caprock does
	// not creep (creep = bedrock creep factor, 1 for every other rock), so rims stay sharp.
	{ name: 'caprock', color: [0.86, 0.73, 0.52], erodibility: 0.12, talus: 5.0, abrasion: 0.2, creep: 0 },
	// Special materials come after the rocks: never picked by strata, only set by detail layers.
	{ name: 'gravel path', color: [0.60, 0.57, 0.50], erodibility: 1.0, talus: 0.8, abrasion: 0.0, special: true },
	// Vegetation: never in the sim, only set by derive_material's post-sim vegetation rules.
	{ name: 'grass', color: [0.45, 0.60, 0.28], erodibility: 1.0, talus: 0.6, abrasion: 0.0, special: true },
	{ name: 'forest floor', color: [0.20, 0.36, 0.17], erodibility: 1.0, talus: 0.6, abrasion: 0.0, special: true },
	{ name: 'snow', color: [0.93, 0.95, 1.0], erodibility: 1.0, talus: 0.6, abrasion: 0.0, special: true },
];
export const PATH_MATERIAL = MATERIALS.findIndex((m) => m.name === 'gravel path');
export const SNOW_MATERIAL = MATERIALS.findIndex((m) => m.name === 'snow');

// Presets bundle rock weights (index-aligned with MATERIALS, sediment = 0) with erosion/bake knobs.
export const PRESETS = {
	alpine: {
		rockWeights: [0, 0.2, 0.1, 0.3, 0.4],
		noise: { plateau: 0 },
		erosion: { rain_rate: 0.002, wind_lift: 0.002, wind_abrasion: 0.001, strata_thickness: 60 },
		veg: { veg: 'grass', vegSoil: 0.15, vegSlope: 0.7, treeline: 650, vegMoist: 0.9, vegWet: 0.25 },
		bake: { warpAmp: 40, initialSoil: 0.4 },
	},
	mesa: {
		rockWeights: [0, 0.35, 0.5, 0.15, 0],
		noise: { plateau: 0.75, plateauStep: 44, plateauSharp: 0.8 },
		erosion: { rain_rate: 0.0008, wind_lift: 0.02, wind_abrasion: 0.006, strata_thickness: 22, capacity: 1.4 },
		veg: { veg: 'grass', vegSoil: 0.3, vegSlope: 0.4, treeline: 1e4, vegMoist: 1.4, vegWet: 0.25 },
		bake: { warpAmp: 6, initialSoil: 0.3 },
	},
};

// Biomes for the multi-biome base. Each one reshapes the shared base noise and sets its own
// climate and rocks. Fields (see shaders/common/biome.wgsl for the row layout):
//   relief  x amplitude on the noise relief    ridge   fBm (0) .. ridged (1) mix
//   plateau terrace strength, plateauStep m     base    height offset, fraction of amplitude
//   hills   rolling-hill amount                 rain    x rain multiplier
//   soil    x initial loose soil                warp    x strata warp amplitude
//   strata  m per rock layer                    cover   x erodibility (vegetation holds soil)
//   wind    x wind lift and abrasion            rockWeights  index-aligned with MATERIALS
//   massif  dome per cell, fraction of amplitude, so every mountain cell has a peak
// Vegetation (post-sim, derive_material; continuous cover 0..1, see the shader header):
//   veg       ground cover material name or null       trees     tree material name (or none)
//   vegSoil   m of loose soil for full cover            treeCover cover above which trees take over
//   vegSlope  tan where cover starts fading             treeline  m; cover fades over ~150 m below
//   vegMoist  moisture index for full-ish cover (ramp 0.5x..1.4x)
//   vegWet    m of mean standing water that drowns cover
// Moisture = rain mult (incl. wind) x soil holding + 2 x river wetness + 0.8 x sheet flow - drainage.
export const BIOMES = {
	mountains: {
		color: [0.86, 0.88, 0.95], relief: 1.6, ridge: 0.9, plateau: 0, plateauStep: 44, base: 0.08, hills: 0.05,
		rain: 1.3, soil: 0.4, warp: 1.6, strata: 60, cover: 1.0, wind: 0.2, rockWeights: [0, 0.2, 0.1, 0.3, 0.4],
		veg: 'grass', vegSoil: 0.15, vegSlope: 0.7, treeline: 780, vegMoist: 0.9, vegWet: 0.25, massif: 0.8,
	},
	mesa: {
		color: [0.85, 0.45, 0.25], relief: 0.35, ridge: 0.15, plateau: 0.9, plateauStep: 48, plateauSharp: 0.96, base: 0.05, table: 0.3, hills: 0.05,
		cap: 0.25, // top quarter of each 48 m stratum is caprock: terrace tops are capped, soft rock below
		rain: 0.6, soil: 0.3, warp: 0.25, strata: 48, cover: 1.0, wind: 2.0, rockWeights: [0, 0.35, 0.5, 0.15, 0],
		veg: 'grass', vegSoil: 0.3, vegSlope: 0.4, treeline: 1e4, vegMoist: 1.4, vegWet: 0.25,
	},
	forest: {
		color: [0.25, 0.55, 0.25], relief: 0.3, ridge: 0.3, plateau: 0, plateauStep: 44, base: 0.03, hills: 0.35,
		rain: 1.2, soil: 2.0, warp: 1.0, strata: 40, cover: 0.35, wind: 0.05, rockWeights: [0, 0.5, 0.1, 0.4, 0],
		veg: 'grass', trees: 'forest floor', treeCover: 0.45, vegSoil: 0.3, vegSlope: 0.9, treeline: 1e4, vegMoist: 0.6, vegWet: 0.25,
	},
	// Outer ring (DEFAULT_BIOMES.outer): every cell whose seed lies outside the inscribed circle.
	// Low, gently rolling grassland around the raised interior; not meant to be interesting.
	lowlands: {
		color: [0.55, 0.75, 0.45], relief: 0.04, ridge: 0.0, plateau: 0, plateauStep: 44, base: -0.02, hills: 0.08,
		rain: 0.9, soil: 1.5, warp: 1.0, strata: 40, cover: 0.5, wind: 0.6, rockWeights: [0, 0.5, 0.4, 0.1, 0],
		veg: 'grass', vegSoil: 0.1, vegSlope: 0.8, treeline: 1e4, vegMoist: 0.3, vegWet: 0.4,
	},
	plains: {
		color: [0.80, 0.80, 0.35], relief: 0.08, ridge: 0.0, plateau: 0, plateauStep: 44, base: 0.0, hills: 0.1,
		rain: 0.8, soil: 1.5, warp: 1.0, strata: 40, cover: 0.6, wind: 0.5, rockWeights: [0, 0.4, 0.5, 0.1, 0],
		veg: 'grass', vegSoil: 0.2, vegSlope: 0.5, treeline: 1e4, vegMoist: 0.55, vegWet: 0.25,
	},
};
export const BIOME_ROWS = 8;
// outer: biome for every cell whose seed is outside the circle of `radius` (uv) around the map
// centre; it must be the last in the list (the rest are picked by hash). lift: the interior
// biomes sit this much higher (fraction of amplitude), so the map is a plateau over lowlands.
export const DEFAULT_BIOMES = { grid: 12, edge: 0.3, list: ['mountains', 'mesa', 'forest', 'plains', 'lowlands'], outer: 'lowlands', radius: 0.5, lift: 0.2 };

// The single-biome table that reproduces the classic preset path: neutral multipliers, the
// noise sliders' ridge/plateau, and the preset's rocks and strata.
export function singleBiome(noise, rockWeights = PRESETS.alpine.rockWeights, strata = DEFAULT_EROSION.strata_thickness, veg = PRESETS.alpine.veg) {
	return {
		relief: 1, ridge: noise.ridge_mix, plateau: noise.plateau, plateauStep: noise.plateau_step, plateauSharp: noise.plateau_sharp ?? 0.8, base: 0, hills: 0.05,
		rain: 1, soil: 1, warp: 1, strata, cover: 1, wind: 1, rockWeights, ...veg,
	};
}

// Material + biome table, one storage buffer: material rows (erodibility, talus, abrasion, creep),
// one biome meta row (outer biome id + 1 or 0, interior lift, outer radius, 0), then BIOME_ROWS
// rows per biome. meta = { outer (index, last), lift, radius } or null.
export function materialTable(materials, biomes, vegetation = true, meta = null) {
	const rockCount = materials.filter((m, i) => i > 0 && !m.special).length;
	if (rockCount > 8) throw new Error('at most 8 rock types');
	const biomeBase = materials.length + 1;
	const data = new Float32Array((biomeBase + biomes.length * BIOME_ROWS) * 4);
	if (meta && meta.outer >= 0) {
		if (meta.outer !== biomes.length - 1) throw new Error('the outer biome must be last in the list');
		data.set([meta.outer + 1, meta.lift ?? 0, meta.radius ?? 0.5, 0], (biomeBase - 1) * 4);
	}
	materials.forEach((m, i) => data.set([m.erodibility, m.talus, m.abrasion, m.creep ?? 1], i * 4));
	biomes.forEach((b, bi) => {
		const o = (biomeBase + bi * BIOME_ROWS) * 4;
		data.set([b.relief, b.ridge, b.plateau, b.base], o);
		data.set([b.plateauStep, b.rain, b.soil, b.warp], o + 4);
		data.set([b.strata, b.cover, b.wind, b.hills], o + 8);
		const vegId = vegetation && b.veg ? materials.findIndex((m) => m.name === b.veg) : 0;
		if (vegId < 0) throw new Error(`no vegetation material ${b.veg}`);
		data.set([vegId, b.vegSoil ?? 0, b.vegSlope ?? 0, b.treeline ?? 0], o + 20);
		const treeId = vegetation && b.trees ? materials.findIndex((m) => m.name === b.trees) : 0;
		if (treeId < 0) throw new Error(`no tree material ${b.trees}`);
		data.set([b.vegMoist ?? 0, b.vegWet ?? 0, b.massif ?? 0, treeId], o + 24);
		data.set([b.plateauSharp ?? 0.8, b.cap ?? 0, b.table ?? 0, b.treeCover ?? 0], o + 28);
		// Cumulative rock pick weights; pinned to 1 from the last weighted rock on, so round-off
		// never falls through to a zero-weight rock (e.g. caprock, the last one).
		let total = 0, last = 1;
		for (let i = 1; i <= rockCount; i++) { total += b.rockWeights[i] ?? 0; if ((b.rockWeights[i] ?? 0) > 0) last = i; }
		let cum = 0;
		for (let i = 1; i <= rockCount; i++) {
			cum += (b.rockWeights[i] ?? 0) / (total || 1);
			data[o + 12 + (i - 1)] = i >= last ? 1 : cum;
		}
	});
	return { data, rockCount, biomeBase, biomeCount: biomes.length, anyCap: biomes.some((b) => (b.cap ?? 0) > 0) };
}

// Per-layer settings for detail_tile (the mask only carries weights).
export const DEFAULT_LAYERS = { rockAmp: 6, rockFreq: 0.06, cliffStep: 14, cliffSharp: 0.82 };

// Influence volume -> paint_volume record + xz AABB in metres. Shapes: sphere {at, radius},
// box {at, ext:[x,y,z]}, capsule {at (end A), b (end B)}. Layers: rock, cliff, path
// {halfWidth, depth, shoulder}. falloff in metres, weight 0..1.
export const LAYERS = { rock: 1, cliff: 2, path: 3 };
const SHAPES = { sphere: 0, box: 1, capsule: 2 };
export function volumeRecord(v) {
	const shape = SHAPES[v.shape], layer = LAYERS[v.layer];
	if (shape === undefined || layer === undefined) throw new Error(`bad volume ${JSON.stringify(v)}`);
	const fo = v.falloff ?? 10;
	const hw = v.halfWidth ?? 3, sh = v.shoulder ?? 4;
	let e, aabb;
	if (v.shape === 'capsule') {
		e = v.b;
		const pad = hw + sh;
		aabb = [Math.min(v.at[0], v.b[0]) - pad, Math.min(v.at[2], v.b[2]) - pad, Math.max(v.at[0], v.b[0]) + pad, Math.max(v.at[2], v.b[2]) + pad];
	} else {
		e = v.shape === 'box' ? v.ext : [v.radius, 0, 0];
		const rx = v.shape === 'box' ? v.ext[0] : v.radius, rz = v.shape === 'box' ? v.ext[2] : v.radius;
		aabb = [v.at[0] - rx, v.at[2] - rz, v.at[0] + rx, v.at[2] + rz];
	}
	return {
		v0: [v.at[0], v.at[1], v.at[2], shape], v1: [e[0], e[1], e[2], fo],
		v2: [layer, v.weight ?? 1, hw, v.depth ?? 0.4], v3: [sh, 0, 0, 0], aabb,
	};
}

export const DEFAULT_BAKE = {
	cfl: 0.7, // dt = cfl * sqrt(cell / (4 g pipe_area)); the pipe model's stability bound scales with sqrt(cell)
	levels: 3, // coarse-to-fine: N/4, N/2, N
	steps: [2000, 300, 100], // per level, coarse first. 4000²: ~9.3 s on an M4 with materials + wind
	rainBase: 1.0,
	rainVar: 0.6,
	rainFreq: 1.5,
	initialWater: 0.0,
	fillDepth: 15, // m. Pits shallower than this are filled; deeper ones start as lakes at spill level
	fillEps: 0.002, // m/m. Minimum gradient on filled flats so they drain toward the outlet
	fillCheck: 64, // iterations between convergence checks
	chunkSteps: 50, // steps per submit
	windEvery: 8, // hydraulic steps per wind step (and per wind field update)
	windRes: 256, // wind field grid, fixed for every level (31 m texels on the 8 km map)
	windInit: 512, // wind field iterations before the first level (moisture crosses the map in ~200)
	windLevelInit: 32, // ... before each later level (terrain detail changed)
	windIters: 2, // ... per wind step during the sim (even: the result always ends in W[0])
	momentumLevels: 3, // momentum only on the finest N levels (coarse levels cannot resolve channels anyway)
	moistEvery: 8, // finest-level steps per moisture sample (vegetation); 12 samples over the last level
	initialSoil: 1.0, // m of loose material everywhere at the start
	warpAmp: 25, // m of strata bending
	warpFreq: 3.0,
};

const usageTex = () =>
	GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;

export function hashFloat32(arr) {
	const u = new Uint32Array(arr.buffer, arr.byteOffset, arr.length);
	let h = 0x811c9dc5 >>> 0;
	for (let i = 0; i < u.length; i++) {
		h ^= u[i];
		h = Math.imul(h, 0x01000193) >>> 0;
	}
	return h.toString(16).padStart(8, '0');
}

export class Baker {
	constructor(device) {
		this.device = device;
		this.kernels = new Map();
	}

	kernel(name) {
		if (this.kernels.has(name)) return this.kernels.get(name);
		const k = manifest.kernels[name];
		if (!k) throw new Error(`no kernel ${name}`);
		const d = this.device;
		const entries = k.bindings.map((b) => {
			const e = { binding: b.binding, visibility: GPUShaderStage.COMPUTE };
			if (b.kind === 'uniform') e.buffer = { type: 'uniform' };
			else if (b.kind === 'texture') e.texture = { sampleType: b.sampleType, viewDimension: b.dimension };
			else if (b.kind === 'storage_buffer') e.buffer = { type: b.access === 'read' ? 'read-only-storage' : 'storage' };
			else if (b.kind === 'storage_texture')
				e.storageTexture = { access: { write: 'write-only', read: 'read-only', read_write: 'read-write' }[b.access], format: b.format, viewDimension: b.dimension };
			else throw new Error(`${name}: binding kind ${b.kind}`);
			return e;
		});
		const bgl = d.createBindGroupLayout({ label: name, entries });
		const module = d.createShaderModule({ label: name, code: kernelSource[name] });
		const pipeline = d.createComputePipeline({
			label: name,
			layout: d.createPipelineLayout({ bindGroupLayouts: [bgl] }),
			compute: { module, entryPoint: k.entry },
		});
		const out = { k, bgl, pipeline };
		this.kernels.set(name, out);
		return out;
	}

	params(name, values) {
		const k = manifest.kernels[name];
		const buf = new ArrayBuffer(k.paramsBytes);
		const dv = new DataView(buf);
		for (const p of k.params) {
			const v = values[p.name];
			if (v === undefined) throw new Error(`${name}: no value for param ${p.name}`);
			if (p.type === 'f32') dv.setFloat32(p.offset, v, true);
			else if (p.type === 'u32') dv.setUint32(p.offset, v >>> 0, true);
			else if (p.type === 'i32') dv.setInt32(p.offset, v | 0, true);
			else if (p.type === 'vec4f') for (let c = 0; c < 4; c++) dv.setFloat32(p.offset + 4 * c, v[c] ?? 0, true);
			else throw new Error(`${name}: param type ${p.type}`);
		}
		const g = this.device.createBuffer({ label: name + ' params', size: buf.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
		this.device.queue.writeBuffer(g, 0, buf);
		return g;
	}

	// resources: [paramsBuffer, tex|view, ...] in binding order.
	bind(name, resources) {
		const { k, bgl } = this.kernel(name);
		return this.device.createBindGroup({
			label: name,
			layout: bgl,
			entries: k.bindings.map((b, i) => {
				const r = resources[i];
				const isBuf = b.kind === 'uniform' || b.kind === 'storage_buffer';
				return { binding: b.binding, resource: isBuf ? { buffer: r } : r.createView() };
			}),
		});
	}

	dispatch(pass, name, bindGroup, size) {
		const { k, pipeline } = this.kernel(name);
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, bindGroup);
		pass.dispatchWorkgroups(Math.ceil(size / k.workgroup[0]), Math.ceil(size / k.workgroup[1]), 1);
	}

	tex(label, size, format) {
		return this.device.createTexture({ label, size: [size, size], format, usage: usageTex() });
	}

	// GPU material + biome table. biomes = { grid, edge, list: [biome objects] }; omitted = one
	// biome built from the noise sliders (the classic single-preset bake).
	table(noise, materials = MATERIALS, biomes = null, rockWeights, strata, veg, vegetation = true) {
		const list = biomes?.list ?? [singleBiome(noise, rockWeights, strata, veg)];
		const meta = biomes?.outer ? { outer: biomes.list.indexOf(biomes.outer), lift: biomes.lift, radius: biomes.radius } : null;
		const t = materialTable(materials, list, vegetation, meta);
		const buf = this.device.createBuffer({ label: 'materials+biomes', size: t.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		this.device.queue.writeBuffer(buf, 0, t.data);
		const bp = { biome_base: t.biomeBase, biome_grid: biomes ? biomes.grid : 1, biome_count: t.biomeCount };
		return { ...t, buf, bp, edge: biomes ? biomes.edge ?? 0 : 0 };
	}

	baseHeight(size, noise, table = null) {
		const own = !table;
		if (own) table = this.table(noise);
		const t = this.tex('base ' + size, size, 'r32float');
		const pb = this.params('base_height', { size, ...noise, ...table.bp, biome_edge: table.edge });
		const enc = this.device.createCommandEncoder();
		const pass = enc.beginComputePass();
		this.dispatch(pass, 'base_height', this.bind('base_height', [pb, t, table.buf]), size);
		pass.end();
		this.device.queue.submit([enc.finish()]);
		pb.destroy();
		if (own) table.buf.destroy();
		return t;
	}

	// Depression fill on a base height texture. Returns { tex, iterations, ms }: the spill surface.
	// Runs to convergence (unique fixpoint), checking the `changed` flag every B.fillCheck iterations.
	async fill(base, n, cell, B) {
		const d = this.device;
		const t0 = performance.now();
		const W = [this.tex('fill a', n, 'r32float'), this.tex('fill b', n, 'r32float')];
		const pb = this.params('fill_init', { size: n, reserved0: 0, reserved1: 0, reserved2: 0, cell, eps_slope: B.fillEps, big: 1e9, reserved3: 0 });
		const flag = d.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
		const read = d.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const steps = [0, 1].map((i) => this.bind('fill_step', [pb, base, W[i], W[1 - i], flag]));
		{
			const enc = d.createCommandEncoder();
			const pass = enc.beginComputePass();
			this.dispatch(pass, 'fill_init', this.bind('fill_init', [pb, base, W[0]]), n);
			pass.end();
			d.queue.submit([enc.finish()]);
		}
		let cur = 0, iterations = 0;
		const maxIter = 8 * n; // generous; a path to the edge can wind
		while (iterations < maxIter) {
			const enc = d.createCommandEncoder();
			let pass = enc.beginComputePass();
			for (let i = 0; i < B.fillCheck - 1; i++) { this.dispatch(pass, 'fill_step', steps[cur], n); cur = 1 - cur; }
			pass.end();
			enc.clearBuffer(flag);
			pass = enc.beginComputePass();
			this.dispatch(pass, 'fill_step', steps[cur], n);
			cur = 1 - cur;
			pass.end();
			enc.copyBufferToBuffer(flag, 0, read, 0, 4);
			d.queue.submit([enc.finish()]);
			iterations += B.fillCheck;
			await read.mapAsync(GPUMapMode.READ);
			const changed = new Uint32Array(read.getMappedRange())[0];
			read.unmap();
			if (!changed) break;
		}
		W[1 - cur].destroy();
		pb.destroy();
		flag.destroy();
		read.destroy();
		return { tex: W[cur], iterations, ms: performance.now() - t0 };
	}

	// Full coarse-to-fine bake. Returns { stateTex, matTex, size, timings, gpuMs }: the final
	// state (height, water, sediment, loose depth) as rgba32float and the material cache as
	// rgba8unorm, both left on the GPU for the caller to read back or keep.
	async bake(cfg, onProgress = () => {}) {
		const d = this.device;
		const N = cfg.size;
		const B = { ...DEFAULT_BAKE, ...(cfg.bake ?? {}) };
		const E = { ...DEFAULT_EROSION, ...(cfg.erosion ?? {}) };
		const noise = cfg.noise;
		const mats = this.table(noise, cfg.materials ?? MATERIALS, cfg.biomes ?? null, cfg.rockWeights ?? PRESETS.alpine.rockWeights, E.strata_thickness, cfg.veg ?? PRESETS.alpine.veg, cfg.vegetation ?? true);
		const matsBuf = mats.buf;
		// Wind field, shared by all levels: ping-pong pair, updates always end in W[0].
		const W = [this.tex('wind a', B.windRes, 'rgba32float'), this.tex('wind b', B.windRes, 'rgba32float')];

		const levels = [];
		for (let i = B.levels - 1; i >= 0; i--) levels.push(Math.max(32, Math.round(N / 2 ** i)));
		const steps = levels.map((_, i) => B.steps[i] ?? B.steps[B.steps.length - 1]);
		const totalSteps = steps.reduce((a, b) => a + b, 0);
		const dummy = this.tex('dummy', 1, 'rgba32float');
		const dummyR = this.tex('dummy r', 1, 'r32float');
		const dummyRG = this.tex('dummy rg', 1, 'rg32float');
		let fluxKeep = null;
		let windKeep = null;
		let moist = null; // finest level: [a, b] rg32float sums of (water, discharge)
		let lastH = null, dist = null; // finest level: r32float height at the last sample, summed |dh|

		const timings = [];
		let prev = null; // { base, state, size }
		let done = 0;
		let ground = null;
		let lastParams = null;
		const t0 = performance.now();

		for (let li = 0; li < levels.length; li++) {
			const n = levels[li];
			const tl = performance.now();
			const cell = cfg.worldSize / n;
			const dt = B.cfl * Math.sqrt(cell / (4 * E.gravity * E.pipe_area));
			const base = this.baseHeight(n, noise, mats);
			const S = [this.tex(`state${li}a`, n, 'rgba32float'), this.tex(`state${li}b`, n, 'rgba32float')];
			const F = [this.tex(`flux${li}a`, n, 'rgba32float'), this.tex(`flux${li}b`, n, 'rgba32float')];
			const FD = [this.tex(`fluxd${li}a`, n, 'rgba32float'), this.tex(`fluxd${li}b`, n, 'rgba32float')]; // diagonal pipes
			const lift = this.tex(`lift${li}`, n, 'rg32float');
			const vel = this.tex(`vel${li}`, n, 'rgba16float'); // cell velocity, written by advect, read by flux (momentum)
			if (ground) ground.destroy();
			ground = this.tex(`ground${li}`, n, 'rgba32float'); // (rain, warp, biome id, 0)

			// Depression fill on the coarsest level only; finer levels inherit it through the delta.
			let filled = null;
			if (!prev && B.fillDepth > 0) filled = await this.fill(base, n, cell, B);

			// init
			{
				const pb = this.params('level_init', {
					size: n,
					coarse_size: prev ? prev.size : 1,
					seed: noise.seed,
					first: prev ? 0 : 1,
					rain_base: B.rainBase,
					rain_var: B.rainVar,
					rain_freq: B.rainFreq,
					initial_water: B.initialWater,
					fill_depth: filled ? B.fillDepth : 0,
					initial_soil: B.initialSoil,
					warp_amp: B.warpAmp,
					warp_freq: B.warpFreq,
					reserved: 0,
					...mats.bp,
				});
				const enc = d.createCommandEncoder();
				const pass = enc.beginComputePass();
				this.dispatch(pass, 'level_init', this.bind('level_init', [pb, base, prev ? prev.base : dummyR, prev ? prev.state : dummy, S[0], filled ? filled.tex : dummyR, ground, matsBuf]), n);
				pass.end();
				d.queue.submit([enc.finish()]);
				pb.destroy();
			}
			if (filled) {
				await d.queue.onSubmittedWorkDone();
				filled.tex.destroy();
				timings.push({ size: n, fill: true, steps: filled.iterations, ms: filled.ms });
			}
			if (prev) {
				prev.base.destroy();
				prev.state.destroy();
			}

			const creep = Math.min(0.24, E.creep_kappa * dt / (cell * cell));
			const last = li === levels.length - 1;
			const moistSamples = last && B.moistEvery > 0 ? Math.floor(steps[li] / B.moistEvery) : 0;
			if (moistSamples) {
				moist = [this.tex('moist a', n, 'rg32float'), this.tex('moist b', n, 'rg32float')];
				lastH = this.tex('last h', n, 'r32float');
				dist = this.tex('disturbance', n, 'r32float');
			}
			let mc = 0; // current moist parity
			const ep = this.params('erode_flux', {
				size: n, seed: noise.seed, flags: mats.anyCap ? 1 : 0 /* FLAG_CAP_BIOMES */, rock_count: mats.rockCount, cell, dt, ...E, creep, ...mats.bp,
				moist_norm: moistSamples ? 1 / moistSamples : 0,
				...(li < levels.length - B.momentumLevels ? { momentum: 0, manning: 0 } : {}),
				snow_material: cfg.snow === false ? 0 : Math.max(0, (cfg.materials ?? MATERIALS).findIndex((m) => m.name === 'snow')),
				wind_res: B.windRes,
			});
			if (lastParams) lastParams.destroy();
			lastParams = ep;
			// Hydraulic step: two state writes (water, advect), so the state ends where it started.
			// Wind step: two passes, one state write, so it flips the state parity `a`.
			// Bind groups for both state parities a and both flux parities b (F[b] -> F[1-b]).
			const hyd = [0, 1].map((a) => [0, 1].map((b) => ({
				flux: this.bind('erode_flux', [ep, S[a], F[b], FD[b], vel, F[1 - b], FD[1 - b]]),
				water: this.bind('erode_water', [ep, S[a], F[1 - b], FD[1 - b], ground, matsBuf, S[1 - a], W[0]]),
				advect: this.bind('erode_advect', [ep, S[1 - a], F[1 - b], FD[1 - b], ground, matsBuf, S[a], vel]),
			})));
			const wind = [0, 1].map((a) => ({
				lift: this.bind('wind_lift', [ep, S[a], ground, matsBuf, lift, W[0]]),
				settle: this.bind('wind_settle', [ep, S[a], lift, S[1 - a], W[0]]),
				field: [this.bind('wind_field', [ep, S[a], W[0], W[1]]), this.bind('wind_field', [ep, S[a], W[1], W[0]])],
			}));
			const windOn = B.windEvery > 0 && E.wind_lift > 0;
			const windField = (pass, a, iters) => {
				for (let k = 0; k < iters; k++) this.dispatch(pass, 'wind_field', wind[a].field[k & 1], B.windRes);
			};
			{
				// Settle the wind (and its moisture) over this level's terrain before the sim starts.
				const enc = d.createCommandEncoder();
				const pass = enc.beginComputePass();
				windField(pass, 0, li === 0 ? B.windInit : B.windLevelInit);
				pass.end();
				d.queue.submit([enc.finish()]);
			}
			let a = 0, b = 0, windSteps = 0;
			for (let s = 0; s < steps[li]; ) {
				const chunk = Math.min(B.chunkSteps, steps[li] - s);
				const enc = d.createCommandEncoder();
				const pass = enc.beginComputePass();
				for (let c = 0; c < chunk; c++) {
					const g = hyd[a][b];
					this.dispatch(pass, 'erode_flux', g.flux, n);
					this.dispatch(pass, 'erode_water', g.water, n);
					this.dispatch(pass, 'erode_advect', g.advect, n);
					b = 1 - b;
					if (B.windEvery > 0 && (s + c + 1) % B.windEvery === 0) windField(pass, a, B.windIters);
					if (windOn && (s + c + 1) % B.windEvery === 0) {
						this.dispatch(pass, 'wind_lift', wind[a].lift, n);
						this.dispatch(pass, 'wind_settle', wind[a].settle, n);
						a = 1 - a;
						windSteps++;
					}
					if (moistSamples && (s + c + 1) % B.moistEvery === 0) {
						// State S[a], flux F[b] are the current ones after this step.
						this.dispatch(pass, 'moist_accum', this.bind('moist_accum', [ep, S[a], F[b], FD[b], moist[mc], moist[1 - mc], lastH, dist]), n);
						mc = 1 - mc;
					}
				}
				pass.end();
				d.queue.submit([enc.finish()]);
				await d.queue.onSubmittedWorkDone();
				s += chunk;
				done += chunk;
				onProgress({ level: li, size: n, step: s, steps: steps[li], done, totalSteps });
			}
			if (moist) { moist[1 - mc].destroy(); moist = moist[mc]; }
			// Diagnostic (keepFlux): hand the finest level's current flux pair to the caller.
			const keep = cfg.keepFlux && li === levels.length - 1;
			if (keep) fluxKeep = { F: F[b], FD: FD[b] };
			for (const t of [F[0], F[1], FD[0], FD[1]]) if (!keep || (t !== fluxKeep.F && t !== fluxKeep.FD)) t.destroy();
			S[1 - a].destroy();
			lift.destroy();
			vel.destroy();
			timings.push({ size: n, steps: steps[li], windSteps, cell, dt, creep, ms: performance.now() - tl });
			prev = { base, state: S[a], size: n };
		}

		// Material cache from the final state.
		const matTex = this.device.createTexture({ label: 'material', size: [N, N], format: 'rgba8unorm', usage: usageTex() });
		const vegTex = this.device.createTexture({ label: 'vegetation', size: [N, N], format: 'rgba8unorm', usage: usageTex() });
		{
			const enc = d.createCommandEncoder();
			const pass = enc.beginComputePass();
			this.dispatch(pass, 'derive_material', this.bind('derive_material', [lastParams, prev.state, ground, matsBuf, moist ?? dummyRG, matTex, W[0], dist ?? dummyR, vegTex]), N);
			pass.end();
			d.queue.submit([enc.finish()]);
		}

		await d.queue.onSubmittedWorkDone();
		lastParams.destroy();
		ground.destroy();
		if (cfg.keepWind) windKeep = W[0]; else W[0].destroy();
		W[1].destroy();
		matsBuf.destroy();
		dummy.destroy();
		dummyR.destroy();
		dummyRG.destroy();
		prev.base.destroy();
		if (lastH) lastH.destroy();
		if (dist) dist.destroy();
		const moistTex = moist;
		if (moistTex && !cfg.keepMoist) moistTex.destroy();
		return { stateTex: prev.state, matTex, vegTex, moistTex: cfg.keepMoist ? moistTex : null, flux: fluxKeep, wind: windKeep, size: N, timings, gpuMs: performance.now() - t0 };
	}

	// World layer mask (rgba16float): (rock w, cliff w, path w, path target delta). One per cache.
	createMask(cache, maskCell = 2) {
		const W = cache.size * cache.cell;
		const size = Math.ceil(W / maskCell);
		const mk = (l) => this.device.createTexture({ label: l, size: [size, size], format: 'rgba16float', usage: usageTex() });
		return { tex: mk('layer mask'), scratch: mk('layer mask scratch'), size, cell: maskCell };
	}

	// Paint one volume: dispatch over its AABB only, then copy that rect back. Cost ∝ its area.
	paintVolume(mask, cache, v) {
		const d = this.device;
		const r = volumeRecord(v);
		const x0 = Math.max(0, Math.floor(r.aabb[0] / mask.cell)), z0 = Math.max(0, Math.floor(r.aabb[1] / mask.cell));
		const x1 = Math.min(mask.size, Math.ceil(r.aabb[2] / mask.cell) + 1), z1 = Math.min(mask.size, Math.ceil(r.aabb[3] / mask.cell) + 1);
		if (x1 <= x0 || z1 <= z0) return 0;
		const ex = x1 - x0, ez = z1 - z0;
		const pb = this.params('paint_volume', {
			origin_x: x0, origin_y: z0, extent_x: ex, extent_y: ez, mask_size: mask.size, base_size: cache.size,
			reserved0: 0, reserved1: 0, mask_cell: mask.cell, base_cell: cache.cell, reserved2: 0, reserved3: 0,
			v0: r.v0, v1: r.v1, v2: r.v2, v3: r.v3,
		});
		const { pipeline } = this.kernel('paint_volume');
		const enc = d.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, this.bind('paint_volume', [pb, cache.stateTex, mask.tex, mask.scratch]));
		pass.dispatchWorkgroups(Math.ceil(ex / 8), Math.ceil(ez / 8), 1);
		pass.end();
		enc.copyTextureToTexture({ texture: mask.scratch, origin: [x0, z0, 0] }, { texture: mask.tex, origin: [x0, z0, 0] }, [ex, ez, 1]);
		d.queue.submit([enc.finish()]);
		pb.destroy();
		return ex * ez;
	}

	clearMask(mask) {
		// Recreate instead of clearing: WebGPU zero-initialises new textures.
		mask.tex.destroy();
		mask.tex = this.device.createTexture({ label: 'layer mask', size: [mask.size, mask.size], format: 'rgba16float', usage: usageTex() });
	}

	// Realtime detail tile from the baked cache + layer mask. Pure function; O(1) per texel in the
	// number of volumes. tile = { x, z, size (m), res }, world coords 0..W.
	// Returns rgba32float (height, material id, packed layer weights, 0).
	detailTile(cache, mask, tile, layers = DEFAULT_LAYERS, seed = 1) {
		const d = this.device;
		const L = { ...DEFAULT_LAYERS, ...layers };
		const out = this.tex('detail tile', tile.res, 'rgba32float');
		const pb = this.params('detail_tile', {
			res: tile.res, base_size: cache.size, mask_size: mask.size, seed, path_material: cache.pathMaterial ?? PATH_MATERIAL,
			reserved0: 0, reserved1: 0, reserved2: 0,
			tile_x: tile.x, tile_z: tile.z, tile_size: tile.size, base_cell: cache.cell, mask_cell: mask.cell,
			rock_amp: L.rockAmp, rock_freq: L.rockFreq, cliff_step: L.cliffStep, cliff_sharp: L.cliffSharp,
			reserved3: 0, reserved4: 0, reserved5: 0,
		});
		const enc = d.createCommandEncoder();
		const pass = enc.beginComputePass();
		this.dispatch(pass, 'detail_tile', this.bind('detail_tile', [pb, cache.stateTex, cache.matTex, mask.tex, out]), tile.res);
		pass.end();
		d.queue.submit([enc.finish()]);
		pb.destroy();
		return out;
	}

	// Read a texture back to a compact typed array. channels = components per texel;
	// bytes = bytes per component (4 for *32float, 1 for rgba8unorm).
	async readback(tex, size, channels, bytes = 4) {
		const d = this.device;
		const bpt = bytes * channels;
		const paddedRow = Math.ceil((size * bpt) / 256) * 256;
		const buf = d.createBuffer({ size: paddedRow * size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const enc = d.createCommandEncoder();
		enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: paddedRow, rowsPerImage: size }, [size, size, 1]);
		d.queue.submit([enc.finish()]);
		await buf.mapAsync(GPUMapMode.READ);
		const T = bytes === 1 ? Uint8Array : Float32Array;
		const src = new T(buf.getMappedRange());
		const stride = paddedRow / bytes;
		const rowLen = size * channels;
		const out = new T(size * rowLen);
		for (let y = 0; y < size; y++) out.set(src.subarray(y * stride, y * stride + rowLen), y * rowLen);
		buf.unmap();
		buf.destroy();
		return out;
	}
}
