// ATLAS Cakery project model: biome, rock type and vegetation type definitions plus the biome cell
// layout, and the compiler that turns them into what Baker.bake takes ({ materials, biomes }).
// No DOM, no GPU: the panel (projectpanel.js) edits these objects, projectfs.js stores them.
//
// A project is
//   { layout, biome: { name: def }, rock: { name: def }, veg: { name: def } }
// Names are the ids (and file names); definitions refer to each other by name. Insertion order is
// kept and is the material / list order the compiler uses.

import { BIOMES, MATERIALS, DEFAULT_BIOMES } from './bake.js';

export const KINDS = {
	biome: { dir: 'biomes', ext: '.biome.json', label: 'Biomes', one: 'biome' },
	rock: { dir: 'rocks', ext: '.rock.json', label: 'Rocks', one: 'rock type' },
	veg: { dir: 'vegetation', ext: '.veg.json', label: 'Vegetation', one: 'vegetation type' },
};
export const LAYOUT_FILE = 'project.json';
export const FORMAT = 'atlas-cakery-project';

// Built-in materials the compiler always adds (detail layers and the snow pass look them up by name).
const PATH = MATERIALS.find((m) => m.name === 'gravel path');
const SNOW = MATERIALS.find((m) => m.name === 'snow');
export const RESERVED = [PATH.name, SNOW.name];

// ---------------------------------------------------------------- field schema
// One table per kind: the inspector, the defaults and the cleaner all read it.
//   num: min/max/step (the slider range; typed values may go beyond it, clamped to lo/hi if given)
//   color: [r, g, b] 0..1     select: options     ref: name of another kind ('' = none)
//   rocks: { rockName: weight }
const num = (key, label, def, min, max, step, tip, extra = {}) => ({ key, label, type: 'num', def, min, max, step, tip, ...extra });

export const FIELDS = {
	biome: [
		{ group: 'Map', fields: [
			{ key: 'color', label: 'map colour', type: 'color', def: [0.6, 0.6, 0.6], tip: 'Tint in the "show biomes" overlay.' },
		] },
		{ group: 'Base shape', fields: [
			num('relief', 'relief ×', 1, 0, 3, 0.01, 'Multiplier on the shared noise relief (amplitude slider).', { lo: 0 }),
			num('ridge', 'ridge', 0.5, 0, 1, 0.01, 'Rounded fBm hills (0) to sharp ridged crests (1).', { lo: 0, hi: 1 }),
			num('hills', 'rolling hills', 0.05, 0, 1, 0.01, 'Amount of rolling-hill noise added on top.', { lo: 0 }),
			num('base', 'base offset', 0, -0.3, 0.5, 0.01, 'Height offset, fraction of amplitude.'),
			num('massif', 'massif', 0, 0, 2, 0.05, 'A dome centred (jittered) in every cell of this biome, fraction of amplitude, so each cell gets a peak.', { lo: 0 }),
			num('plateau', 'terracing', 0, 0, 1, 0.01, 'Terrace the shape into flat benches with risers.', { lo: 0, hi: 1 }),
			num('plateauStep', 'terrace step m', 44, 5, 200, 1, 'Height of one terrace.', { lo: 1 }),
			num('plateauSharp', 'riser sharpness', 0.8, 0, 1, 0.01, 'How abrupt the terrace risers are (1 = vertical).', { lo: 0, hi: 0.999 }),
			num('table', 'tableland', 0, 0, 1, 0.01, 'Noise-shaped raised tableland in the cell, fraction of amplitude.', { lo: 0 }),
		] },
		{ group: 'Sediment & rock layers', fields: [
			num('soil', 'loose soil ×', 1, 0, 4, 0.05, 'Multiplier on the initial loose sediment layer.', { lo: 0 }),
			num('strata', 'stratum m', 40, 4, 200, 1, 'Thickness of one rock layer; each layer picks a rock by the weights below.', { lo: 1 }),
			num('warp', 'strata warp ×', 1, 0, 3, 0.05, 'How much the strata bend (multiplier on the global warp).', { lo: 0 }),
			num('cap', 'caprock fraction', 0, 0, 0.9, 0.01, 'Top fraction of every stratum that is the project\'s caprock (hard, sharp rims). Needs a rock with role "caprock".', { lo: 0, hi: 0.95 }),
			{ key: 'rocks', label: 'rock weights', type: 'rocks', def: {}, tip: 'Chance of each rock type per stratum.' },
		] },
		{ group: 'Climate', fields: [
			num('rain', 'base moisture ×', 1, 0, 3, 0.05, 'Rain multiplier: feeds the erosion, vegetation and the snowline. The wind field scales it further.', { lo: 0 }),
			num('wind', 'wind ×', 1, 0, 4, 0.05, 'Multiplier on wind lift and abrasion.', { lo: 0 }),
			num('cover', 'ground cover ×', 1, 0, 2, 0.05, 'Multiplier on erodibility: vegetation roots hold soil (lower = more protected).', { lo: 0 }),
		] },
		{ group: 'Vegetation', fields: [
			{ key: 'ground', label: 'ground cover', type: 'ref', ref: 'veg', refKind: 'ground', def: '', tip: 'Ground cover vegetation type (grass, scrub…). Its growth rules apply in this biome.' },
			{ key: 'trees', label: 'trees', type: 'ref', ref: 'veg', refKind: 'trees', def: '', tip: 'Tree vegetation type; takes over where ground cover is dense. None = no trees.' },
		] },
	],
	rock: [
		{ group: 'Rock type', fields: [
			{ key: 'role', label: 'role', type: 'select', def: 'rock', options: ['rock', 'caprock', 'sediment'], tip: 'rock: picked per stratum by biome weights. caprock: the hard top of each stratum in biomes with a caprock fraction (one per project). sediment: the loose layer everything erodes into (exactly one per project).' },
			{ key: 'color', label: 'colour', type: 'color', def: [0.5, 0.5, 0.5] },
			num('erodibility', 'erodibility', 0.5, 0, 1.5, 0.01, 'How fast water wears it down (sediment ~1, granite ~0.15).', { lo: 0 }),
			num('talus', 'talus tan', 1, 0.2, 6, 0.05, 'Steepest stable slope (tan). Steeper faces slump.', { lo: 0.05 }),
			num('abrasion', 'wind abrasion', 0.5, 0, 1.5, 0.01, 'How fast wind-blown sand wears it.', { lo: 0 }),
			num('creep', 'creep', 1, 0, 1, 0.05, 'Hillslope creep factor on bare faces (0 keeps rims sharp).', { lo: 0, hi: 1 }),
		] },
	],
	veg: [
		{ group: 'Vegetation type', fields: [
			{ key: 'kind', label: 'kind', type: 'select', def: 'ground', options: ['ground', 'trees'], tip: 'ground: cover that grows on soil (grass, scrub). trees: a canopy over the ground cover where it is dense.' },
			{ key: 'color', label: 'lush colour', type: 'color', def: [0.34, 0.53, 0.21], tip: 'Colour at full cover and plenty of moisture.' },
			{ key: 'dryColor', label: 'dry colour', type: 'color', def: [0.66, 0.62, 0.36], tip: 'Ground cover colour in dry ground.' },
		] },
		{ group: 'Growth (ground cover)', when: (d) => d.kind === 'ground', fields: [
			num('minMoisture', 'moisture for full cover', 0.9, 0, 3, 0.05, 'Moisture index (rain × + river wetness + runoff) at which cover is full; it ramps up from 0.', { lo: 0 }),
			num('minSoil', 'soil depth m', 0.2, 0, 2, 0.01, 'Loose soil depth for full cover (thinner soil still carries some).', { lo: 0 }),
			num('maxSlope', 'max slope tan', 0.7, 0.1, 2, 0.01, 'Cover fades from this slope to 1.8× it.', { lo: 0.01 }),
			num('treeline', 'treeline m', 10000, 0, 10000, 10, 'Above this height only sparse alpine cover remains.', { lo: 0 }),
			num('maxWater', 'max standing water m', 0.25, 0, 2, 0.01, 'Mean water depth that drowns cover (lakes, channel beds).', { lo: 0 }),
		] },
		{ group: 'Growth (trees)', when: (d) => d.kind === 'trees', fields: [
			num('treeCover', 'cover for trees', 0.45, 0, 1, 0.01, 'Ground-cover density above which trees take over (they ramp in over a wide band).', { lo: 0, hi: 1 }),
		] },
	],
	layout: [
		{ group: 'Biome cells', fields: [
			num('grid', 'cells per side', 12, 2, 24, 1, 'About this many Voronoi cells per map side.', { lo: 1, int: true }),
			num('edge', 'seam width', 0.3, 0, 1, 0.05, 'Height blend across cell borders, in cell sizes. 0 = hard steps.', { lo: 0 }),
			{ key: 'outer', label: 'outer ring biome', type: 'ref', ref: 'biome', def: '', tip: 'Cells whose seed lies outside the circle become this biome; the rest are lifted into a plateau. None = no ring.' },
			num('radius', 'ring radius', 0.5, 0.1, 0.7, 0.01, 'Circle radius as a fraction of the map size.', { lo: 0.01 }),
			num('lift', 'plateau lift', 0.2, 0, 0.5, 0.025, 'Height of the interior over the outer ring, fraction of amplitude.', { lo: 0 }),
		] },
	],
};

export const fieldList = (kind) => FIELDS[kind].flatMap((g) => g.fields);

// ---------------------------------------------------------------- presets
// The built-in biomes, rocks and vegetation as project definitions. A new project starts from
// these, and any item can be created from one.

const VEG_DRY = [0.66, 0.62, 0.36], VEG_LUSH = [0.34, 0.53, 0.21];
const GROUND_NAMES = { mountains: 'alpine meadow', mesa: 'desert grass', forest: 'woodland grass', plains: 'prairie', lowlands: 'lowland grass' };
const FOREST = MATERIALS.find((m) => m.name === 'forest floor');

function rockPresets() {
	const out = {};
	MATERIALS.forEach((m, i) => {
		if (m.special) return;
		out[m.name] = { role: i === 0 ? 'sediment' : m.name === 'caprock' ? 'caprock' : 'rock', color: [...m.color], erodibility: m.erodibility, talus: m.talus, abrasion: m.abrasion, creep: m.creep ?? 1 };
	});
	return out;
}

function vegPresets() {
	const out = {};
	for (const [b, name] of Object.entries(GROUND_NAMES)) {
		const d = BIOMES[b];
		out[name] = { kind: 'ground', color: [...VEG_LUSH], dryColor: [...VEG_DRY], minMoisture: d.vegMoist, minSoil: d.vegSoil, maxSlope: d.vegSlope, treeline: d.treeline, maxWater: d.vegWet };
	}
	out['broadleaf forest'] = { kind: 'trees', color: [...FOREST.color], dryColor: [...FOREST.color], treeCover: BIOMES.forest.treeCover };
	return out;
}

function biomePresets() {
	const out = {};
	for (const [name, d] of Object.entries(BIOMES)) {
		const rocks = {};
		d.rockWeights.forEach((w, i) => { if (i > 0 && w > 0) rocks[MATERIALS[i].name] = w; });
		out[name] = {
			color: [...d.color], relief: d.relief, ridge: d.ridge, hills: d.hills, base: d.base, massif: d.massif ?? 0,
			plateau: d.plateau, plateauStep: d.plateauStep, plateauSharp: d.plateauSharp ?? 0.8, table: d.table ?? 0,
			soil: d.soil, strata: d.strata, warp: d.warp, cap: d.cap ?? 0, rocks,
			rain: d.rain, wind: d.wind, cover: d.cover,
			ground: d.veg ? GROUND_NAMES[name] : '', trees: d.trees ? 'broadleaf forest' : '',
		};
	}
	return out;
}

const cleanAll = (kind, map) => Object.fromEntries(Object.entries(map).map(([n, d]) => [n, cleanDef(kind, d)]));
let presets = null;
/** Built-in definitions per kind, cleaned (every field present). */
export function presetDefs() {
	presets ??= { biome: cleanAll('biome', biomePresets()), rock: cleanAll('rock', rockPresets()), veg: cleanAll('veg', vegPresets()) };
	return presets;
}
export const DEFAULT_LAYOUT = {
	format: FORMAT, version: 1,
	biomes: [...DEFAULT_BIOMES.list], outer: DEFAULT_BIOMES.outer,
	grid: DEFAULT_BIOMES.grid, edge: DEFAULT_BIOMES.edge, radius: DEFAULT_BIOMES.radius, lift: DEFAULT_BIOMES.lift,
};

const clone = (o) => JSON.parse(JSON.stringify(o));

/** The default project: every preset, in the built-in order. */
export function defaultProject() {
	const P = presetDefs();
	return recordOrder({ layout: cleanLayout(clone(DEFAULT_LAYOUT)), biome: clone(P.biome), rock: clone(P.rock), veg: clone(P.veg) });
}

export function emptyProject() {
	return { layout: { ...clone(DEFAULT_LAYOUT), biomes: [], outer: '' }, biome: {}, rock: {}, veg: {} };
}

// ---------------------------------------------------------------- cleaning
// Every definition read from disk or typed in goes through these: missing fields get defaults,
// numbers are clamped, wrong types are replaced. Unknown keys are dropped.

function cleanColor(v, def) {
	if (Array.isArray(v) && v.length === 3 && v.every((x) => Number.isFinite(+x))) return v.map((x) => Math.min(1, Math.max(0, +x)));
	return [...def];
}

function cleanField(f, v) {
	if (f.type === 'num') {
		let x = Number(v);
		if (!Number.isFinite(x)) x = f.def;
		if (f.lo !== undefined) x = Math.max(f.lo, x);
		if (f.hi !== undefined) x = Math.min(f.hi, x);
		return f.int ? Math.round(x) : x;
	}
	if (f.type === 'color') return cleanColor(v, f.def);
	if (f.type === 'select') return f.options.includes(v) ? v : f.def;
	if (f.type === 'ref') return typeof v === 'string' ? v : f.def;
	if (f.type === 'rocks') {
		const out = {};
		if (v && typeof v === 'object') for (const [k, w] of Object.entries(v)) { const x = Number(w); if (Number.isFinite(x) && x > 0) out[String(k)] = x; }
		return out;
	}
	return f.def;
}

export function cleanDef(kind, obj) {
	const o = obj && typeof obj === 'object' ? obj : {};
	const out = {};
	for (const f of fieldList(kind)) out[f.key] = cleanField(f, o[f.key]);
	return out;
}

export function cleanLayout(obj) {
	const o = obj && typeof obj === 'object' ? obj : {};
	const out = { format: FORMAT, version: 1, ...cleanDef('layout', o) };
	out.biomes = Array.isArray(o.biomes) ? o.biomes.filter((n) => typeof n === 'string') : [];
	// Definition order per kind. Rock order is the order strata pick from the weights, so it is part
	// of the result; files on disk have no order of their own.
	out.order = {};
	for (const k of Object.keys(KINDS)) out.order[k] = Array.isArray(o.order?.[k]) ? o.order[k].filter((n) => typeof n === 'string') : [];
	return out;
}

/** Reorder a kind's definitions by layout.order (unlisted ones keep their order, after). */
export function applyOrder(project) {
	for (const k of Object.keys(KINDS)) {
		const want = project.layout.order?.[k] ?? [], map = project[k], out = {};
		for (const n of want) if (n in map) out[n] = map[n];
		for (const [n, d] of Object.entries(map)) if (!(n in out)) out[n] = d;
		project[k] = out;
	}
	return project;
}

/** Record the current definition order in the layout (before saving it). */
export function recordOrder(project) {
	project.layout.order = Object.fromEntries(Object.keys(KINDS).map((k) => [k, Object.keys(project[k])]));
	return project;
}

/** A safe file name (Windows, macOS, Linux). Throws when nothing is left. */
export function cleanName(s) {
	// eslint-disable-next-line no-control-regex
	const n = String(s ?? '').replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '-').replace(/^[.\s]+|[.\s]+$/g, '').slice(0, 60);
	if (!n) throw new Error('Give it a name.');
	return n;
}

// ---------------------------------------------------------------- references

/** Point every reference to `kind` `from` at `to` ('' clears it). Returns the touched items as [kind, name]. */
export function renameRefs(project, kind, from, to) {
	const touched = [];
	if (kind === 'rock') {
		for (const [n, b] of Object.entries(project.biome)) {
			if (!(from in b.rocks)) continue;
			const w = b.rocks[from];
			delete b.rocks[from];
			if (to) b.rocks[to] = w;
			touched.push(['biome', n]);
		}
	}
	if (kind === 'veg') {
		for (const [n, b] of Object.entries(project.biome)) {
			let t = false;
			for (const k of ['ground', 'trees']) if (b[k] === from) { b[k] = to; t = true; }
			if (t) touched.push(['biome', n]);
		}
	}
	if (kind === 'biome') {
		const L = project.layout;
		const i = L.biomes.indexOf(from);
		if (i >= 0) { if (to) L.biomes[i] = to; else L.biomes.splice(i, 1); touched.push(['layout', '']); }
		if (L.outer === from) { L.outer = to; touched.push(['layout', '']); }
	}
	return touched;
}

/** Insert under a new name keeping insertion order (rename in place). */
export function renameKey(map, from, to) {
	const out = {};
	for (const [k, v] of Object.entries(map)) out[k === from ? to : k] = v;
	return out;
}

// ---------------------------------------------------------------- compile
// project -> { materials, biomes, biomeVeg, biomeColors, warnings }
//   materials: sediment, rocks (project order), caprock, gravel path, vegetation types, snow
//   biomes: Baker.bake's { grid, edge, list, outer, radius, lift }; list objects use bake.js's
//           biome field names (relief, …, rockWeights index-aligned with materials, veg, trees)
//   biomeVeg[i]: { dry, lush, tree } colours for the renderer, per compiled biome index
// only: a biome name = that biome alone (every cell), for previews.

export function compile(project, { only = null } = {}) {
	const warnings = [];
	const rocks = Object.entries(project.rock);
	const sed = rocks.filter(([, r]) => r.role === 'sediment');
	const caps = rocks.filter(([, r]) => r.role === 'caprock');
	const plain = rocks.filter(([, r]) => r.role === 'rock');
	if (sed.length !== 1) throw new Error(sed.length ? `Only one rock type can be sediment (${sed.map(([n]) => n).join(', ')}).` : 'The project needs one rock type with role "sediment".');
	if (caps.length > 1) throw new Error(`Only one rock type can be caprock (${caps.map(([n]) => n).join(', ')}).`);
	if (!plain.length) throw new Error('The project needs at least one rock type with role "rock".');
	if (plain.length + caps.length > 8) throw new Error('At most 8 rock types (caprock included).');

	const mat = (name, r, special = false) => ({ name, color: [...r.color], erodibility: r.erodibility, talus: r.talus, abrasion: r.abrasion, creep: r.creep, special });
	const materials = [mat(sed[0][0], sed[0][1]), ...plain.map(([n, r]) => mat(n, r)), ...caps.map(([n, r]) => mat(n, r))];
	// The hillslope kernel uses id 0's talus as a lower bound for every material.
	if (materials.some((m) => m.talus < materials[0].talus)) warnings.push(`"${materials[0].name}" (sediment) should have the lowest talus.`);
	materials.push({ ...PATH, color: [...PATH.color] });
	const vegs = Object.entries(project.veg);
	for (const [n, v] of vegs) {
		if (RESERVED.includes(n) || materials.some((m) => m.name === n)) throw new Error(`Vegetation type "${n}" has the same name as a material.`);
		materials.push({ name: n, color: [...v.color], erodibility: 1, talus: 0.6, abrasion: 0, special: true });
	}
	materials.push({ ...SNOW, color: [...SNOW.color] });
	const index = new Map(materials.map((m, i) => [m.name, i]));

	const L = project.layout;
	let names;
	if (only) {
		if (!project.biome[only]) throw new Error(`No biome "${only}".`);
		// Twice, so the base takes the Voronoi path: every cell then gets its own massif and tableland.
		names = [only, only];
	} else {
		names = L.biomes.filter((n) => { if (project.biome[n]) return true; warnings.push(`Layout lists missing biome "${n}".`); return false; });
		const outer = L.outer && project.biome[L.outer] ? L.outer : '';
		if (L.outer && !outer) warnings.push(`Outer ring biome "${L.outer}" is missing.`);
		names = names.filter((n) => n !== outer);
		if (outer) names.push(outer); // the outer biome must be last
		if (!names.length) throw new Error('No biomes in the cell layout.');
		if (outer && names.length < 2) throw new Error('The outer ring needs at least one other biome inside it.');
	}

	const capId = caps.length ? index.get(caps[0][0]) : -1;
	const list = names.map((n) => {
		const b = project.biome[n];
		const rockWeights = new Array(materials.length).fill(0);
		for (const [r, w] of Object.entries(b.rocks)) {
			const id = index.get(r);
			if (id === undefined || id === 0 || materials[id].special) { warnings.push(`Biome "${n}": "${r}" is not a rock type.`); continue; }
			if (id === capId) { warnings.push(`Biome "${n}": the caprock is placed by "caprock fraction", not by weight.`); continue; }
			rockWeights[id] = w;
		}
		if (!rockWeights.some((w) => w > 0)) { warnings.push(`Biome "${n}" has no rock weights; using "${plain[0][0]}".`); rockWeights[1] = 1; }
		let cap = b.cap;
		if (cap > 0 && capId < 0) { warnings.push(`Biome "${n}" has a caprock fraction but the project has no caprock.`); cap = 0; }
		const g = b.ground ? project.veg[b.ground] : null, t = b.trees ? project.veg[b.trees] : null;
		if (b.ground && !g) warnings.push(`Biome "${n}": no vegetation type "${b.ground}".`);
		if (b.trees && !t) warnings.push(`Biome "${n}": no vegetation type "${b.trees}".`);
		if (g && g.kind !== 'ground') warnings.push(`Biome "${n}": "${b.ground}" is a tree type, used as ground cover.`);
		return {
			name: n, color: [...b.color],
			relief: b.relief, ridge: b.ridge, plateau: b.plateau, plateauStep: b.plateauStep, plateauSharp: b.plateauSharp, base: b.base, hills: b.hills,
			massif: b.massif, table: b.table, cap,
			rain: b.rain, soil: b.soil, warp: b.warp, strata: b.strata, cover: b.cover, wind: b.wind, rockWeights,
			veg: g ? b.ground : null, vegSoil: g?.minSoil ?? 0, vegSlope: g?.maxSlope ?? 0, treeline: g?.treeline ?? 0, vegMoist: g?.minMoisture ?? 0, vegWet: g?.maxWater ?? 0,
			trees: t && g ? b.trees : null, treeCover: t?.treeCover ?? 0,
		};
	});
	const outerName = only ? null : (L.outer && project.biome[L.outer] ? L.outer : null);
	const biomes = {
		grid: L.grid, edge: L.edge, list,
		outer: outerName ? list[list.length - 1] : null,
		radius: L.radius, lift: L.lift,
	};
	const biomeVeg = list.map((b) => {
		const g = b.veg ? project.veg[b.veg] : null, t = b.trees ? project.veg[b.trees] : null;
		return { dry: g ? [...g.dryColor] : VEG_DRY, lush: g ? [...g.color] : VEG_LUSH, tree: t ? [...t.color] : FOREST.color };
	});
	return { materials, biomes, biomeVeg, biomeColors: list.map((b) => b.color), names, warnings };
}
