#!/usr/bin/env node
// Build the WGSL kernels for both hosts.
//
//   - expands //#include "path" (paths are relative to shaders/)
//   - checks every kernel against shaders/manifest.json: entry point present, every @binding
//     declared in the text appears in the manifest and vice versa
//   - resolves uniform param byte offsets (WGSL uniform layout) and writes them into the
//     emitted manifest, so the TS and C# hosts never hardcode a struct
//   - emits dist/kernels/*.wgsl (authoritative text, what naga will consume later)
//     and dist/kernels.js (same text as an ES module, for the web demo)
//
// Usage: node tools/build-shaders.mjs [--check]

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SHADERS = path.join(ROOT, 'shaders');
const DIST = path.join(ROOT, 'dist');
const CHECK_ONLY = process.argv.includes('--check');

const fails = [];
const fail = (m) => fails.push(m);

function expandIncludes(relPath, stack = []) {
	if (stack.includes(relPath)) {
		fail(`${relPath}: circular include ${[...stack, relPath].join(' -> ')}`);
		return '';
	}
	const abs = path.join(SHADERS, relPath);
	if (!fs.existsSync(abs)) {
		fail(`${relPath}: missing include target ${abs}`);
		return '';
	}
	const text = fs.readFileSync(abs, 'utf8');
	return text
		.split('\n')
		.map((line) => {
			const m = line.match(/^\s*\/\/#include\s+"([^"]+)"/);
			if (!m) return line;
			return `// ---- begin ${m[1]} ----\n${expandIncludes(m[1], [...stack, relPath])}\n// ---- end ${m[1]} ----`;
		})
		.join('\n');
}

// WGSL uniform address space layout for the flat scalar/vector types we allow in params.
// Nested structs and arrays are rejected on purpose (see docs/00-architecture.md).
const TYPE_INFO = {
	u32: { size: 4, align: 4 },
	i32: { size: 4, align: 4 },
	f32: { size: 4, align: 4 },
	vec2f: { size: 8, align: 8 },
	vec4f: { size: 16, align: 16 },
};
const TYPE_WGSL = { u32: 'u32', i32: 'i32', f32: 'f32', vec2f: 'vec2<f32>', vec4f: 'vec4<f32>' };

function layoutParams(name, params) {
	let offset = 0;
	const fields = [];
	for (const p of params) {
		const info = TYPE_INFO[p.type];
		if (!info) {
			fail(`${name}: param "${p.name}" has unsupported type "${p.type}"`);
			continue;
		}
		offset = Math.ceil(offset / info.align) * info.align;
		fields.push({ name: p.name, type: p.type, wgslType: TYPE_WGSL[p.type], offset, size: info.size });
		offset += info.size;
	}
	const size = Math.ceil(offset / 16) * 16; // uniform buffers are 16-byte aligned
	return { fields, offsetOf: Object.fromEntries(fields.map((f) => [f.name, f.offset])), size };
}

const manifest = JSON.parse(fs.readFileSync(path.join(SHADERS, 'manifest.json'), 'utf8'));
const out = { version: manifest.version, generatedAt: new Date().toISOString(), kernels: {} };
const modules = [];

for (const k of manifest.kernels) {
	const code = expandIncludes(k.file.replace(/^shaders\//, ''));
	const label = k.name;

	if (!new RegExp(`fn\\s+${k.entry}\\s*\\(`).test(code)) fail(`${label}: entry point "${k.entry}" not found`);

	// Binding cross-check.
	const declared = new Set();
	for (const m of code.matchAll(/@group\s*\(\s*(\d+)\s*\)\s*@binding\s*\(\s*(\d+)\s*\)/g)) {
		if (m[1] !== '0') fail(`${label}: @group(${m[1]}) is not supported, everything is group 0`);
		declared.add(Number(m[2]));
	}
	const listed = new Set(k.bindings.map((b) => b.binding));
	for (const b of declared) if (!listed.has(b)) fail(`${label}: @binding(${b}) is in the WGSL but not in the manifest`);
	for (const b of listed) if (!declared.has(b)) fail(`${label}: binding ${b} is in the manifest but not in the WGSL`);

	const uniformBindings = k.bindings.filter((b) => b.kind === 'uniform');
	if (uniformBindings.length !== 1) fail(`${label}: expected exactly one uniform binding for params, got ${uniformBindings.length}`);
	// "params": "<set>" shares one param list (and struct) across kernels via manifest.paramSets.
	if (typeof k.params === 'string') {
		const set = manifest.paramSets?.[k.params];
		if (!set) fail(`${label}: unknown paramSet "${k.params}"`);
		else {
			if (uniformBindings[0] && uniformBindings[0].struct !== set.struct)
				fail(`${label}: uniform struct ${uniformBindings[0].struct} != paramSet struct ${set.struct}`);
			k.paramSet = k.params;
			k.params = set.params;
		}
	}
	const paramInfo = layoutParams(label, k.params ?? []);

	// Params must be declared in the WGSL struct in manifest order.
	const structName = uniformBindings[0]?.struct;
	if (structName) {
		const sm = code.match(new RegExp(`struct\\s+${structName}\\s*\\{([\\s\\S]*?)\\}`));
		if (!sm) {
			fail(`${label}: struct ${structName} not found`);
		} else {
			const names = [...sm[1].matchAll(/(\w+)\s*:\s*[^,]+/g)].map((m) => m[1]);
			const want = (k.params ?? []).map((p) => p.name);
			if (names.join(',') !== want.join(','))
				fail(`${label}: ${structName} fields [${names}] do not match manifest params [${want}]`);
		}
	}

	const storageCount = k.bindings.filter((b) => b.kind === 'storage_texture').length;
	const bufCount = k.bindings.filter((b) => b.kind === 'storage_buffer').length;
	if (bufCount > 4) fail(`${label}: ${bufCount} storage buffers, design limit is 4 per stage`);
	if (storageCount > 4) fail(`${label}: ${storageCount} storage textures, WebGPU's default limit is 4 per stage`);

	modules.push([k.name, code]);
	out.kernels[k.name] = {
		entry: k.entry,
		workgroup: k.workgroup,
		dispatch: k.dispatch,
		bindings: k.bindings,
		params: paramInfo.fields,
		paramsBytes: paramInfo.size,
		paramSet: k.paramSet ?? null,
		source: `kernels/${k.name}.wgsl`,
	};
	console.log(
		`  ${label.padEnd(16)} bindings=${k.bindings.length} storageTex=${storageCount} params=${paramInfo.fields.length} (${paramInfo.size} B)`
	);
}

if (fails.length) {
	console.error('\nFAILED:');
	for (const f of fails) console.error('  - ' + f);
	process.exit(1);
}

if (CHECK_ONLY) {
	console.log('\nshaders OK');
	process.exit(0);
}

fs.mkdirSync(path.join(DIST, 'kernels'), { recursive: true });
for (const [name, code] of modules) fs.writeFileSync(path.join(DIST, 'kernels', `${name}.wgsl`), code);
fs.writeFileSync(path.join(DIST, 'manifest.json'), JSON.stringify(out, null, 2));

const js =
	'// GENERATED by tools/build-shaders.mjs — do not edit.\n' +
	'export const kernelSource = {\n' +
	modules.map(([name, code]) => `\t${JSON.stringify(name)}: ${JSON.stringify(code)}`).join(',\n') +
	'\n};\n' +
	`export const manifest = ${JSON.stringify(out, null, '\t')};\n`;
fs.writeFileSync(path.join(DIST, 'kernels.js'), js);

console.log(`\nwrote dist/kernels/*.wgsl (${modules.length}), dist/manifest.json, dist/kernels.js`);
