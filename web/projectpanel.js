// Project panel: the authoring UI on the right. Lists biomes, rock types and vegetation types,
// edits them with an inspector built from project.js's FIELDS, creates them from presets, and
// keeps the open folder in sync (every edit is saved to its file shortly after). Previews call
// back into the page: a biome alone over the whole map, or every biome in the cell layout.

import { KINDS, FIELDS, fieldList, presetDefs, defaultProject, cleanDef, cleanLayout, cleanName, renameRefs, renameKey, compile, RESERVED, recordOrder } from './project.js';
import { ProjectFolder } from './projectfs.js';

const TABS = [['layout', 'Layout'], ['biome', 'Biomes'], ['rock', 'Rocks'], ['veg', 'Vegetation']];
const h = (tag, attrs = {}, ...kids) => {
	const e = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) {
		if (k === 'class') e.className = v;
		else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
		else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? '' : v);
	}
	for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : String(c));
	return e;
};
const hex = (c) => '#' + c.map((x) => Math.round(x * 255).toString(16).padStart(2, '0')).join('');
const unhex = (s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16) / 255);
const fmt = (x) => (Math.abs(x) >= 100 ? String(Math.round(x)) : String(+x.toFixed(3)));

export const PANEL_CSS = `
#proj { position: fixed; top: 12px; right: 12px; width: 300px; max-height: calc(100vh - 48px); overflow-y: auto; padding: 10px 12px;
  background: rgba(16,19,24,.86); border: 1px solid rgba(255,255,255,.09); border-radius: 10px; backdrop-filter: blur(8px);
  font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; color: #cfd6e0; }
#proj h1 { margin: 0 0 6px; font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: #8fa0b6; font-weight: 600; }
#proj .folder { color: #93a2b6; margin-bottom: 6px; word-break: break-all; }
#proj .folder b { color: #e7edf5; font-weight: 600; }
#proj .btns { display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0; }
#proj .btns button { width: auto; flex: 1 1 auto; margin: 0; padding: 3px 6px; }
#proj .tabs { display: flex; gap: 2px; margin: 8px 0 6px; border-bottom: 1px solid rgba(255,255,255,.1); }
#proj .tabs button { width: auto; flex: 1; margin: 0; border-radius: 6px 6px 0 0; border-bottom: none; background: transparent; color: #8fa0b6; }
#proj .tabs button.on { background: #1b2028; color: #e7edf5; }
#proj .list { max-height: 180px; overflow-y: auto; margin: 4px 0; }
#proj .item { display: flex; align-items: center; gap: 6px; padding: 2px 6px; border-radius: 5px; cursor: pointer; }
#proj .item:hover { background: rgba(255,255,255,.05); }
#proj .item.sel { background: rgba(106,169,255,.2); color: #fff; }
#proj .item .sw { width: 12px; height: 12px; border-radius: 3px; flex: none; border: 1px solid rgba(255,255,255,.2); }
#proj .item .tag { margin-left: auto; color: #7d8a9b; font-size: 11px; }
#proj .grp { margin: 8px 0 2px; color: #8fa0b6; font-weight: 600; border-top: 1px solid rgba(255,255,255,.06); padding-top: 4px; }
#proj .f { display: flex; align-items: center; gap: 6px; margin: 3px 0; }
#proj .f label { flex: 0 0 110px; color: #93a2b6; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#proj .f input[type=range] { flex: 1; min-width: 0; accent-color: #6aa9ff; }
#proj .f input[type=number] { width: 58px; font: inherit; color: #e7edf5; background: #1b2028; border: 1px solid rgba(255,255,255,.12); border-radius: 5px; padding: 1px 4px; }
#proj .f select { flex: 1; min-width: 0; }
#proj .f input[type=color] { width: 40px; height: 20px; padding: 0; border: none; background: none; }
#proj .warn { color: #ffcf7a; white-space: pre-wrap; margin-top: 6px; }
#proj .err { color: #ff9d9d; white-space: pre-wrap; margin-top: 6px; }
#proj .muted { color: #7d8a9b; }
#proj { max-height: calc(100dvh - 48px); overscroll-behavior: contain; touch-action: pan-y; -webkit-tap-highlight-color: transparent; }
#proj.closed > h1 { margin: 0; }
@media (pointer: coarse) {
  #proj { width: 330px; font-size: 13px; }
  #proj > h1 { min-height: 32px; font-size: 13px; }
  #proj .btns button, #proj .tabs button { min-height: 36px; padding: 6px 8px; }
  #proj .item { padding: 8px 8px; }
  #proj .list { max-height: 240px; }
  #proj .f { min-height: 34px; }
  #proj .f input[type=range] { height: 30px; }
  #proj .f input[type=number] { width: 66px; padding: 5px 6px; font-size: 16px; }
  #proj select { font-size: 16px; }
  #proj .f input[type=color] { width: 48px; height: 30px; }
}
@media (max-width: 720px) {
  #proj { top: auto; bottom: 12px; left: 12px; width: auto; max-height: calc(50dvh - 18px); }
}
`;

export class ProjectPanel {
	/** opts: { onChange(project), onPreview({ mode: 'biome'|'cells', biome }) } */
	constructor(root, opts) {
		this.root = root;
		this.opts = opts;
		this.project = defaultProject();
		this.folder = new ProjectFolder();
		this.tab = 'biome';
		this.sel = { biome: Object.keys(this.project.biome)[0], rock: Object.keys(this.project.rock)[0], veg: Object.keys(this.project.veg)[0] };
		this.pending = new Map(); // "kind|name" -> def, written after a short pause
		this.saveTimer = null;
		this.status = '';
		this.render();
	}

	async init() {
		const st = await this.folder.init();
		if (st === 'ready') await this.loadFolder();
		this.render();
	}

	// ---------------------------------------------------------------- folder

	async openFolder() {
		try { await this.folder.choose(); } catch (e) { if (e.name !== 'AbortError') this.fail(e); return; }
		await this.adoptFolder();
	}

	/** After a folder is attached: start an empty one from presets (asks), else load it. */
	async adoptFolder(fillEmpty = null) {
		await this.flush();
		if (await this.folder.isEmpty()) {
			const fill = fillEmpty ?? window.confirm(`"${this.folder.name}" has no project yet.\n\nOK: start it with the built-in biomes, rocks and vegetation.\nCancel: start with the project that is open now.`);
			await this.folder.writeAll(fill ? defaultProject() : this.project);
		}
		await this.loadFolder();
	}

	async loadFolder() {
		this.project = await this.folder.load();
		for (const k of Object.keys(KINDS)) if (!this.project[k][this.sel[k]]) this.sel[k] = Object.keys(this.project[k])[0];
		this.status = this.folder.errors.length ? 'Could not read:\n' + this.folder.errors.join('\n') : '';
		this.render();
		this.changed();
	}

	async reconnect() {
		try { await this.folder.reconnect(); } catch (e) { this.fail(e); return; }
		if (this.folder.ready) await this.loadFolder();
		this.render();
	}

	async closeFolder() {
		await this.flush();
		await this.folder.close();
		this.status = 'Folder closed; the project stays open in memory.';
		this.render();
	}

	/** Unsaved project (no folder): back to the built-in presets. */
	resetToPresets() {
		if (!window.confirm('Replace the open project with the built-in presets?')) return;
		this.project = defaultProject();
		if (this.folder.ready) this.folder.writeAll(this.project).catch((e) => this.fail(e));
		this.render();
		this.changed();
	}

	queueSave(kind, name) {
		if (!this.folder.ready) return;
		this.pending.set(`${kind}|${name}`, [kind, name]);
		clearTimeout(this.saveTimer);
		this.saveTimer = setTimeout(() => this.flush(), 400);
	}

	async flush() {
		clearTimeout(this.saveTimer);
		const jobs = [...this.pending.values()];
		this.pending.clear();
		if (!this.folder.ready) return;
		try {
			for (const [kind, name] of jobs) {
				if (kind === 'layout') await this.folder.writeLayout(recordOrder(this.project).layout);
				else if (this.project[kind][name]) await this.folder.writeDef(kind, name, this.project[kind][name]);
			}
		} catch (e) { this.fail(e); }
	}

	fail(e) {
		console.error(e);
		this.status = 'Error: ' + (e.message ?? e);
		this.render();
	}

	changed() {
		this.opts.onChange?.(this.project);
		this.renderWarnings();
	}

	// ---------------------------------------------------------------- items

	names(kind) { return Object.keys(this.project[kind]); }

	freeName(kind, base) {
		let n = base, i = 2;
		const taken = (x) => this.names(kind).some((k) => k.toLowerCase() === x.toLowerCase()) || (kind !== 'biome' && RESERVED.includes(x));
		while (taken(n)) n = `${base} ${i++}`;
		return n;
	}

	askName(kind, suggestion, current = null) {
		const raw = window.prompt(`Name of the ${KINDS[kind].one}:`, suggestion);
		if (raw === null) return null;
		const n = cleanName(raw);
		const clash = this.names(kind).find((k) => k.toLowerCase() === n.toLowerCase() && k !== current);
		if (clash) throw new Error(`"${clash}" already exists.`);
		if (kind !== 'biome' && RESERVED.includes(n)) throw new Error(`"${n}" is a built-in material name.`);
		if (kind === 'veg' && this.project.rock[n]) throw new Error(`"${n}" is already a rock type.`);
		if (kind === 'rock' && this.project.veg[n]) throw new Error(`"${n}" is already a vegetation type.`);
		return n;
	}

	add(kind, preset, name = null) {
		try {
			const base = preset ? presetDefs()[kind][preset] : cleanDef(kind, {});
			const n = name ?? this.askName(kind, this.freeName(kind, preset || `new ${KINDS[kind].one}`));
			if (!n) return null;
			this.project[kind][n] = cleanDef(kind, JSON.parse(JSON.stringify(base)));
			if (kind === 'biome' && !this.project.layout.biomes.includes(n)) { this.project.layout.biomes.push(n); this.queueSave('layout', ''); }
			this.sel[kind] = n;
			this.queueSave(kind, n);
			this.queueSave('layout', '');
			this.render();
			this.changed();
			return n;
		} catch (e) { this.fail(e); return null; }
	}

	duplicate(kind) {
		const from = this.sel[kind];
		if (!from) return;
		try {
			const n = this.askName(kind, this.freeName(kind, from + ' copy'));
			if (!n) return;
			this.project[kind][n] = JSON.parse(JSON.stringify(this.project[kind][from]));
			if (kind === 'biome') { this.project.layout.biomes.push(n); this.queueSave('layout', ''); }
			this.sel[kind] = n;
			this.queueSave(kind, n);
			this.queueSave('layout', '');
			this.render();
			this.changed();
		} catch (e) { this.fail(e); }
	}

	async rename(kind, to = null) {
		const from = this.sel[kind];
		if (!from) return;
		try {
			const n = to ?? this.askName(kind, from, from);
			if (!n || n === from) return;
			await this.flush();
			this.project[kind] = renameKey(this.project[kind], from, n);
			const touched = renameRefs(this.project, kind, from, n);
			if (this.folder.ready) {
				await this.folder.writeDef(kind, n, this.project[kind][n]);
				if (from.toLowerCase() !== n.toLowerCase()) await this.folder.trashDef(kind, from);
			}
			for (const [k, name] of touched) this.queueSave(k, name);
			this.queueSave('layout', '');
			await this.flush();
			this.sel[kind] = n;
			this.render();
			this.changed();
		} catch (e) { this.fail(e); }
	}

	async remove(kind, confirmIt = true) {
		const n = this.sel[kind];
		if (!n) return;
		if (confirmIt && !window.confirm(`Delete ${KINDS[kind].one} "${n}"?${this.folder.ready ? ' (It goes to .trash.)' : ''}`)) return;
		try {
			await this.flush();
			delete this.project[kind][n];
			const touched = renameRefs(this.project, kind, n, '');
			if (this.folder.ready) await this.folder.trashDef(kind, n);
			for (const [k, name] of touched) this.queueSave(k, name);
			this.queueSave('layout', '');
			await this.flush();
			this.sel[kind] = this.names(kind)[0];
			this.render();
			this.changed();
		} catch (e) { this.fail(e); }
	}

	/** Set one field (from the inspector or a test). */
	set(kind, name, key, value) {
		if (kind === 'layout') {
			this.project.layout = cleanLayout({ ...this.project.layout, [key]: value });
			this.queueSave('layout', '');
		} else {
			const d = this.project[kind][name];
			this.project[kind][name] = cleanDef(kind, { ...d, [key]: value });
			this.queueSave(kind, name);
		}
		this.changed();
	}

	// ---------------------------------------------------------------- render

	render() {
		const r = this.root;
		r.replaceChildren();
		// The title folds the panel (state kept by the page, so it survives reloads).
		const closed = !!this.opts.folded?.();
		const toggle = () => { this.opts.onFold?.(!closed); this.render(); };
		r.classList.toggle('closed', closed);
		r.append(h('h1', { tabindex: 0, role: 'button', 'aria-expanded': String(!closed), onclick: toggle,
			onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } } }, 'Project'));
		if (closed) { this.warnEl = null; return; }
		r.append(this.renderFolder());
		const tabs = h('div', { class: 'tabs' }, TABS.map(([k, label]) => h('button', { class: this.tab === k ? 'on' : '', onclick: () => { this.tab = k; this.render(); } }, label)));
		r.append(tabs);
		if (this.tab === 'layout') r.append(this.renderLayout());
		else r.append(this.renderKind(this.tab));
		this.warnEl = h('div', { class: 'warn' });
		r.append(this.warnEl);
		if (this.status) r.append(h('div', { class: this.status.startsWith('Error') || this.status.startsWith('Could') ? 'err' : 'muted' }, this.status));
		this.renderWarnings();
	}

	renderWarnings() {
		if (!this.warnEl) return;
		let text = '';
		try { text = compile(this.project).warnings.join('\n'); } catch (e) { text = e.message; }
		this.warnEl.textContent = text;
	}

	renderFolder() {
		const f = this.folder, box = h('div');
		if (f.state === 'unsupported') {
			box.append(h('div', { class: 'folder' }, 'Project folders need desktop Chrome or Edge (File System Access; not on phones/tablets). Edits stay in this tab.'));
		} else if (f.state === 'ready') {
			box.append(h('div', { class: 'folder' }, 'folder ', h('b', {}, f.name), ' · saved as you edit'));
			box.append(h('div', { class: 'btns' },
				h('button', { onclick: () => this.openFolder() }, 'Open other…'),
				h('button', { onclick: () => this.loadFolder(), title: 'Read the folder again (after editing files outside)' }, '⟳ Reload'),
				h('button', { onclick: () => this.closeFolder() }, 'Close')));
		} else if (f.state === 'prompt') {
			box.append(h('div', { class: 'folder' }, 'folder ', h('b', {}, f.name), ' needs permission again'));
			box.append(h('div', { class: 'btns' }, h('button', { onclick: () => this.reconnect() }, 'Reconnect'), h('button', { onclick: () => this.openFolder() }, 'Open other…')));
		} else {
			box.append(h('div', { class: 'folder' }, 'No folder: the built-in presets, not saved.'));
			box.append(h('div', { class: 'btns' },
				h('button', { onclick: () => this.openFolder(), title: 'Pick a folder for the project. An empty one is started from the presets.' }, 'Open project folder…'),
				h('button', { onclick: () => this.resetToPresets() }, 'Reset')));
		}
		return box;
	}

	renderKind(kind) {
		const box = h('div');
		const list = h('div', { class: 'list' });
		for (const [n, d] of Object.entries(this.project[kind])) {
			const tag = kind === 'rock' ? (d.role !== 'rock' ? d.role : '') : kind === 'veg' ? d.kind : (this.project.layout.outer === n ? 'outer' : this.project.layout.biomes.includes(n) ? '' : 'not in cells');
			list.append(h('div', { class: 'item' + (this.sel[kind] === n ? ' sel' : ''), onclick: () => { this.sel[kind] = n; this.render(); } },
				h('span', { class: 'sw', style: `background:${hex(d.color)}` }), n, tag ? h('span', { class: 'tag' }, tag) : null));
		}
		box.append(list);
		const presets = Object.keys(presetDefs()[kind]);
		const newSel = h('select', { onchange: (e) => { const v = e.target.value; e.target.value = ''; if (v) this.add(kind, v === '·blank' ? null : v); } },
			h('option', { value: '' }, '+ New…'), h('option', { value: '·blank' }, 'blank'), presets.map((p) => h('option', { value: p }, `from preset: ${p}`)));
		box.append(h('div', { class: 'btns' }, newSel,
			h('button', { onclick: () => this.duplicate(kind) }, 'Duplicate'),
			h('button', { onclick: () => this.rename(kind) }, 'Rename'),
			h('button', { onclick: () => this.remove(kind) }, 'Delete')));
		const name = this.sel[kind];
		if (!name) { box.append(h('div', { class: 'muted' }, `No ${KINDS[kind].label.toLowerCase()} yet.`)); return box; }
		if (kind === 'biome') {
			box.append(h('div', { class: 'btns' },
				h('button', { onclick: () => this.opts.onPreview?.({ mode: 'biome', biome: name }), title: 'Bake this biome alone over the whole map (every cell).' }, 'Preview alone'),
				h('button', { onclick: () => this.opts.onPreview?.({ mode: 'cells' }), title: 'Bake every biome in the cell layout.' }, 'Preview in cells')));
		}
		box.append(this.inspector(kind, name, this.project[kind][name]));
		return box;
	}

	renderLayout() {
		const L = this.project.layout, box = h('div');
		box.append(h('div', { class: 'grp' }, 'Biomes in the cells'));
		for (const n of this.names('biome')) {
			const on = L.biomes.includes(n);
			box.append(h('div', { class: 'f' }, h('input', { type: 'checkbox', checked: on, onchange: (e) => {
				const list = this.names('biome').filter((x) => (x === n ? e.target.checked : L.biomes.includes(x)));
				this.set('layout', '', 'biomes', list);
				this.render();
			} }), h('span', { class: 'sw', style: `display:inline-block;width:10px;height:10px;border-radius:2px;background:${hex(this.project.biome[n].color)}` }), n));
		}
		box.append(this.inspector('layout', '', L));
		box.append(h('div', { class: 'btns' }, h('button', { onclick: () => this.opts.onPreview?.({ mode: 'cells' }) }, 'Preview cells')));
		return box;
	}

	inspector(kind, name, d) {
		const box = h('div');
		for (const g of FIELDS[kind]) {
			if (g.when && !g.when(d)) continue;
			box.append(h('div', { class: 'grp' }, g.group));
			for (const f of g.fields) box.append(this.field(kind, name, d, f));
		}
		return box;
	}

	field(kind, name, d, f) {
		const v = d[f.key];
		const row = h('div', { class: 'f', title: f.tip ?? '' }, h('label', {}, f.label));
		const set = (x, rerender = false) => { this.set(kind, name, f.key, x); if (rerender) this.render(); };
		if (f.type === 'num') {
			const range = h('input', { type: 'range', min: f.min, max: f.max, step: f.step, value: v });
			const box = h('input', { type: 'number', step: f.step, value: fmt(v) });
			range.addEventListener('input', () => { box.value = range.value; set(Number(range.value)); });
			box.addEventListener('change', () => { set(Number(box.value)); const now = this.current(kind, name)[f.key]; box.value = fmt(now); range.value = now; });
			row.append(range, box);
		} else if (f.type === 'color') {
			row.append(h('input', { type: 'color', value: hex(v), oninput: (e) => set(unhex(e.target.value)), onchange: () => this.render() }));
		} else if (f.type === 'select') {
			row.append(h('select', { onchange: (e) => set(e.target.value, true) }, f.options.map((o) => h('option', { value: o, selected: o === v }, o))));
		} else if (f.type === 'ref') {
			let opts = this.names(f.ref);
			if (f.refKind) opts = opts.filter((n) => this.project.veg[n].kind === f.refKind);
			row.append(h('select', { onchange: (e) => set(e.target.value, true) }, h('option', { value: '' }, '(none)'),
				opts.map((o) => h('option', { value: o, selected: o === v }, o)),
				v && !opts.includes(v) ? h('option', { value: v, selected: true }, `${v} (missing)`) : null));
		} else if (f.type === 'rocks') {
			const wrap = h('div', { style: 'flex:1' });
			for (const [rn, r] of Object.entries(this.project.rock)) {
				if (r.role !== 'rock') continue;
				const w = v[rn] ?? 0;
				const range = h('input', { type: 'range', min: 0, max: 1, step: 0.05, value: w });
				const val = h('span', { class: 'muted', style: 'width:32px;text-align:right' }, fmt(w));
				range.addEventListener('input', () => {
					const next = { ...this.current(kind, name).rocks, [rn]: Number(range.value) };
					val.textContent = fmt(Number(range.value));
					set(next);
				});
				wrap.append(h('div', { class: 'f' }, h('span', { class: 'sw', style: `display:inline-block;width:10px;height:10px;border-radius:2px;background:${hex(r.color)}` }), h('label', { style: 'flex:0 0 84px' }, rn), range, val));
			}
			return h('div', { title: f.tip ?? '' }, h('div', { class: 'f' }, h('label', {}, f.label)), wrap);
		}
		return row;
	}

	current(kind, name) { return kind === 'layout' ? this.project.layout : this.project[kind][name]; }
}

export { fieldList };
