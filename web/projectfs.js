// Project folder on disk through the File System Access API (Chromium only), the same way
// EffectOven keeps its catalog:
//
//   <project>/project.json                 cell layout (which biomes, outer ring, grid, seam, lift)
//   <project>/biomes/Mountains.biome.json  one file per biome, rock type and vegetation type;
//   <project>/rocks/Granite.rock.json      the file name is the name
//   <project>/vegetation/Prairie.veg.json
//   <project>/.trash/                      deleted and replaced files, with the time in their names
//
// The folder handle lives in IndexedDB (Chrome may ask for permission again after a reload; the
// request needs a click, so the panel shows Reconnect). Handles inside the browser's private file
// system (what the tests use) are remembered by path in localStorage instead: reading one back
// from IndexedDB closes the page in Chromium.

import { KINDS, LAYOUT_FILE, cleanDef, cleanLayout, emptyProject, applyOrder, recordOrder } from './project.js';

export const folderSupported = () => typeof window !== 'undefined' && typeof window.showDirectoryPicker === 'function';
const TRASH = '.trash';
const KEY = 'atlas-cakery.project';

function idb(mode, fn) {
	return new Promise((res, rej) => {
		const open = indexedDB.open('atlas-cakery', 1);
		open.onupgradeneeded = () => open.result.createObjectStore('handles');
		open.onerror = () => rej(open.error);
		open.onsuccess = () => {
			const tx = open.result.transaction('handles', mode), req = fn(tx.objectStore('handles'));
			tx.oncomplete = () => { open.result.close(); res(req?.result); };
			tx.onerror = () => { open.result.close(); rej(tx.error); };
		};
	});
}

async function rememberHandle(h) {
	const inside = await navigator.storage.getDirectory().then((r) => r.resolve(h)).catch(() => null);
	try {
		if (inside) { localStorage.setItem(`${KEY}.private`, JSON.stringify(inside)); await idb('readwrite', (s) => s.delete(KEY)); }
		else { localStorage.removeItem(`${KEY}.private`); await idb('readwrite', (s) => s.put(h, KEY)); }
	} catch { /* still usable for this session */ }
}
async function recallHandle() {
	const priv = localStorage.getItem(`${KEY}.private`);
	if (priv) {
		let d = await navigator.storage.getDirectory();
		for (const p of JSON.parse(priv)) d = await d.getDirectoryHandle(p, { create: true });
		return d;
	}
	try { return await idb('readonly', (s) => s.get(KEY)); } catch { return null; }
}
export async function forgetFolder() {
	localStorage.removeItem(`${KEY}.private`);
	try { await idb('readwrite', (s) => s.delete(KEY)); } catch { /* nothing stored */ }
}

const stampNow = () => new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
async function has(dir, name) { try { await dir.getFileHandle(name); return true; } catch { return false; } }
async function writeFile(dir, name, text) {
	const w = await (await dir.getFileHandle(name, { create: true })).createWritable();
	try { await w.write(text); await w.close(); } catch (err) { await w.abort().catch(() => {}); throw err; }
}
async function readJson(fh) {
	return JSON.parse(await (await fh.getFile()).text());
}

export class ProjectFolder {
	constructor() {
		this.state = folderSupported() ? 'none' : 'unsupported'; // none | prompt | ready | unsupported
		this.handle = null;
		this.errors = []; // files that could not be read on the last load
	}

	get name() { return this.handle?.name ?? ''; }
	get ready() { return this.state === 'ready'; }

	/** The folder from last time, if any. Returns 'ready', 'prompt' (needs a click) or 'none'. */
	async init() {
		if (this.state === 'unsupported') return this.state;
		const h = await recallHandle().catch(() => null);
		if (!h) return this.state;
		this.handle = h;
		this.state = (await h.queryPermission({ mode: 'readwrite' })) === 'granted' ? 'ready' : 'prompt';
		return this.state;
	}

	async choose() {
		const h = await window.showDirectoryPicker({ id: 'atlas-cakery-project', mode: 'readwrite' });
		await this.attach(h);
	}

	async reconnect() {
		if (!this.handle) return this.choose();
		if ((await this.handle.requestPermission({ mode: 'readwrite' })) === 'granted') this.state = 'ready';
	}

	/** Use a folder directly (tests hand in the private file system, which has the same API). */
	async attach(h) {
		this.handle = h;
		this.state = 'ready';
		await rememberHandle(h);
	}

	async close() {
		await forgetFolder();
		this.handle = null;
		this.state = folderSupported() ? 'none' : 'unsupported';
	}

	async kindDir(kind, create = true) {
		return this.handle.getDirectoryHandle(KINDS[kind].dir, { create });
	}

	/** True when the folder has no project.json and no definitions yet. */
	async isEmpty() {
		if (await has(this.handle, LAYOUT_FILE)) return false;
		for (const kind of Object.keys(KINDS)) {
			let d;
			try { d = await this.kindDir(kind, false); } catch { continue; }
			for await (const [n] of d.entries()) if (n.endsWith(KINDS[kind].ext)) return false;
		}
		return true;
	}

	/** Read the whole project. Unreadable files are skipped and listed in this.errors. */
	async load() {
		const p = emptyProject();
		this.errors = [];
		if (await has(this.handle, LAYOUT_FILE)) {
			try { p.layout = cleanLayout(await readJson(await this.handle.getFileHandle(LAYOUT_FILE))); } catch (e) { this.errors.push(`${LAYOUT_FILE}: ${e.message}`); }
		}
		for (const kind of Object.keys(KINDS)) {
			let d;
			try { d = await this.kindDir(kind, false); } catch { continue; }
			const files = [];
			for await (const [n, h] of d.entries()) if (h.kind === 'file' && n.endsWith(KINDS[kind].ext)) files.push([n, h]);
			// File order is not stable across systems; the layout fixes biome order, the rest go by name.
			files.sort((a, b) => a[0].localeCompare(b[0]));
			for (const [n, h] of files) {
				try { p[kind][n.slice(0, -KINDS[kind].ext.length)] = cleanDef(kind, await readJson(h)); }
				catch (e) { this.errors.push(`${KINDS[kind].dir}/${n}: ${e.message}`); }
			}
		}
		return applyOrder(p);
	}

	async writeDef(kind, name, def) {
		await writeFile(await this.kindDir(kind), name + KINDS[kind].ext, JSON.stringify(def, null, '\t') + '\n');
	}

	async writeLayout(layout) {
		await writeFile(this.handle, LAYOUT_FILE, JSON.stringify(layout, null, '\t') + '\n');
	}

	async writeAll(project) {
		recordOrder(project);
		await this.writeLayout(project.layout);
		for (const kind of Object.keys(KINDS)) for (const [n, d] of Object.entries(project[kind])) await this.writeDef(kind, n, d);
	}

	/** Deleting moves the file to .trash/<kind>/, with the time in the name, so nothing is lost. */
	async trashDef(kind, name) {
		const from = await this.kindDir(kind), file = name + KINDS[kind].ext;
		if (!(await has(from, file))) return;
		const to = await (await this.handle.getDirectoryHandle(TRASH, { create: true })).getDirectoryHandle(KINDS[kind].dir, { create: true });
		await writeFile(to, `${name} ~${stampNow()}${KINDS[kind].ext}`, await (await from.getFileHandle(file)).getFile());
		await from.removeEntry(file);
	}
}
