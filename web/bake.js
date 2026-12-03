// Terraforge bake host for WebGPU. Mirrors what the Godot host will do with RenderingDevice:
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
	talus: 0.8, // tan(~39°)
	thermal_rate: 0.5,
	creep_kappa: 0.3, // hillslope diffusivity, m²/s; host converts to the per-step 'creep' = kappa*dt/cell²
};

export const DEFAULT_BAKE = {
	cfl: 0.7, // dt = cfl * sqrt(cell / (4 g pipe_area)); the pipe model's stability bound scales with sqrt(cell)
	levels: 3, // coarse-to-fine: N/4, N/2, N
	steps: [2400, 300, 100], // per level, coarse first. 4000²: ~8 s on an M4 (1.55 ns per texel-step)
	rainBase: 1.0,
	rainVar: 0.6,
	rainFreq: 1.5,
	initialWater: 0.0,
	fillDepth: 15, // m. Pits shallower than this are filled; deeper ones start as lakes at spill level
	fillEps: 0.002, // m/m. Minimum gradient on filled flats so they drain toward the outlet
	fillCheck: 64, // iterations between convergence checks
	chunkSteps: 50, // steps per submit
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
				e.storageTexture = { access: b.access === 'write' ? 'write-only' : b.access, format: b.format, viewDimension: b.dimension };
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

	baseHeight(size, noise) {
		const t = this.tex('base ' + size, size, 'r32float');
		const pb = this.params('base_height', { size, ...noise });
		const enc = this.device.createCommandEncoder();
		const pass = enc.beginComputePass();
		this.dispatch(pass, 'base_height', this.bind('base_height', [pb, t]), size);
		pass.end();
		this.device.queue.submit([enc.finish()]);
		pb.destroy();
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

	// Full coarse-to-fine bake. Returns { stateTex, size, timings } with the final state texture
	// (height, water, sediment, rain) left on the GPU; the caller reads it back or keeps it.
	async bake(cfg, onProgress = () => {}) {
		const d = this.device;
		const N = cfg.size;
		const B = { ...DEFAULT_BAKE, ...(cfg.bake ?? {}) };
		const E = { ...DEFAULT_EROSION, ...(cfg.erosion ?? {}) };
		const noise = cfg.noise;

		const levels = [];
		for (let i = B.levels - 1; i >= 0; i--) levels.push(Math.max(32, Math.round(N / 2 ** i)));
		const steps = levels.map((_, i) => B.steps[i] ?? B.steps[B.steps.length - 1]);
		const totalSteps = steps.reduce((a, b) => a + b, 0);
		const dummy = this.tex('dummy', 1, 'rgba32float');
		const dummyR = this.tex('dummy r', 1, 'r32float');

		const timings = [];
		let prev = null; // { base, state, size }
		let done = 0;
		const t0 = performance.now();

		for (let li = 0; li < levels.length; li++) {
			const n = levels[li];
			const tl = performance.now();
			const cell = cfg.worldSize / n;
			const dt = B.cfl * Math.sqrt(cell / (4 * E.gravity * E.pipe_area));
			const base = this.baseHeight(n, noise);
			const S = [this.tex(`state${li}a`, n, 'rgba32float'), this.tex(`state${li}b`, n, 'rgba32float')];
			const F = [this.tex(`flux${li}a`, n, 'rgba32float'), this.tex(`flux${li}b`, n, 'rgba32float')];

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
				});
				const enc = d.createCommandEncoder();
				const pass = enc.beginComputePass();
				this.dispatch(pass, 'level_init', this.bind('level_init', [pb, base, prev ? prev.base : dummyR, prev ? prev.state : dummy, S[0], filled ? filled.tex : dummyR]), n);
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
			const ep = this.params('erode_flux', { size: n, seed: noise.seed, flags: 0, reserved: 0, cell, dt, ...E, creep });
			// Two state writes per step (water, advect), so the state ends where it started; flux
			// alternates. Bind groups for both flux parities: F[b] -> F[1-b].
			const groups = [0, 1].map((b) => ({
				flux: this.bind('erode_flux', [ep, S[0], F[b], F[1 - b]]),
				water: this.bind('erode_water', [ep, S[0], F[1 - b], S[1]]),
				advect: this.bind('erode_advect', [ep, S[1], F[1 - b], S[0]]),
			}));
			let b = 0;
			for (let s = 0; s < steps[li]; ) {
				const chunk = Math.min(B.chunkSteps, steps[li] - s);
				const enc = d.createCommandEncoder();
				const pass = enc.beginComputePass();
				for (let c = 0; c < chunk; c++) {
					const g = groups[b];
					this.dispatch(pass, 'erode_flux', g.flux, n);
					this.dispatch(pass, 'erode_water', g.water, n);
					this.dispatch(pass, 'erode_advect', g.advect, n);
					b = 1 - b;
				}
				pass.end();
				d.queue.submit([enc.finish()]);
				await d.queue.onSubmittedWorkDone();
				s += chunk;
				done += chunk;
				onProgress({ level: li, size: n, step: s, steps: steps[li], done, totalSteps });
			}
			ep.destroy();
			F[0].destroy();
			F[1].destroy();
			S[1].destroy();
			timings.push({ size: n, steps: steps[li], cell, dt, creep, ms: performance.now() - tl });
			prev = { base, state: S[0], size: n };
		}

		await d.queue.onSubmittedWorkDone();
		dummy.destroy();
		dummyR.destroy();
		prev.base.destroy();
		return { stateTex: prev.state, size: N, timings, gpuMs: performance.now() - t0 };
	}

	// Read an rgba32float or r32float texture back to a compact Float32Array.
	async readback(tex, size, channels) {
		const d = this.device;
		const bpt = 4 * channels;
		const paddedRow = Math.ceil((size * bpt) / 256) * 256;
		const buf = d.createBuffer({ size: paddedRow * size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const enc = d.createCommandEncoder();
		enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: paddedRow, rowsPerImage: size }, [size, size, 1]);
		d.queue.submit([enc.finish()]);
		await buf.mapAsync(GPUMapMode.READ);
		const src = new Float32Array(buf.getMappedRange());
		const stride = paddedRow / 4;
		const rowLen = size * channels;
		const out = new Float32Array(size * rowLen);
		for (let y = 0; y < size; y++) out.set(src.subarray(y * stride, y * stride + rowLen), y * rowLen);
		buf.unmap();
		buf.destroy();
		return out;
	}
}
