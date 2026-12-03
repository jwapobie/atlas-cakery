// Top-down hillshade + water of the last bake, for diagnosis. Runs in the page.
// Returns a PNG data URL. Usage from playwright: page.evaluate(topdownSrc)
module.exports = `(() => {
  const st = window.__tf.lastState, N = window.__tf.stats.size, cell = window.__tf.cfg.worldSize / N;
  const M = Math.min(N, 1024), f = N / M;
  const cv = document.createElement('canvas'); cv.width = cv.height = M;
  const ctx = cv.getContext('2d'); const img = ctx.createImageData(M, M);
  const H = (x, y) => st[((Math.min(N - 1, Math.max(0, y))) * N + Math.min(N - 1, Math.max(0, x))) * 4];
  const L = [-0.6, 0.55, 0.58]; const ll = Math.hypot(...L);
  for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const sx = Math.floor(x * f), sy = Math.floor(y * f);
    const dx = (H(sx + 1, sy) - H(sx - 1, sy)) / (2 * cell), dy = (H(sx, sy + 1) - H(sx, sy - 1)) / (2 * cell);
    const nx = -dx, ny = 1, nz = -dy, nl = Math.hypot(nx, ny, nz);
    let sh = Math.max(0, (nx * L[0] + ny * L[1] + nz * L[2]) / (nl * ll));
    const w = st[(sy * N + sx) * 4 + 1];
    const mat = window.__tf.lastMat;
    const base = mat ? window.__tf.palette[mat[(sy * N + sx) * 4]] : [0.8, 0.78, 0.72];
    const lit = 0.3 + 0.85 * sh;
    let r = 255 * base[0] * lit, g = 255 * base[1] * lit, b = 255 * base[2] * lit;
    const t = Math.min(1, Math.max(0, (w - 0.03) / 0.5)) * 0.8;
    r = r * (1 - t) + 30 * t; g = g * (1 - t) + 90 * t; b = b * (1 - t) + 160 * t;
    const o = (y * M + x) * 4; img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0); return cv.toDataURL('image/png');
})()`;
