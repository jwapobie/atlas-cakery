// Terraforge headless test.
//
//   NODE_PATH=/tmp/castcheck/node_modules node web/test.js
//
// Serves the repo over http (file:// blocks module imports), drives the page on the real GPU
// (Metal via Chrome for Testing), and asserts: boot, finite heights in range, same seed twice
// gives the same hash, a different seed gives a different one, and the framebuffer isn't black.
// Writes preview.png next to this file.

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright-core');

const ROOT = path.resolve(__dirname, '..');
const EXE =
  process.env.HOME +
  '/Library/Caches/ms-playwright/chromium-1243/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing';
const PORT = Number(process.env.TF_PORT || 8849);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wgsl': 'text/plain; charset=utf-8',
  '.png': 'image/png',
};

function serve() {
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(req.url.split('?')[0]);
    if (url === '/favicon.ico') { res.writeHead(204).end(); return; }
    const file = path.join(ROOT, url === '/' ? '/web/index.html' : url);
    if (!file.startsWith(ROOT) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404).end('nope');
      return;
    }
    res.writeHead(200, { 'content-type': MIME[path.extname(file)] ?? 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((ok) => server.listen(PORT, '127.0.0.1', () => ok(server)));
}

let fails = 0;
const ok = (cond, msg, extra = '') => {
  if (!cond) fails++;
  console.log(`  ${cond ? 'ok  ' : 'FAIL'} ${msg}${extra ? ' — ' + extra : ''}`);
  return cond;
};

(async () => {
  const server = await serve();
  const browser = await chromium.launch({
    executablePath: EXE,
    args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'],
  });
  const ctx = await browser.newContext({ viewport: { width: 1400, height: 860 } });
  const page = await ctx.newPage();
  const errs = [];
  page.on('pageerror', (e) => errs.push('PAGE ' + e.message));
  page.on('console', (m) => {
    if (m.type() === 'error' || m.type() === 'warning') {
      const t = m.text();
      if (!/GPU stall|ReadPixels|deprecated/i.test(t)) errs.push(m.type() + ' ' + t.slice(0, 500));
    }
  });

  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${PORT}/web/index.html?size=256&seed=1337`, {
    waitUntil: 'domcontentloaded',
    timeout: 60000,
  });
  await page.waitForFunction(() => window.__tf && (window.__tf.ready !== undefined), null, { timeout: 120000 });
  const ready = await page.evaluate(() => ({ ready: window.__tf.ready, error: window.__tf.error }));
  console.log('boot in', Date.now() - t0, 'ms');
  ok(ready.ready === true, 'page boots with WebGPU', ready.error || '');

  if (!ready.ready) {
    console.log(errs.join('\n'));
    await browser.close();
    server.close();
    process.exit(1);
  }

  await page.waitForFunction(() => window.__tf.stats != null, null, { timeout: 120000 });
  const s1 = await page.evaluate(() => window.__tf.stats);
  const adapter = await page.evaluate(() => window.__tf.adapter);
  console.log('  adapter', JSON.stringify(adapter));
  console.log('  bake', JSON.stringify(s1));

  ok(s1.bad === 0, 'no NaN/Inf heights', `${s1.bad} bad`);
  ok(s1.max > s1.min, 'heights vary', `${s1.min.toFixed(1)}..${s1.max.toFixed(1)}`);
  ok(s1.min >= -0.01, 'heights non-negative', String(s1.min));
  ok(s1.max <= 900.5, 'heights within amplitude', String(s1.max));
  ok(typeof s1.hash === 'string' && s1.hash.length === 8, 'hash computed', s1.hash);
  ok(s1.ms < 30000, 'bake under 30 s at 256²', `${s1.ms?.toFixed(0)} ms`);

  // Same seed twice -> same heights.
  const s1b = await page.evaluate(async () => {
    await window.__tf.regenerate({ seed: 1337 });
    return window.__tf.stats;
  });
  ok(s1b.hash === s1.hash, 'same seed is deterministic', `${s1.hash} vs ${s1b.hash}`);

  // Different seed -> different terrain.
  const s2 = await page.evaluate(async () => {
    await window.__tf.regenerate({ seed: 4242 });
    return window.__tf.stats;
  });
  ok(s2.hash !== s1.hash, 'different seed changes terrain');

  // Higher resolution still works.
  const s3 = await page.evaluate(async () => {
    await window.__tf.regenerate({ size: 1024, seed: 1337 });
    return window.__tf.stats;
  });
  ok(s3.size === 1024 && s3.bad === 0, '1024² bakes', JSON.stringify({ ms: Math.round(s3.ms), max: +s3.max.toFixed(1) }));

  // Let a few frames render, then screenshot.
  await page.waitForTimeout(1200);
  const shot = path.join(__dirname, 'preview.png');
  await page.screenshot({ path: shot });
  ok(fs.existsSync(shot) && fs.statSync(shot).size > 20000, 'screenshot written', `${(fs.statSync(shot).size / 1024).toFixed(0)} KB`);

  ok(errs.length === 0, 'no console errors', errs.slice(0, 4).join(' | '));
  if (errs.length) console.log(errs.join('\n'));

  await browser.close();
  server.close();
  console.log(fails ? `\n${fails} FAILED` : '\nall good');
  process.exit(fails ? 1 : 0);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
