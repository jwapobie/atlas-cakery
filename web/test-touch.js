// Touch / small-screen check: tablet landscape + portrait, phone, desktop. Panel folding, tap tooltips,
// tap places a volume, a pinch does not. Shots in web/shots/touch/.  NODE_PATH=... node web/test-touch.js
const { chromium } = require('playwright-core');
const { serve } = require('./rig.js');
const SHOTS = require('node:path').join(__dirname, 'shots', 'touch');
require('node:fs').mkdirSync(SHOTS, { recursive: true });
const EXE = process.env.HOME + '/Library/Caches/ms-playwright/chromium-1243/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing';
(async () => {
  const server = await serve(); const port = server.address().port;
  const browser = await chromium.launch({ executablePath: EXE, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu'] });
  const out = [];
  for (const [name, w, hgt] of [['tab-land', 1180, 820], ['tab-port', 820, 1180], ['phone', 390, 844], ['desk', 1400, 860]]) {
    const touch = name !== 'desk';
    const ctx = await browser.newContext({ viewport: { width: w, height: hgt }, hasTouch: touch, isMobile: touch, deviceScaleFactor: touch ? 2 : 1 });
    const page = await ctx.newPage(); const errs = [];
    page.on('pageerror', (e) => errs.push(e.message));
    page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text().slice(0, 200)); });
    await page.goto(`http://127.0.0.1:${port}/web/index.html?size=256`);
    await page.waitForFunction(() => window.__tf && window.__tf.ready !== undefined, null, { timeout: 120000 }); if (!(await page.evaluate(() => window.__tf.ready))) { console.log(name, 'BOOT FAIL', await page.evaluate(() => window.__tf.error), errs); } await page.waitForFunction(() => document.title.endsWith('ready'), null, { timeout: 120000 }).catch(() => console.log(name, 'no ready title'));
    await page.waitForTimeout(800);
    const info = await page.evaluate(() => ({
      coarse: matchMedia('(pointer: coarse)').matches,
      ui: document.getElementById('ui').getBoundingClientRect().toJSON(),
      proj: document.getElementById('proj').getBoundingClientRect().toJSON(),
      projClosed: document.getElementById('proj').classList.contains('closed'),
      layersClosed: document.querySelector('[data-sec=layers]').classList.contains('closed'),
      overflowX: document.documentElement.scrollWidth > innerWidth,
    }));
    await page.screenshot({ path: `${SHOTS}/${name}-1.png` });
    const r = { name, ...info, errs };
    if (touch) {
      // tap project title to open it, tap a label for tip
      await page.tap('#proj > h1'); await page.waitForTimeout(200);
      r.projAfterTap = await page.evaluate(() => document.getElementById('proj').classList.contains('closed'));
      await page.tap('label:text-is("amplitude")'); await page.waitForTimeout(200);
      r.tip = await page.evaluate(() => document.getElementById('tip').classList.contains('on') && document.getElementById('tip').textContent.slice(0, 40));
      await page.screenshot({ path: `${SHOTS}/${name}-2.png` });
      // fold bake panel
      await page.tap('[data-sec=bake] > h1'); await page.waitForTimeout(200);
      await page.tap('[data-sec=stats] > h1'); await page.waitForTimeout(200);
      r.statsFold = await page.evaluate(() => [document.querySelector('[data-sec=stats]').classList.contains('closed'), getComputedStyle(document.getElementById('stats')).display]);
      await page.tap('[data-sec=stats] > h1'); await page.waitForTimeout(200);
      r.bakeClosedAfterTap = await page.evaluate(() => document.querySelector('[data-sec=bake]').classList.contains('closed'));
      await page.tap('#proj > h1'); await page.waitForTimeout(200);
      await page.screenshot({ path: `${SHOTS}/${name}-3.png` });
      // tap terrain centre -> places a volume; pinch -> not
      const c = { x: Math.round(w / 2), y: Math.round(hgt * 0.55) };
      const before = await page.evaluate(() => window.__tf.detail?.volumes ?? 0);
      await page.touchscreen.tap(c.x, c.y); await page.waitForTimeout(1500);
      r.tapPlaced = (await page.evaluate(() => window.__tf.detail?.volumes ?? 0)) - before;
      const cdp = await ctx.newCDPSession(page);
      const tp = (pts) => pts.map(([x, y], i) => ({ x, y, id: i }));
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: tp([[c.x - 40, c.y], [c.x + 40, c.y]]) });
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: tp([[c.x - 42, c.y], [c.x + 41, c.y]]) });
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
      await page.waitForTimeout(1200);
      r.pinchPlaced = (await page.evaluate(() => window.__tf.detail?.volumes ?? 0)) - before - r.tapPlaced;
    } else {
      await page.click('#proj > h1'); await page.waitForTimeout(200);
      r.projClosedAfterClick = await page.evaluate(() => document.getElementById('proj').classList.contains('closed'));
      await page.reload(); await page.waitForFunction(() => window.__tf && window.__tf.ready !== undefined, null, { timeout: 120000 }); if (!(await page.evaluate(() => window.__tf.ready))) { console.log(name, 'BOOT FAIL', await page.evaluate(() => window.__tf.error), errs); } await page.waitForFunction(() => document.title.endsWith('ready'), null, { timeout: 120000 }).catch(() => console.log(name, 'no ready title'));
      r.persisted = await page.evaluate(() => document.getElementById('proj').classList.contains('closed'));
      await page.screenshot({ path: `${SHOTS}/${name}-2.png` });
    }
    out.push(r); await ctx.close();
  }
  console.log(JSON.stringify(out, null, 1));
  await browser.close(); server.close();
})().catch((e) => { console.error(e); process.exit(1); });
