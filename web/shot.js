// Ad-hoc bake + screenshot for tuning.
//   NODE_PATH=/tmp/castcheck/node_modules node web/shot.js '{"size":512}' out.png
// Prints window.__tf.stats as JSON. Same server/browser rig as test.js.
const { serve, launch } = require('./rig.js');
(async () => {
  const over = JSON.parse(process.argv[2] || '{}');
  const out = process.argv[3] || '/tmp/tf_shot.png';
  const server = await serve();
  const { browser, page, errs } = await launch();
  await page.goto(`http://127.0.0.1:${server.address().port}/web/index.html?noboot=1`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__tf && window.__tf.ready !== undefined, null, { timeout: 120000 });
  const st = await page.evaluate(async (o) => { await window.__tf.regenerate(o); return { stats: window.__tf.stats, error: window.__tf.error }; }, over);
  await page.waitForTimeout(1500);
  if (over.cam) await page.evaluate(() => 0);
  await page.screenshot({ path: out });
  if (process.env.TOP) {
    const url = await page.evaluate(require('./topdown.js'));
    require('fs').writeFileSync(out.replace(/\.png$/, '_top.png'), Buffer.from(url.split(',')[1], 'base64'));
  }
  if (st.stats) delete st.stats.lastState;
  console.log(JSON.stringify(st, null, 1));
  if (errs.length) console.log('ERRS', errs.join('\n'));
  await browser.close(); server.close();
})().catch((e) => { console.error(e); process.exit(1); });
