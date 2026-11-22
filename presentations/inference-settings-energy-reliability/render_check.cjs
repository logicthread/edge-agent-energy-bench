// Render and inspect added slides using an isolated Chromium-family browser.
// No npm packages: use Chrome DevTools Protocol over the browser's local pipe.
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const {pathToFileURL} = require('node:url');
const out = __dirname;
const root = path.resolve(out, '../..');
const profile = path.join(root, 'work/lfm-slides-browser-profile');
const screenshots = path.join(out, 'previews');
fs.mkdirSync(screenshots, {recursive: true});
const browser = spawn(process.env.SLIDE_BROWSER || 'brave', [
  '--headless', '--disable-gpu', '--no-sandbox', '--no-first-run',
  '--disable-background-networking', '--disable-extensions',
  '--remote-debugging-pipe', `--user-data-dir=${profile}`,
], {stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe']});
const log = fs.createWriteStream(path.join(root, 'work/lfm-slides-browser.log'));
browser.stderr.pipe(log);
let sequence = 0, input = '';
const pending = new Map();
browser.stdio[4].on('data', chunk => {
  input += chunk.toString();
  let at;
  while ((at = input.indexOf('\0')) >= 0) {
    const message = input.slice(0, at); input = input.slice(at + 1);
    if (!message) continue;
    const result = JSON.parse(message);
    if (pending.has(result.id)) {
      const {resolve, reject, timer} = pending.get(result.id);
      pending.delete(result.id); clearTimeout(timer);
      result.error ? reject(Error(JSON.stringify(result.error))) : resolve(result.result);
    }
  }
});
function send(method, params = {}, sessionId) {
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    const timer = setTimeout(() => {pending.delete(id); reject(Error(`Timeout: ${method}`));}, 20000);
    pending.set(id, {resolve, reject, timer});
    browser.stdio[3].write(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}) + '\0');
  });
}
async function main() {
  const {targetId} = await send('Target.createTarget', {url: 'about:blank'});
  const {sessionId} = await send('Target.attachToTarget', {targetId, flatten: true});
  const evaluate = async expression => {
    const result = await send('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true}, sessionId);
    if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  await send('Page.enable', {}, sessionId);
  await send('Emulation.setDeviceMetricsOverride', {width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false}, sessionId);
  await send('Page.navigate', {url: pathToFileURL(path.join(out, 'inference-settings-energy-reliability.html')).href}, sessionId);
  let ready = false;
  for (let i = 0; i < 100; i++) {
    ready = await evaluate('Boolean(window.__present && window.__present.player)');
    if (ready) break;
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  if (!ready) throw Error('Presentation player did not initialize');
  await evaluate('document.fonts.ready.then(() => true)');
  const revisedIds = ['01-title','edge-motivation','edge-effectiveness','02-agent-cost','03-prior-work','05-knobs','06-hypotheses','08-protocol','09-interactions','11-scorecard','12-measurement','13-results','14-decision'];
  const selection = process.argv.includes('--all') ? 'true' : process.argv.includes('--revised') ? `s.id.startsWith("lfm-") || ${JSON.stringify(revisedIds)}.includes(s.id)` : 's.id.startsWith("lfm-")';
  const ids = await evaluate(`JSON.parse(document.getElementById("present-deck").textContent).slides.filter(s=>${selection}).map(s=>s.id)`);
  const results = [];
  for (const id of ids) {
    await evaluate(`(() => {const p=window.__present.player;p.reduced=true;const i=p.order.findIndex(s=>s.id===${JSON.stringify(id)});window.__present.seek({slide:i+1});document.querySelectorAll('.ui').forEach(e=>e.style.visibility='hidden');return true;})()`);
    await evaluate(`Promise.all([...document.images].map(i=>i.decode().catch(()=>{}))).then(()=>true)`);
    await new Promise(resolve => setTimeout(resolve, 750));
    const check = await evaluate(`(() => {const e=window.__present.player.section.querySelector('.p-body');if(!e)return {missing:true};const r=e.getBoundingClientRect();const problems=[...e.querySelectorAll('h2,h3,td,th,p,img,svg,.p-math-display')].map(n=>({tag:n.tagName,text:(n.innerText||n.alt||'').slice(0,100),box:n.getBoundingClientRect().toJSON()})).filter(n=>n.box.right>1880||n.box.bottom>1040||n.box.left<40||n.box.top<30);return {height:r.height,bottom:r.bottom,problems,player:window.__present.state()};})()`);
    const image = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false}, sessionId);
    fs.writeFileSync(path.join(screenshots, id + '.png'), Buffer.from(image.data, 'base64'));
    results.push({id, ...check});
  }
  fs.writeFileSync(path.join(out, 'render-validation.json'), JSON.stringify(results, null, 2) + '\n');
  console.log(JSON.stringify(results.map(r=>({id:r.id,height:r.height,bottom:r.bottom,problems:r.problems})), null, 2));
  if (results.some(r=>r.missing||r.problems.length)) process.exitCode=1;
}
main().catch(error => {console.error(error);process.exitCode=1;}).finally(() => {browser.kill('SIGTERM');log.end();});
