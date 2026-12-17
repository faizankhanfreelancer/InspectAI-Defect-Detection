import assert from 'node:assert/strict'
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout as delay } from 'node:timers/promises'

const root = fileURLToPath(new URL('../', import.meta.url))
const browser = [
  process.env.INSPECTAI_BROWSER,
  join(process.env.ProgramFiles || 'C:/Program Files', 'Google/Chrome/Application/chrome.exe'),
  join(process.env['ProgramFiles(x86)'] || 'C:/Program Files (x86)', 'Microsoft/Edge/Application/msedge.exe'),
].find(path => path && existsSync(path))
assert(browser, 'Set INSPECTAI_BROWSER to a Chromium browser executable.')
const base = process.env.INSPECTAI_BROWSER_URL || 'http://127.0.0.1:8001'
mkdirSync(join(root, '.runtime'), { recursive: true })
const workspace = mkdtempSync(join(root, '.runtime', 'browser-test-'))
const fixture = join(workspace, 'browser-smoke.png')
const invalid = join(workspace, 'corrupted.png')
const animation = join(workspace, 'animated-surface.gif')
writeFileSync(invalid, 'broken PNG')
const fixtureRun = spawnSync(join(root, '.venv/Scripts/python.exe'), [
  '-c',
  'import cv2,numpy as np,sys; from PIL import Image; y,x=np.mgrid[:640,:480]; p=(80+(x+2*y)%115).astype("uint8"); p[64:68,100:350]=23; assert cv2.imwrite(sys.argv[1],p); a=Image.fromarray(p[:45,:75]); a.save(sys.argv[2],save_all=True,append_images=[Image.new("L",a.size,230)])',
  fixture, animation,
], { stdio: 'inherit', windowsHide: true })
assert.equal(fixtureRun.status, 0, 'Fixture generation failed.')

const child = spawn(browser, [
  '--headless=new', '--window-size=1440,1000', '--disable-background-networking', '--no-first-run',
  '--disable-default-apps', '--remote-debugging-port=0', '--user-data-dir=' + workspace, 'about:blank',
], { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] })
let browserLog = ''
child.stderr.on('data', chunk => { browserLog = (browserLog + chunk).slice(-4000) })

let socket
const pending = new Map()
const pageErrors = []
let id = 0

async function until(check, description, timeout = 35_000) {
  const expires = Date.now() + timeout
  while (Date.now() < expires) {
    const result = await check()
    if (result) return result
    await delay(150)
  }
  throw new Error('Timed out waiting for ' + description)
}

function cdp(method, params = {}) {
  return new Promise((resolve, reject) => {
    const request = ++id
    const timeout = setTimeout(() => {
      pending.delete(request)
      reject(new Error('Chromium did not respond to ' + method + '.'))
    }, 15_000)
    pending.set(request, {
      resolve(value) { clearTimeout(timeout); resolve(value) },
      reject(error) { clearTimeout(timeout); reject(error) },
    })
    socket.send(JSON.stringify({ id: request, method, params }))
  })
}

async function evaluate(expression) {
  const response = await cdp('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })
  assert(!response.exceptionDetails, JSON.stringify(response.exceptionDetails))
  return response.result.value
}

const heading = value => until(
  () => evaluate('document.querySelector("main h1")?.textContent === ' + JSON.stringify(value)),
  value,
)
const contains = value => until(
  () => evaluate('document.body.innerText.includes(' + JSON.stringify(value) + ')'),
  value,
)
const button = label => evaluate(
  'Array.from(document.querySelectorAll("button")).find(b => b.textContent.trim() === ' + JSON.stringify(label) + ')?.click()',
)
const navigate = route => evaluate('location.hash = ' + JSON.stringify('#/' + route))

async function upload(path) {
  const { root: document } = await cdp('DOM.getDocument')
  const { nodeId } = await cdp('DOM.querySelector', { nodeId: document.nodeId, selector: 'input[type=file]' })
  assert(nodeId, 'File input is missing')
  await cdp('DOM.setFileInputFiles', { nodeId, files: [path] })
}

async function capture(name) {
  const { data } = await cdp('Page.captureScreenshot', { format: 'png' })
  const path = join(workspace, name)
  writeFileSync(path, Buffer.from(data, 'base64'))
  console.log('Screenshot: ' + path)
}

try {
  const port = await until(() => {
    const discovery = join(workspace, 'DevToolsActivePort')
    if (existsSync(discovery)) return readFileSync(discovery, 'utf8').split(/\r?\n/)[0]
  }, 'Chromium debugging port')
  const targets = await fetch('http://127.0.0.1:' + port + '/json/list').then(response => response.json())
  socket = new WebSocket(targets.find(target => target.type === 'page').webSocketDebuggerUrl)
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true })
    socket.addEventListener('error', reject, { once: true })
  })
  socket.addEventListener('message', event => {
    const message = JSON.parse(event.data)
    if (pending.has(message.id)) {
      const task = pending.get(message.id)
      pending.delete(message.id)
      if (message.error) task.reject(new Error(JSON.stringify(message.error)))
      else task.resolve(message.result)
    }
    if (message.method === 'Runtime.exceptionThrown') pageErrors.push(message.params.exceptionDetails)
  })
  socket.addEventListener('close', () => {
    for (const task of pending.values()) task.reject(new Error('Chromium debugging connection closed.'))
    pending.clear()
  })
  await cdp('Runtime.enable')
  await cdp('Page.navigate', { url: base + '/' })
  await heading('Inspection overview')
  await contains('Model ready')
  await capture('dashboard.png')
  await navigate('inspect')
  await heading('Surface inspection')
  await upload(invalid)
  await contains('Unsupported or corrupted image')
  await upload(fixture)
  await contains('480 × 640 px')
  await contains('Experimental adaptive inference')
  await until(() => evaluate('Array.from(document.querySelectorAll("button")).some(b => b.textContent.trim() === "Run inspection" && !b.disabled)'), 'inspection enabled')
  await button('Run inspection')
  await contains('patches processed')
  await contains('Probability maps (.npy)')
  await until(() => evaluate('Array.from(document.querySelectorAll(".image-comparison img")).every(i => i.complete && i.naturalWidth === 480 && i.naturalHeight === 640)'), 'prediction images')
  await evaluate('const zoom = document.querySelector(".viewer-controls select"); zoom.value = "2"; zoom.dispatchEvent(new Event("change", {bubbles: true}))')
  assert(await evaluate('document.querySelector(".image-scroll").scrollWidth >= 960'), 'Original-resolution zoom is missing')
  assert(await evaluate('document.querySelector(".image-scroll").scrollHeight >= 1280'), 'Vertical panning area is missing')
  assert(await evaluate('(async () => { const url = document.querySelector("a[aria-label=\\"Download Class 1 mask\\"]").href; const bitmap = await createImageBitmap(await (await fetch(url)).blob()); return bitmap.width === 480 && bitmap.height === 640; })()'), 'Original-size downloaded mask is missing')
  const mapUrl = await evaluate('Array.from(document.querySelectorAll("a")).find(a => a.textContent.includes("Probability maps")).href')
  const probability = await fetch(mapUrl)
  assert.equal(probability.status, 200)
  const header = new Uint8Array(await probability.arrayBuffer())
  assert.equal(Buffer.from(header.slice(1, 6)).toString(), 'NUMPY')
  await capture('inspection.png')
  await navigate('history')
  await heading('Inspection history')
  await contains('browser-smoke.png')
  await evaluate('document.querySelector("a[href^=\\"#/history/\\"]").click()')
  await heading('Saved inspection')
  await contains('Probability maps (.npy)')
  await navigate('compare')
  await heading('Model comparison')
  await upload(animation)
  await contains('Only the first frame or page is inspected.')
  await button('Compare models')
  await contains('Prediction summary')
  await contains('Original C')
  await navigate('lab')
  await heading('Illumination lab')
  await upload(animation)
  await contains('Only the first frame or page is inspected.')
  await button('Run lighting comparison')
  await contains('Condition results')
  await contains('Synthetic glare input')
  for (const [route, name] of [['compare', 'Model comparison'], ['lab', 'Illumination lab'], ['models', 'Model information'], ['research', 'Research analytics']]) {
    await navigate(route)
    await heading(name)
  }
  await contains('55.6462%')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await cdp('Page.navigate', { url: base + '/?viewport=mobile#/dashboard' })
  await heading('Inspection overview')
  await contains('animated-surface.gif')
  try {
    await until(() => evaluate('document.documentElement.scrollWidth <= 390'), 'mobile content to fit the viewport', 5000)
  } catch (error) {
    await capture('mobile-overflow.png')
    console.error(await evaluate('JSON.stringify({width: document.documentElement.scrollWidth, viewport: innerWidth, elements: Array.from(document.querySelectorAll("body *")).filter(el => el.getBoundingClientRect().right > 395 && !el.closest(".table-scroll")).slice(0, 20).map(el => [el.nodeName, String(el.className), Math.round(el.getBoundingClientRect().right)])})'))
    throw error
  }
  await evaluate('document.querySelector("[aria-label=\\"Open navigation\\"]").click()')
  assert(await evaluate('document.querySelector(".app-shell").classList.contains("mobile-open")'))
  await evaluate('document.querySelector(".sidebar a[href=\\"#/research\\"]").click()')
  await heading('Research analytics')
  assert.equal(pageErrors.length, 0, JSON.stringify(pageErrors))
  console.log('Chromium smoke passed: corrupt upload, portrait prediction, progress, original-size downloads, zoom, animated first-frame comparison, glare, history, and mobile navigation.')
} catch (error) {
  if (browserLog) console.error(browserLog)
  throw error
} finally {
  socket?.close()
  child.kill()
}
