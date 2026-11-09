// Helpers for the tutorial scenes: a visible cursor, human-speed moves and
// typing, callouts, beats (timestamps for the edit) and a sharp screen
// recording. Playwright isn't a Flight Deck dependency: set PLAYWRIGHT_MODULE
// (see README.md).
//
// The recording is a CDP screencast (JPEG frames at quality 92, written as they
// arrive) turned into an H.264 MP4 by ffmpeg at 30 fps. Playwright's own
// recordVideo is VP8 at 1 Mbit/s, which smears small text, and text is most of
// what a tutorial shows.

const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright')
const { execFileSync } = require('child_process')
const fs = require('fs')
const path = require('path')

const BASE = process.env.BASE || 'http://127.0.0.1:25291'
const FFMPEG = process.env.FFMPEG || 'ffmpeg'
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

// The demo deck's people. Passwords are the deck's own test fixtures (run.sh).
const PEOPLE = {
  maya: { email: 'maya@northwind.example.com', password: 'northwind-demo-2026', name: 'Maya Novak' },
  // The deck's admin: Northwind's operations lead (the admin video's presenter).
  admin: { email: 'lena@northwind.example.com', password: 'northwind-demo-2026', name: 'Lena Park' },
  // Maya's colleague, made by the scenes that need a second member (Chapter 12).
  jonas: { email: 'jonas@northwind.example.com', password: 'northwind-demo-2026', name: 'Jonas Berg' },
}

// ── The deck's API (for a scene's setup, never on camera) ──────────────────

async function apiAs(who) {
  const p = PEOPLE[who]
  const r = await fetch(BASE + '/fd/auth/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email: p.email, password: p.password }),
  })
  if (!r.ok) throw new Error(`login ${who}: HTTP ${r.status}`)
  const token = (await r.json()).access_token
  return async (method, url, body) => {
    const res = await fetch(BASE + url, {
      method, body: body === undefined ? undefined : JSON.stringify(body),
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
    })
    if (!res.ok) throw new Error(`${method} ${url}: HTTP ${res.status} ${await res.text()}`)
    const text = await res.text()
    return text ? JSON.parse(text) : null
  }
}

/** Per-user settings a scene starts from: theme, panels, whether the guide opens. */
async function settings(api, { theme = 'dark', guide = false, queue = false, extra = {} } = {}) {
  await api('PUT', '/fd/settings', { settings: {
    'fd:theme': theme,
    'fd:simple-left-open': 'true', 'fd:simple-right-open': 'true', 'fd:simple-queue-open': String(queue),
    'fd:onboarding': JSON.stringify({ completed: { desktop: false, forge: false, council: false, kiosk: !guide }, dismissedHints: [] }),
    ...extra,
  } })
}

// ── The browser ────────────────────────────────────────────────────────────

// A cursor drawn into the page (headless screen captures have none), with a
// ripple on each press. pointer-events: none, so it never takes a click.
const CURSOR = `
(() => {
  // The top page only: a file viewer's iframe would draw a second, stuck cursor.
  if (window.top !== window || window.__tutorialCursor) return; window.__tutorialCursor = true
  const css = document.createElement('style')
  css.textContent = \`
    #tc-cursor{position:fixed;left:0;top:0;width:26px;height:26px;z-index:2147483647;pointer-events:none;
      transform:translate(-3px,-2px);transition:transform 40ms linear;filter:drop-shadow(0 1px 2px rgba(0,0,0,.45))}
    .tc-ripple{position:fixed;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;z-index:2147483646;
      pointer-events:none;border:3px solid rgba(139,92,246,.95);animation:tc-r .55s ease-out forwards}
    @keyframes tc-r{from{transform:scale(.3);opacity:1}to{transform:scale(1.5);opacity:0}}
    .tc-callout{position:fixed;z-index:2147483645;pointer-events:none;border-radius:12px;
      box-shadow:0 0 0 3px rgba(139,92,246,.95),0 0 0 9999px rgba(0,0,0,.35);transition:opacity .25s}\`
  const add = () => {
    document.head.appendChild(css)
    const c = document.createElement('div'); c.id = 'tc-cursor'
    c.innerHTML = '<svg viewBox="0 0 24 24" width="26" height="26"><path d="M4 2l15 10.5-6.6 1.2 3.9 7.6-2.7 1.3-3.8-7.7L4 19.5z" fill="#fff" stroke="#111" stroke-width="1.3" stroke-linejoin="round"/></svg>'
    document.body.appendChild(c)
    window.addEventListener('mousemove', (e) => { c.style.transform = 'translate(' + (e.clientX - 3) + 'px,' + (e.clientY - 2) + 'px)' }, true)
    window.addEventListener('mousedown', (e) => {
      const r = document.createElement('div'); r.className = 'tc-ripple'
      r.style.left = e.clientX + 'px'; r.style.top = e.clientY + 'px'
      document.body.appendChild(r); setTimeout(() => r.remove(), 700)
    }, true)
  }
  if (document.body) add(); else document.addEventListener('DOMContentLoaded', add)
})()`

const FORMS = {
  wide: { viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 },
  phone: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true },
  // The Captain Android app: the phone, with the token its WebView adds to the user
  // agent (services/desktopShell.ts), so the deck shows what the app shows.
  android: {
    viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true,
    userAgent: 'Mozilla/5.0 (Linux; Android 15; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Mobile Safari/537.36 CaptainClawHUD/0.8.11',
  },
}

async function open({ form = 'wide', theme = 'dark' } = {}) {
  const browser = await chromium.launch()
  const context = await browser.newContext({ ...FORMS[form], colorScheme: theme, locale: 'en-GB', timezoneId: 'Europe/Berlin' })
  await context.addInitScript(CURSOR)
  const page = await context.newPage()
  page.setDefaultTimeout(20000)
  return { browser, context, page, form }
}

// `app`: the tab acts as the desktop app (?app=desktop, services/desktopShell.ts):
// the Admin console and the user view, nothing else — admin kiosk mode.
async function signIn(page, who = 'maya', { app = false } = {}) {
  const p = PEOPLE[who]
  await page.goto(BASE + (app ? '/?app=desktop' : '/'))
  await page.fill('input[type=email]', p.email)
  await page.fill('input[type=password]', p.password)
  await page.click('button[type=submit]')
  await page.waitForLoadState('networkidle').catch(() => {})
}

// ── On camera ──────────────────────────────────────────────────────────────

let mouse = { x: 960, y: 540 }

/** Glide the cursor to an element (or a point) at a believable speed. */
async function moveTo(page, target, { offset = [0, 0], speed = 1.6 } = {}) {
  let x, y
  if (Array.isArray(target)) [x, y] = target
  else {
    const loc = typeof target === 'string' ? page.locator(target).first() : target
    await loc.scrollIntoViewIfNeeded()
    const b = await loc.boundingBox()
    if (!b) throw new Error('moveTo: no box for ' + target)
    x = b.x + b.width / 2 + offset[0]; y = b.y + b.height / 2 + offset[1]
  }
  const dist = Math.hypot(x - mouse.x, y - mouse.y)
  const steps = Math.max(8, Math.round(dist / (12 * speed)))
  await page.mouse.move(x, y, { steps })
  mouse = { x, y }
  await sleep(120)
}

async function click(page, target, opts = {}) {
  await moveTo(page, target, opts)
  await sleep(opts.hover ?? 180)
  await page.mouse.down(); await sleep(70); await page.mouse.up()
  await sleep(opts.after ?? 350)
}

/** Type like a person: about 14 characters a second, a little uneven. */
async function type(page, text, { cps = 14 } = {}) {
  for (const ch of text) {
    await page.keyboard.type(ch)
    await sleep(1000 / cps * (0.6 + Math.random() * 0.8))
  }
}

/** Draw attention to an element (or a box {x, y, width, height}): dim the rest and ring it, for `ms`. */
async function callout(page, target, ms = 1800, pad = 8) {
  const isBox = target && typeof target.x === 'number' && typeof target.width === 'number'
  const loc = isBox ? null : typeof target === 'string' ? page.locator(target).first() : target
  const b = isBox ? target : await loc.boundingBox()
  if (!b) return
  await page.evaluate(({ b, pad }) => {
    const d = document.createElement('div'); d.className = 'tc-callout'; d.id = 'tc-callout'
    Object.assign(d.style, { left: b.x - pad + 'px', top: b.y - pad + 'px', width: b.width + pad * 2 + 'px', height: b.height + pad * 2 + 'px' })
    document.body.appendChild(d)
  }, { b, pad })
  await sleep(ms)
  await page.evaluate(() => document.getElementById('tc-callout')?.remove())
}

// ── Recording ──────────────────────────────────────────────────────────────

/** Start a screen recording of `page` into `dir`; returns {beat, still, stop}. */
async function record(page, dir, { width = 1920, height = 1080 } = {}) {
  fs.rmSync(dir, { recursive: true, force: true })
  const framesDir = path.join(dir, 'frames')
  fs.mkdirSync(framesDir, { recursive: true }); fs.mkdirSync(path.join(dir, 'shots'), { recursive: true })
  const cdp = await page.context().newCDPSession(page)
  const frames = []
  let t0 = 0
  let stopped = false  // a frame can still arrive after stop() cleared the folder
  cdp.on('Page.screencastFrame', async ({ data, sessionId }) => {
    if (stopped) return
    const now = Date.now() / 1000
    if (!t0) t0 = now
    const file = path.join(framesDir, `f${String(frames.length).padStart(6, '0')}.jpg`)
    try { fs.writeFileSync(file, Buffer.from(data, 'base64')) } catch { return }
    frames.push({ file, t: now })
    cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {})
  })
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: width, maxHeight: height, everyNthFrame: 1 })
  // A first frame even if nothing moves.
  await page.mouse.move(mouse.x + 1, mouse.y); await page.mouse.move(mouse.x, mouse.y)
  const beats = []
  const since = () => (t0 ? Date.now() / 1000 - t0 : 0)
  return {
    dir,
    /** Mark where a script beat starts (seconds into the clip), for the narration timing. */
    beat(id, note = '') { beats.push({ id, at: +since().toFixed(2), note }) },
    async still(name) { await page.screenshot({ path: path.join(dir, 'shots', name + '.png') }) },
    async stop(name = 'clip') {
      await sleep(600)
      await cdp.send('Page.stopScreencast').catch(() => {})
      stopped = true
      const end = Date.now() / 1000
      if (!frames.length) throw new Error('no frames recorded')
      const list = frames.map((f, i) => {
        const next = i + 1 < frames.length ? frames[i + 1].t : end
        return `file '${f.file}'\nduration ${Math.max(0.001, next - f.t).toFixed(3)}`
      }).join('\n') + `\nfile '${frames[frames.length - 1].file}'\n`
      const listFile = path.join(dir, 'frames.txt')
      fs.writeFileSync(listFile, list)
      const out = path.join(dir, name + '.mp4')
      execFileSync(FFMPEG, ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', listFile,
        '-vf', `fps=30,scale=${width}:${height}:flags=lanczos,format=yuv420p`,
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-movflags', '+faststart', out])
      fs.writeFileSync(path.join(dir, 'beats.json'), JSON.stringify({ length: +(end - t0).toFixed(2), beats }, null, 2))
      if (!process.env.KEEP_FRAMES) fs.rmSync(framesDir, { recursive: true, force: true })
      fs.rmSync(listFile, { force: true })
      return out
    },
  }
}

module.exports = { BASE, PEOPLE, sleep, apiAs, settings, open, signIn, moveTo, click, type, callout, record }
