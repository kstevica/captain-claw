// Records tutorial scenes against the running demo deck (run.sh starts it).
//
//   node record.cjs 03            # one scene
//   node record.cjs 02,03         # several
//
// Each scene is scenes/NN-*.cjs: { title, form?, theme?, setup(api), run(ctx) }.
// Output: .out/NN-slug/clip.mp4, beats.json (when each script beat starts),
// shots/*.png (stills at the beats that ask for one).

const fs = require('fs')
const path = require('path')
const lib = require('./lib.cjs')

const ids = (process.argv[2] || '').split(',').map((s) => s.trim()).filter(Boolean)
if (!ids.length) { console.error('usage: node record.cjs NN[,NN]'); process.exit(2) }

const SCENES = path.join(__dirname, 'scenes')
const OUT = path.join(__dirname, '.out')

;(async () => {
  for (const id of ids) {
    const file = fs.readdirSync(SCENES).find((f) => f.startsWith(id.padStart(2, '0') + '-') && f.endsWith('.cjs'))
    if (!file) throw new Error(`no scene ${id} in scenes/`)
    const scene = require(path.join(SCENES, file))
    const slug = file.replace(/\.cjs$/, '')
    const form = scene.form || 'wide'
    const theme = scene.theme || 'dark'
    console.log(`── ${slug}: ${scene.title} (${form}, ${theme})`)
    // A scene that starts signed out (Chapter 2) may run before Maya exists.
    // Who the scene is filmed as: Maya, or `as: 'admin'` (Lena, the admin video).
    const who = scene.as || 'maya'
    const api = scene.signedIn === false ? null : await lib.apiAs(who)
    if (api) await lib.settings(api, { theme, ...(scene.settings || {}) })
    if (scene.setup) await scene.setup({ api, lib })
    const { browser, page } = await lib.open({ form, theme })
    try {
      if (scene.signedIn !== false) await lib.signIn(page, who, { app: !!scene.app })
      if (scene.before) await scene.before({ page, api, lib })
      const size = form === 'phone' || form === 'android' ? { width: 1170, height: 2532 } : { width: 1920, height: 1080 }
      const rec = await lib.record(page, path.join(OUT, slug), size)
      await scene.run({ page, api, rec, lib })
      const out = await rec.stop('clip')
      console.log('   →', path.relative(process.cwd(), out))
    } catch (e) {
      await page.screenshot({ path: path.join(OUT, slug + '-failed.png') }).catch(() => {})
      throw e
    } finally {
      await browser.close()
    }
  }
})().catch((e) => { console.error(e); process.exit(1) })
