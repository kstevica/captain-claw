// Crew on the demo deck, set up off camera for Chapters 23–25: Maya approved by
// the admin for Claude Code, her Claude login (the Anthropic key from
// TUTORIAL_KEY_FILE, saved through the API, never on screen), Claude Code on
// Haiku, and a small project made and filled by real tasks.

const fs = require('fs')
const lib = require('./lib.cjs')

const PROJECT = 'tender-deadlines'

async function waitTask(m, id, ms = 600000) {
  const end = Date.now() + ms
  for (;;) {
    const t = await m('GET', `/fd/crew/tasks/${id}`)
    const k = t.task || t
    if (!['running', 'queued', 'starting'].includes(k.status)) return k
    if (Date.now() > end) throw new Error(`crew task ${id} still ${k.status}`)
    await lib.sleep(5000)
  }
}

/** Maya's Crew, ready to use: approved, logged in, on Haiku. */
async function ready() {
  const key = fs.readFileSync(process.env.TUTORIAL_KEY_FILE, 'utf8').trim()
  const admin = await lib.apiAs('admin')
  const users = await admin('GET', '/fd/admin/users')
  const maya = (Array.isArray(users) ? users : users.users).find((u) => u.email === lib.PEOPLE.maya.email)
  await admin('PUT', `/fd/admin/users/${maya.id}`, { crew: { approved: true, harnesses: ['claude'], max_parallel: 2, terminal: true } })
  const m = await lib.apiAs('maya')
  await m('PUT', '/fd/crew/logins/claude', { secret: key })
  await m('PUT', '/fd/crew/models/claude', { model: 'haiku' })
  return m
}

/** A task, run to the end (and merged when `merge`). */
async function run(m, body, { merge = false } = {}) {
  const t = await m('POST', '/fd/crew/tasks', { harness: 'claude', kind: 'ship', deliver: 'branch', project: PROJECT, ...body })
  const done = await waitTask(m, (t.task || t).id)
  if (merge && done.status === 'ready') await m('POST', `/fd/crew/tasks/${done.id}/merge`, {})
  return done
}

/** The project: the page (merged), and a look-and-report task on it. */
async function project(m) {
  const tasks = await m('GET', '/fd/crew/tasks')
  const list = Array.isArray(tasks) ? tasks : (tasks.tasks || [])
  if (list.some((t) => t.project_name === PROJECT)) return
  await run(m, {
    title: 'Start the tender deadlines page',
    brief: 'Create a tiny static web page, index.html, that lists three upcoming tender deadlines in a table: Aarhus '
      + 'Kommune route planning (2026-11-21), Region Midtjylland fleet study (2026-12-04), Lindqvist Logistics warehouse '
      + 'review (2026-11-28). Dates go through a small formatDate function in app.js that returns them as YYYY-MM-DD. Add '
      + 'a README.md with one paragraph saying what the page is. Plain HTML, CSS and JavaScript, no build step, no dependencies.',
  }, { merge: true })
  await run(m, {
    title: 'Check the page for accessibility problems', kind: 'scout',
    brief: 'Read index.html and app.js and report any accessibility problems (headings, table markup, contrast, '
      + 'language attribute), most important first, each with the fix. Change nothing.',
  })
}

module.exports = { PROJECT, ready, run, project, waitTask }
