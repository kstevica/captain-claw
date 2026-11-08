// The Tender Writer of Chapters 9 and 10, made and set up off camera for the
// scenes that build on it. It runs on the team's real model (TUTORIAL_KEY_FILE).
//
//   ensure(api)                  → creates it if missing; when it was made (0: it was there)
//   ready(page, lib, madeAt)     → its chat open, the agent settled
//   giveDocuments(page, lib, api) → Chapter 9's documents read and applied, unless it has them

const path = require('path')
const { execFileSync } = require('child_process')

const HERE = __dirname
const REPO = path.join(HERE, '..', '..', '..')
const DOCS = path.join(HERE, '.run', 'docs')
const NAME = 'Tender Writer'
const SLUG = 'tender-writer'
const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const FILES = ['Northwind writing guide.docx', 'Northwind day rates 2026.xlsx', 'Tender process.pdf']
// A new agent makes its own first model call ("first waking") about 2½ minutes
// in. A read sent alongside it has hung for the whole 300-second timeout: read
// after it, and once more if it fails.
const SETTLE_MS = 210000

async function ensure(api) {
  const procs = await api('GET', '/fd/processes')
  const list = Array.isArray(procs) ? procs : (procs.processes || [])
  if (list.some((p) => p.name === NAME)) return 0
  await api('POST', '/fd/spawn-process', {
    name: NAME, description: 'Tender responses in the Northwind style', archetype: 'rfp-responder',
    botport_enabled: false, web_enabled: true, web_port: 0,
  })
  return Date.now()
}

async function ready(page, lib, madeAt) {
  await page.getByRole('button', { name: 'New agent' }).first().waitFor()
  const row = page.locator(`button[title="Chat with ${NAME}"]`).first()
  const end = Date.now() + 180000
  while (!(await row.isEnabled().catch(() => false))) {
    if (Date.now() > end) throw new Error(NAME + ' never became ready')
    await lib.sleep(1000)
  }
  await row.click()
  await page.locator(CHAT_INPUT).first().waitFor()
  if (madeAt) await lib.sleep(Math.max(8000, SETTLE_MS - (Date.now() - madeAt)))
}

async function giveDocuments(page, lib, api) {
  const known = await api('GET', `/fd/agent-knowledge/${SLUG}`).catch(() => null)
  if (known && (known.documents || []).length) return
  execFileSync('uv', ['run', 'python', path.join(HERE, 'make_docs.py'), DOCS], { cwd: REPO, stdio: 'inherit' })
  const row = page.locator(`button[title="Chat with ${NAME}"]`).first()
  await row.hover()
  await lib.sleep(500)
  await page.getByRole('button', { name: `More for ${NAME}` }).click()
  await lib.sleep(800)
  await page.getByRole('menuitem', { name: /^Onboarding/ }).or(page.getByRole('button', { name: /^Onboarding/ })).first().click()
  await page.getByRole('button', { name: 'Add documents' }).click()
  await lib.sleep(2000)
  await page.locator('input[type=file]').last().setInputFiles(FILES.map((f) => path.join(DOCS, f)))
  await page.getByText(FILES[2]).first().waitFor()
  await lib.sleep(2000)
  await page.locator('#setup-instructions').fill('Write in British English. Never promise a start date.')
  // Watched, the review opens in the dialog when the read is done.
  const apply = page.getByRole('button', { name: new RegExp('^Apply to ' + NAME) })
  const failed = page.getByText(/^Couldn't read the material/)
  for (let tries = 1; ; tries++) {
    await page.getByRole('button', { name: /^Read 3 documents/ }).click()
    await apply.or(failed).first().waitFor({ timeout: 400000 })
    if (await apply.isVisible()) break
    if (tries >= 2) throw new Error('the read failed twice: ' + (await failed.textContent()))
    console.log('   the read failed; reading again')
    await lib.sleep(3000)
  }
  await apply.click()
  await page.getByText(/now works your way/).first().waitFor({ timeout: 60000 })
  await page.getByRole('button', { name: /^Done$/ }).last().click()
  await lib.sleep(1500)
}

module.exports = { NAME, SLUG, CHAT_INPUT, ensure, ready, giveDocuments }
