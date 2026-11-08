// Admin video · Chapter 16 · The audit register. Beats follow
// docs/tutorial/admin/16-audit/script.md. Setup fills the register off camera:
// Maya's agents and one of Jonas's (on the scripted model) do three small jobs
// with tools (replies/a16-audit.json), so it lists two people, several tools and
// a call that failed (the Lindqvist outline isn't there to read).

const lib = require('../lib.cjs')

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const MODEL_URL = 'http://127.0.0.1:26990/v1'
const JOBS = [
  ['maya', 'Research Assistant', 'Note the three biggest e-bike subscription providers for the pricing review.'],
  ['maya', 'Proposal Writer', 'Check the Lindqvist outline and list what is missing.'],
  ['jonas', 'Bid Checker', 'Keep the tender deadlines in a table.'],
]

async function waitIdle(page, ms = 120000) {
  const end = Date.now() + ms
  await lib.sleep(2000)
  while (Date.now() < end) {
    if (!(await page.locator('text=/^(Thinking|Working|Waking up)/').count())) return
    await lib.sleep(500)
  }
}

async function runJobs() {
  for (const who of ['maya', 'jonas']) {
    const { browser, page } = await lib.open()
    try {
      await lib.signIn(page, who)
      await page.getByRole('button', { name: 'New agent' }).first().waitFor()
      for (const [person, agent, prompt] of JOBS.filter((j) => j[0] === who)) {
        void person
        const row = page.locator(`button[title="Chat with ${agent}"]`).first()
        const end = Date.now() + 180000
        while (!(await row.isEnabled().catch(() => false))) {
          if (Date.now() > end) throw new Error(agent + ' never became ready')
          await lib.sleep(1000)
        }
        await row.click()
        const box = page.locator(CHAT_INPUT).first()
        await box.waitFor()
        await box.fill(prompt)
        await box.press('Enter')
        await waitIdle(page)
        console.log('   job done:', agent)
      }
    } finally {
      await browser.close()
    }
  }
}

module.exports = {
  title: 'The audit register',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    const summary = await api('GET', '/fd/tool-audit/summary').catch(() => ({ total: 0 }))
    if ((summary.total || 0) >= 5) return
    const jonas = await lib.apiAs('jonas')
    await lib.settings(jonas, { guide: false })
    const procs = await jonas('GET', '/fd/processes')
    const list = Array.isArray(procs) ? procs : (procs.processes || [])
    if (!list.some((p) => p.name === 'Bid Checker')) {
      await jonas('POST', '/fd/spawn-process', {
        name: 'Bid Checker', description: 'Checks tender answers against the brief',
        provider: 'openai', model: 'demo-model', base_url: MODEL_URL, provider_api_key: 'sk-demo-local', max_context: 160000,
      })
    }
    await runJobs()
    await lib.sleep(5000)  // the agents report their calls to the deck
  },

  async before({ page }) {
    await page.goto(lib.BASE + '/console/audit')
    await page.getByText('Integrity', { exact: true }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(1, 'audit'); await S(3)

    rec.beat(2, 'integrity')
    const integrity = page.getByText('Integrity', { exact: true }).first()
    await moveTo(page, integrity); await callout(page, integrity.locator('xpath=ancestor::*[3]'), 2000, 6)
    await click(page, page.getByRole('button', { name: /^Check now/ }).first())
    await S(3)

    rec.beat(3, 'the tool calls')
    const calls = page.getByText('Tool calls', { exact: true }).first()
    await calls.scrollIntoViewIfNeeded()
    await moveTo(page, calls); await callout(page, calls.locator('xpath=ancestor::*[3]'), 2600, 6)
    const person = page.getByLabel('Person', { exact: true }).first()
    await moveTo(page, person)
    await person.selectOption({ label: 'Jonas Berg' })
    await S(2.5)
    await person.selectOption({ label: 'Everyone' })
    await S(1.2)
    const outcome = page.getByLabel('Outcome', { exact: true }).first()
    await moveTo(page, outcome)
    await outcome.selectOption({ label: 'Failed' })
    await S(2.5)
    await outcome.selectOption({ index: 0 })
    await S(1.2)
    const exp = page.getByRole('button', { name: 'Export these calls' }).first()
    await click(page, exp)
    const csv = page.getByRole('button', { name: 'CSV (spreadsheet)' }).first()
    await csv.waitFor()
    await moveTo(page, csv); await callout(page, csv, 1600, 6)
    await click(page, exp)  // closes the menu without downloading
    await S(0.8)

    rec.beat(4, 'retention and history')
    const keep = page.getByText('Keep tool calls for', { exact: true }).first()
    await keep.scrollIntoViewIfNeeded()
    await moveTo(page, keep); await callout(page, keep.locator('xpath=ancestor::*[3]'), 2000, 6)
    const history = page.getByText('Register history', { exact: true }).first()
    await history.scrollIntoViewIfNeeded()
    await moveTo(page, history); await callout(page, history.locator('xpath=ancestor::*[3]'), 2000, 6)

    rec.beat(5, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
