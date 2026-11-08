// What Maya's agents already did before any scene: these prompts go through
// the kiosk like Maya's own (unrecorded), and replies/00-seed.json answers
// them, so each chapter opens on a deck that has been in use.

const { apiAs, settings, open, signIn, sleep } = require('./lib.cjs')

const SEED = [
  ['Research Assistant', 'Compare the three main e-bike subscription services in Germany for our pricing review: price, minimum term and what\'s included. A table, then your recommendation.'],
  ['Inbox Assistant', 'Every morning, summarize what came in overnight and draft replies to anything urgent.'],
]

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'

async function waitIdle(page, ms = 90000) {
  // The working line ("Thinking…", "Working…") goes when the turn ends.
  const end = Date.now() + ms
  await sleep(1500)
  while (Date.now() < end) {
    const busy = await page.locator('text=/^(Thinking|Working|Waking up)/').count()
    if (!busy) return
    await sleep(500)
  }
  throw new Error('agent still busy after ' + ms + ' ms')
}

;(async () => {
  const api = await apiAs('maya')
  await settings(api, { guide: false })
  const { browser, page } = await open()
  try {
    await signIn(page)
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    // The guide opens on a first visit unless the settings already opted out.
    if (await page.getByText('Getting started').first().isVisible().catch(() => false)) await page.keyboard.press('Escape')
    for (const [agent, prompt] of SEED) {
      // On the real model for Chapter 17 (run.sh): not given a scripted past.
      if (process.env.REAL_INBOX && agent === 'Inbox Assistant') continue
      // A row stays disabled until its agent answers its first probe.
      const row = page.locator(`button[title="Chat with ${agent}"]`).first()
      const end = Date.now() + 120000
      while (!(await row.isEnabled().catch(() => false))) {
        if (Date.now() > end) throw new Error(agent + ' never became ready')
        await sleep(1000)
      }
      await row.click()
      const box = page.locator(CHAT_INPUT).first()
      await box.waitFor()
      await box.fill(prompt)
      await box.press('Enter')
      await waitIdle(page)
      console.log('seeded', agent)
    }
  } finally {
    await browser.close()
  }
})().catch((e) => { console.error(e); process.exit(1) })
