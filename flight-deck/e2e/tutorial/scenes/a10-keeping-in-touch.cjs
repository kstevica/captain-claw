// Admin video · Chapter 10 · Keeping in touch. Beats follow
// docs/tutorial/admin/10-keeping-in-touch/script.md.
//
// Activity is a web page only (the apps leave it out), so this one is filmed in
// the browser layout. Needs the seeded month ending today (shift_history.py) and
// Lena's mail with the members in the demo Google account (google_demo.py
// --activity). Ask for feedback stops short of Send email: the members'
// addresses are made up. setup takes back an earlier take's note for Ingrid.

module.exports = {
  title: 'Keeping in touch',
  as: 'admin',
  settings: { guide: false },

  async setup({ api }) {
    const { users } = await api('GET', '/fd/admin/activity?days=30')
    const ingrid = users.find((u) => u.email === 'ingrid@northwind.example.com')
    for (const c of ingrid.contacts) if (c.kind === 'noted') await api('DELETE', `/fd/admin/activity/contacts/${c.id}`)
    await api('GET', '/fd/admin/activity/mailbox?refresh=true')
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/activity')
    await page.getByText(/^Your Gmail \(/).first().waitFor({ timeout: 60000 })
    await page.getByText('Jonas Berg', { exact: true }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep, type } = lib
    const S = (n) => sleep(n * 1000)
    const tile = (label) => page.getByText(label, { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded")][1]')

    rec.beat(1, 'the tiles'); await S(2.5)
    const tiles = tile('Active this week').locator('xpath=ancestor::*[contains(@class,"grid")][1]')
    await moveTo(page, tiles); await callout(page, tiles, 3200, 8)

    rec.beat(2, 'your gmail')
    const bar = page.getByText(/^Your Gmail \(/).first().locator('xpath=ancestor::*[contains(@class,"rounded")][1]')
    await moveTo(page, bar); await callout(page, bar, 3000, 6)

    rec.beat(3, 'a row and its details')
    const jonasWrote = page.getByText(/^Feedback request · Gmail/).first()
    await moveTo(page, jonasWrote); await callout(page, jonasWrote.locator('xpath=ancestor::div[contains(@class,"space-y-2")][1]'), 2200, 6)
    const details = page.getByRole('button', { name: 'Details for Jonas Berg' })
    await click(page, details)
    const panel = page.getByText('What they did', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded")][1]')
    await panel.waitFor()
    await S(0.8)
    await callout(page, panel, 3200, 6)
    await click(page, details)
    await S(1)

    rec.beat(4, 'quiet: ask for feedback')
    await click(page, tile('Quiet'))
    const ahmed = page.getByText('Ahmed Karimi', { exact: true }).first()
    await ahmed.waitFor()
    await S(1.2)
    const row = page.locator('li', { has: page.getByRole('button', { name: 'Details for Ahmed Karimi' }) }).first()
    await click(page, row.getByRole('button', { name: /^Write$/ }))
    const sheet = page.getByText('Write to Ahmed Karimi', { exact: true }).first()
    await sheet.waitFor()
    await S(1)
    await click(page, page.getByRole('radio', { name: 'Ask for feedback' }))
    const subject = page.getByText('Subject', { exact: true }).last().locator('xpath=following::input[1]')
    await subject.waitFor()
    // The feedback draft replaces the blank message's: wait for its subject.
    await page.waitForFunction(() => [...document.querySelectorAll('input')].some((i) => /working for you/i.test(i.value)), null, { timeout: 15000 })
    await S(1.2)
    const from = page.getByText('Send from', { exact: true }).last().locator('xpath=ancestor::*[2]')
    await moveTo(page, from); await callout(page, from, 2000, 6)
    const message = page.getByText('Message', { exact: true }).last().locator('xpath=following::textarea[1]')
    await moveTo(page, message); await callout(page, subject.locator('xpath=ancestor::*[3]'), 2600, 6)
    const send = page.getByRole('button', { name: /^Send email$/ })
    await moveTo(page, send); await callout(page, send, 1600, 6)
    await click(page, page.getByRole('button', { name: /^Cancel$/ }).last())
    await S(1)

    rec.beat(5, 'never started: mark as written')
    await click(page, tile('Never started'))
    const ingrid = page.locator('li', { has: page.getByRole('button', { name: 'Details for Ingrid Holm' }) }).first()
    await ingrid.waitFor()
    await S(1.2)
    await click(page, ingrid.getByRole('button', { name: /^Mark as written$/ }))
    await page.getByText('Mark as written to Ingrid Holm', { exact: true }).first().waitFor()
    await S(1)
    await click(page, page.getByRole('button', { name: 'Phone call', exact: true }))
    await click(page, page.getByPlaceholder('Asked how the tender radar is going'))
    await type(page, 'Helped her sign in for the first time')
    await S(0.6)
    await click(page, page.getByRole('button', { name: /^Mark as written$/ }).last())
    const noted = ingrid.getByText(/^You wrote/).first()
    await noted.waitFor({ timeout: 15000 })
    await S(0.8)
    await moveTo(page, noted); await callout(page, noted.locator('xpath=ancestor::div[contains(@class,"space-y-2")][1]'), 2600, 6)

    rec.beat(6, 'recap')
    await moveTo(page, [1100, 500])
    await S(4)
  },
}
