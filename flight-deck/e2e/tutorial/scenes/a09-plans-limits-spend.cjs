// Admin video · Chapter 9 · Plans, limits and spend. Beats follow
// docs/tutorial/admin/09-plans-limits-spend/script.md.
//
// On the admin deck after Chapter 16, with the seeded month ending today
// (shift_history.py on a later day): Tomás Ruiz is at the free plan's 30
// messages, Sofie close to hers. setup puts back what a take changes (the
// premium limit, Tomás's day and free resets), so it can be retaken as it is.

const path = require('path')
const { execFileSync } = require('child_process')
const DB = path.join(__dirname, '..', '.run', 'fd-data', 'flight-deck.db')
const TOMAS = 'tomas@northwind.example.com'

module.exports = {
  title: 'Plans, limits and spend',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    await api('PUT', '/fd/admin/plans/premium', { messages_per_day: 300 })
    const { users } = await api('GET', '/fd/admin/users?limit=1000')
    const tomas = users.find((u) => u.email === TOMAS)
    // Only when a take gave him some: setting it writes a row in Recent activity (a09b).
    const { resets } = await api('GET', '/fd/admin/usage/today')
    if (resets[tomas.id]) await api('PUT', `/fd/admin/users/${tomas.id}/usage/resets`, { balance: 0 })
    // A new deck can't spend a day's messages on camera, so his day is written back (as the seed does).
    execFileSync('sqlite3', [DB, `INSERT INTO daily_usage (user_id, day, messages, tokens, updated_at)
      VALUES ('${tomas.id}', date('now'), 30, 371000, strftime('%Y-%m-%dT%H:%M:%fZ','now'))
      ON CONFLICT(user_id, day) DO UPDATE SET messages = 30, tokens = 371000`])
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/usage')
    await page.getByText('Today, by person', { exact: true }).first().waitFor()
    await page.getByText('Tomás Ruiz').first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep, type } = lib
    const S = (n) => sleep(n * 1000)
    const card = (title) => page.getByText(title, { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded")][1]')

    rec.beat(1, 'the tiles'); await S(2.5)
    const tiles = page.getByText('Messages today', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"grid")][1]')
    await moveTo(page, tiles); await callout(page, tiles, 2600, 8)

    rec.beat(2, 'today, by person')
    const tomas = page.locator('tr', { hasText: 'Tomás Ruiz' }).first()
    await moveTo(page, tomas); await callout(page, tomas, 2600, 4)

    rec.beat(3, 'model spend')
    const spend = card('Model spend')
    await spend.scrollIntoViewIfNeeded()
    await moveTo(page, spend.getByText('By person', { exact: true }))
    await callout(page, spend, 2200, 6)
    await click(page, page.getByRole('radio', { name: '7 days' }).or(page.getByRole('button', { name: '7 days' })).first())
    await S(1.6)
    const kinds = spend.getByText('By kind of run', { exact: true })
    await moveTo(page, kinds); await callout(page, kinds.locator('xpath=..'), 1800, 6)
    await click(page, page.getByRole('radio', { name: '30 days' }).or(page.getByRole('button', { name: '30 days' })).first())
    await S(1)

    rec.beat(4, 'plan limits')
    const plans = card('Plan limits')
    await plans.scrollIntoViewIfNeeded()
    await moveTo(page, plans.getByText('Plan limits', { exact: true }))
    await callout(page, plans, 2000, 6)
    const premium = page.locator('tr', { hasText: 'Messages a day' }).locator('input').nth(1)
    await click(page, premium)
    await page.keyboard.press('ControlOrMeta+a')
    await type(page, '400')
    await S(0.8)
    const save = page.getByRole('button', { name: /^Save limits$/ }).first()
    await moveTo(page, save); await callout(page, save, 1200, 6)
    await click(page, save)
    await save.waitFor({ state: 'detached', timeout: 15000 })
    await S(1.5)

    rec.beat(5, 'own API keys')
    const byok = page.getByText('Let users bring their own API keys', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded-lg")][1]')
    await byok.scrollIntoViewIfNeeded()
    await moveTo(page, byok.getByRole('switch').or(byok.locator('button')).first())
    await callout(page, byok, 3200, 6)

    rec.beat(6, 'reset today')
    await click(page, page.getByRole('link', { name: /^Users/ }).or(page.getByRole('button', { name: /^Users/ })).first())
    await page.getByPlaceholder('Search by name or email').first().waitFor()
    await S(1.2)
    await click(page, page.getByRole('button', { name: /Tomás Ruiz/ }).first())
    const reset = page.getByRole('button', { name: /^Reset today$/ }).first()
    await reset.waitFor()
    await reset.scrollIntoViewIfNeeded()
    await S(0.8)
    const spent = page.getByText(/^Today: \d+ messages?.*limit reached/).first()
    await moveTo(page, spent); await callout(page, spent.locator('xpath=..'), 1800, 6)
    await click(page, reset)
    const back = page.getByText(/^Today: 0 messages/).first()
    await back.waitFor({ timeout: 15000 })
    await S(1.2)

    rec.beat(7, 'free resets')
    const give = page.getByRole('button', { name: /^Give 1$/ }).first()
    await moveTo(page, give); await click(page, give)
    const one = page.getByText(/^1 free reset\b/).first()
    await one.waitFor({ timeout: 15000 })
    await callout(page, one.locator('xpath=ancestor::div[1]'), 2200, 6)
    await click(page, page.getByRole('button', { name: /Tomás Ruiz/ }).first())
    await S(1)

    rec.beat(8, 'give free resets to everyone')
    const bulk = page.getByRole('button', { name: /^Give free resets/ }).first()
    await bulk.scrollIntoViewIfNeeded()
    await click(page, bulk)
    const panel = page.getByText('Give free resets', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded-lg")][1]')
    await panel.waitFor()
    await S(1)
    await click(page, panel.getByLabel(/^every user/))
    await S(0.6)
    const cap = panel.getByLabel('Most resets a user can hold')
    await moveTo(page, cap); await callout(page, cap.locator('xpath=ancestor::div[1]'), 2400, 6)
    page.once('dialog', (d) => d.accept())
    await click(page, panel.getByRole('button', { name: /^Give resets$/ }))
    const done = page.getByText(/got more free resets/).first()
    await done.waitFor({ timeout: 15000 })
    await moveTo(page, done); await callout(page, done.locator('xpath=..'), 2400, 6)

    rec.beat(9, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
