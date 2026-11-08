// Admin video · Chapter 4 · The team's models. Beats follow
// docs/tutorial/admin/04-the-teams-models/script.md.
// On the admin deck right after Chapter 3 (no tier set yet). Needs
// TUTORIAL_FILMING_KEY_FILE: a filming-only Anthropic key (decision A5), read
// here and put into the password field, never logged; Quick start checks it
// with Anthropic. Publishing makes it the team's key on this throwaway deck.

const fs = require('fs')

module.exports = {
  title: "The team's models",
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup() {
    if (!process.env.TUTORIAL_FILMING_KEY_FILE) throw new Error('TUTORIAL_FILMING_KEY_FILE is needed (decision A5)')
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/overview')
    await page.getByText('Start by creating your models').first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const dialog = () => page.locator('[role=dialog]').last()

    rec.beat(1, 'no models yet'); await S(3)

    rec.beat(2, 'quick start')
    await click(page, page.getByRole('button', { name: /Create a tier set/ }).first())
    await dialog().getByText('Your AI provider').first().waitFor()
    await S(1.5)
    const tiles = dialog().getByRole('radiogroup', { name: 'Your AI provider' })
    await moveTo(page, tiles); await callout(page, tiles, 1800, 6)
    await click(page, tiles.getByRole('radio', { name: /Anthropic/ }))
    await S(0.8)

    rec.beat(3, 'the key')
    const key = fs.readFileSync(process.env.TUTORIAL_FILMING_KEY_FILE, 'utf8').trim()
    const field = dialog().getByLabel(/API key$/).first()
    await click(page, field)
    await field.fill(key)
    await S(2.5)
    const runs = dialog().getByText('What each kind of work runs on').first()
    await runs.scrollIntoViewIfNeeded()
    await moveTo(page, runs); await callout(page, runs.locator('xpath=..'), 2800, 6)
    const create = dialog().getByRole('button', { name: /^Create/ }).last()
    await create.waitFor()
    for (let i = 0; i < 40 && !(await create.isEnabled()); i++) await S(0.5)
    await click(page, create)
    await page.getByText(/^Publish to team$/).first().waitFor({ timeout: 60000 })
    await S(2)

    rec.beat(4, 'the tiers')
    const tier = page.locator('button').filter({ hasText: 'Balanced' }).filter({ hasText: 'default knowledge work' }).first()
    await moveTo(page, tier); await callout(page, tier.locator('xpath=..'), 2200, 6)
    await click(page, tier)
    await page.getByRole('button', { name: /^Done$/ }).first().waitFor()
    await S(2.5)
    await click(page, page.getByRole('button', { name: /^Done$/ }).first())
    await S(1)

    rec.beat(5, 'forge tier, extra keys')
    const forge = page.getByText('Designs teams in Agent Forge').first()
    await forge.scrollIntoViewIfNeeded()
    await moveTo(page, forge); await callout(page, forge.locator('xpath=..'), 1800, 6)
    const extra = page.getByText('Extra keys for agents').first()
    await extra.scrollIntoViewIfNeeded()
    await moveTo(page, extra); await callout(page, extra.locator('xpath=ancestor::*[2]'), 1800, 6)

    rec.beat(6, 'team api keys')
    const keys = page.getByText('Team API keys', { exact: true }).first()
    await keys.scrollIntoViewIfNeeded()
    await moveTo(page, keys); await callout(page, keys.locator('xpath=ancestor::*[2]'), 2600, 6)

    rec.beat(7, 'publish to team')
    const publish = page.getByRole('button', { name: /^Publish to team$/ }).first()
    await publish.scrollIntoViewIfNeeded()
    await moveTo(page, publish); await callout(page, publish, 1200, 6)
    page.once('dialog', (d) => d.accept())
    await click(page, publish)
    const done = page.getByText(/Published — the team now runs on this set/).first()
    await done.waitFor({ timeout: 60000 })
    await moveTo(page, done); await callout(page, done.locator('xpath=..'), 2400, 6)

    rec.beat(8, 'a change, published again')
    const add = page.getByRole('button', { name: /Add a key/ }).first()
    if (!(await add.isVisible().catch(() => false))) await click(page, page.getByText('Extra keys for agents').first())
    await add.scrollIntoViewIfNeeded()
    await click(page, add)
    await click(page, page.getByLabel('Key name').last())
    await type(page, 'BRAVE_API_KEY')
    await click(page, page.getByLabel(/^Value of/).last())
    await type(page, 'your-brave-search-key')
    await S(1)
    const changed = page.getByText(/Team · changed|Changes not published/).first()
    await changed.waitFor({ timeout: 15000 }).catch(() => {})
    const again = page.getByRole('button', { name: /^Publish changes$/ }).first()
    await again.scrollIntoViewIfNeeded()
    await moveTo(page, again); await callout(page, again, 1200, 6)
    page.once('dialog', (d) => d.accept())
    await click(page, again)
    await page.getByText(/Published — the team now runs on this set/).first().waitFor({ timeout: 60000 })
    await S(2)

    rec.beat(9, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
