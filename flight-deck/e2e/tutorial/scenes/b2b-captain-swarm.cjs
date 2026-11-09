// Admin video · Bonus B2, second take · Captain Swarm, in the Android app (the
// desktop app leaves it out). Beats follow docs/tutorial/admin/b2-admin-extras/script.md
// (6–7). Nothing is started: a run is many attempts on the team's real model.

module.exports = {
  title: 'Captain Swarm',
  as: 'admin',
  form: 'android',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: /^Switch to user view/ }).first().waitFor({ timeout: 30000 })
    await page.getByRole('button', { name: /^Switch to user view/ }).first().click()
    await page.getByRole('button', { name: /^Settings/ }).first().waitFor({ timeout: 30000 })
    await lib.sleep(1500)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(6, 'captain swarm')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    const tile = page.getByRole('button', { name: /^Captain Swarm/ }).first()
    await tile.waitFor()
    await S(1)
    await moveTo(page, tile); await callout(page, tile, 1800, 6)
    await click(page, tile)
    const kinds = page.getByRole('radio', { name: 'Best result for a task' }).or(page.getByRole('button', { name: 'Best result for a task' })).first()
    await kinds.waitFor()
    await S(1.5)
    const group = kinds.locator('xpath=ancestor::*[@role="radiogroup"][1]')
    await moveTo(page, kinds); await callout(page, group.or(kinds.locator('xpath=..')).first(), 2600, 6)
    await click(page, kinds)
    await S(2.5)
    await click(page, page.getByRole('radio', { name: 'Write or research' }).or(page.getByRole('button', { name: 'Write or research' })).first())
    await S(2)

    rec.beat(7, 'recap')
    await S(3)
  },
}
