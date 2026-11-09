// Admin video · Chapter 9, second take · Recent activity. Beats follow
// docs/tutorial/admin/09-plans-limits-spend/script.md (10–11).
// Right after a09: its free resets are the newest rows.

module.exports = {
  title: 'Recent activity',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/usage')
    await page.getByText('Recent activity', { exact: true }).first().waitFor()
    await lib.sleep(1500)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(10, 'recent activity')
    const title = page.getByText('Recent activity', { exact: true }).first()
    const card = title.locator('xpath=ancestor::*[contains(@class,"rounded")][1]')
    await title.scrollIntoViewIfNeeded()
    await page.mouse.move(1100, 600); await page.mouse.wheel(0, 260)
    await S(1)
    await moveTo(page, title)
    await callout(page, card, 3200, 6)
    const newest = card.locator('div.flex.items-center').first()
    await moveTo(page, newest); await callout(page, newest, 2400, 4)

    rec.beat(11, 'recap')
    await moveTo(page, [1100, 500])
    await S(4)
  },
}
