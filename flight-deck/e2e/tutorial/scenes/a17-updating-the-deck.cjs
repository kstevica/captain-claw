// Admin video · Chapter 17 · Updating the deck. Beats follow
// docs/tutorial/admin/17-updating-the-deck/script.md.
//
// Needs the staged update (README: "Admin video: the staged update"): the deck
// runs from a throwaway clone whose upstream is a local repository two docs-only
// commits ahead (FD_UPDATE_REPO and PYTHONPATH point at the clone), on the rig's
// own data folder, with FD_UPDATE_COUNTDOWN_S=30. The real update runs: the test
// start, the countdown, the restart in place.

module.exports = {
  title: 'Updating the deck',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/updates')
    await page.getByRole('button', { name: /^Check now/ }).first().waitFor({ timeout: 30000 })
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(1, 'updates'); await S(3)
    const deck = page.getByText('This deck', { exact: true }).first()
    if (await deck.count()) { await moveTo(page, deck); await callout(page, deck.locator('xpath=ancestor::*[3]'), 2000, 6) }

    rec.beat(2, 'check now')
    await click(page, page.getByRole('button', { name: /^Check now/ }).first())
    const fresh = page.getByText(/\d+ new commits?/).first()
    await fresh.waitFor({ timeout: 60000 })
    await S(1)
    await moveTo(page, fresh); await callout(page, fresh.locator('xpath=ancestor::*[3]'), 2600, 6)

    rec.beat(3, 'update now')
    await click(page, page.getByRole('button', { name: /^Update now/ }).first())
    const confirm = page.getByText(/^Update this deck to /).first()
    await confirm.waitFor({ timeout: 20000 })
    await S(2.5)
    const go = page.getByRole('button', { name: /^Stop them after the countdown$/ }).or(page.getByRole('button', { name: /^Update now$/ }).last()).first()
    await moveTo(page, go); await callout(page, go, 1400, 6)
    await click(page, go)

    rec.beat(4, 'the countdown')
    await S(12)
    rec.beat('4x', 'restarting (cut some of the countdown)')
    // The page follows the update through the restart and reloads at the end.
    const end = Date.now() + 420000
    for (;;) {
      // The finished notice only: a toast during the countdown says "will be updated soon".
      if (await page.getByText(/^Updated from /).first().isVisible().catch(() => false)) break
      if (Date.now() > end) throw new Error('the update never finished')
      await S(2)
    }
    rec.beat(5, 'updated')
    await S(3)

    rec.beat(6, 'automatically')
    const auto = page.getByRole('radio', { name: 'Tell me' }).first()
    if (await auto.count()) {
      await auto.scrollIntoViewIfNeeded()
      await moveTo(page, auto); await callout(page, auto.locator('xpath=ancestor::*[@role="radiogroup"][1]'), 1800, 6)
      await click(page, auto)
      await S(1.5)
    }

    rec.beat(7, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
