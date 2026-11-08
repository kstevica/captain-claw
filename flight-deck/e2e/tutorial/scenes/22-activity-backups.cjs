// Chapter 22 · Checking the work: Activity, backups and restore. Beats follow
// docs/tutorial/user/22-activity-backups/script.md. On the scripted model, on
// the seeded deck: the Research Assistant's tool calls are the seed's.

const path = require('path')

const BACKUP = path.join(__dirname, '..', '.run', 'research-assistant.captain')

module.exports = {
  title: 'Checking the work: Activity, backups and restore',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const settings = async (item) => {
      await click(page, page.getByRole('button', { name: /^Settings/ }).first())
      await S(1.2)
      await click(page, page.getByRole('button', { name: new RegExp('^' + item) }).first())
      await S(2)
    }
    const top = () => page.locator('[role=dialog]').last()

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'activity')
    await settings('Activity')
    await S(1)
    const agent = page.locator('select').filter({ has: page.locator('option', { hasText: 'Research Assistant' }) }).first()
    await moveTo(page, agent); await callout(page, agent.locator('xpath=..'), 2200, 6)
    await agent.selectOption({ label: 'Research Assistant' })
    await S(2)
    const call = top().getByText(/^write$|^datastore$/).first()
    await click(page, call)
    await S(3.5)
    await click(page, top().getByRole('button', { name: /^Close$/ }).last())
    await S(1)

    rec.beat(3, 'agent backups')
    await settings('Agent backups')
    const auto = top().getByText('Back up my agents automatically').first()
    await click(page, auto)
    await S(0.8)
    const how = top().getByText('How often').first()
    await moveTo(page, how); await callout(page, how.locator('xpath=ancestor::*[2]'), 2200, 6)
    await click(page, top().getByRole('button', { name: /^Save$/ }))
    await S(1)
    await click(page, top().getByRole('button', { name: /Back up now/ }))
    await top().getByRole('button', { name: /^Download Research Assistant backup/ }).waitFor({ timeout: 60000 })
    await S(2)
    const kept = top().getByText('Backups kept').first()
    await moveTo(page, kept); await callout(page, kept.locator('xpath=following-sibling::*[1]'), 2400, 6)

    rec.beat(4, 'download, restore')
    const dlBtn = top().getByRole('button', { name: /^Download Research Assistant backup/ })
    await moveTo(page, dlBtn); await S(0.3)
    const [dl] = await Promise.all([page.waitForEvent('download'), click(page, dlBtn)])
    await dl.saveAs(BACKUP)
    await S(1)
    await click(page, top().getByRole('button', { name: /^Restore Proposal Writer from this backup/ }))
    await S(1)
    const yes = top().getByText(/^Yes, restore/).first()
    await moveTo(page, yes); await callout(page, yes.locator('xpath=..'), 1600, 4)
    await click(page, yes)
    await S(3)
    const finger = top().getByText(/Captain signs every file it exports/).first()
    await moveTo(page, finger); await callout(page, finger.locator('xpath=ancestor::*[2]'), 2200, 6)
    await click(page, top().getByRole('button', { name: /^Close$/ }).last())
    await S(1)

    rec.beat(5, 'back up one agent')
    await moveTo(page, page.locator('li').filter({ hasText: 'Inbox Assistant' }).first(), { offset: [-40, 0] })
    await S(0.5)
    await click(page, page.getByRole('button', { name: 'More for Inbox Assistant' }))
    await click(page, page.getByRole('dialog', { name: 'Inbox Assistant' }).getByRole('button', { name: /^Back up/ }))
    await S(1.5)
    for (const kind of ['Template', 'Trained', 'Full backup']) {
      await click(page, top().getByText(kind, { exact: true }).first())
      await S(1.6)
    }
    const keys = top().getByText(/never go in the file/).first()
    await moveTo(page, keys); await callout(page, keys.locator('xpath=..'), 2200, 6)
    const make = top().getByRole('button', { name: /Make backup/ })
    const [dl2] = await Promise.all([page.waitForEvent('download'), click(page, make)])
    await dl2.saveAs(path.join(__dirname, '..', '.run', 'inbox-assistant.captain'))
    await S(2.5)
    if (await top().getByText('Back up / export').count()) await click(page, top().getByRole('button', { name: /^Close$|^Cancel$/ }).last()).catch(() => {})
    await S(1)

    rec.beat(6, 'a new agent from a file')
    await click(page, page.getByRole('button', { name: 'New agent' }).first())
    await S(1.5)
    await click(page, page.getByRole('button', { name: /From a file/ }))
    await S(1.2)
    await page.locator('input[type=file]').last().setInputFiles(BACKUP)
    await top().getByText(/Signed by this deck/).first().waitFor({ timeout: 30000 })
    await S(1.5)
    const signed = top().getByText(/Signed by this deck/).first()
    await moveTo(page, signed); await callout(page, signed.locator('xpath=ancestor::*[2]'), 2400, 6)
    const where = top().getByText('Where', { exact: true }).first()
    await moveTo(page, where); await callout(page, where.locator('xpath=..'), 1800, 6)
    await S(1)
    await click(page, top().getByRole('button', { name: /^Cancel$/ }))
    await S(1)

    rec.beat(7, 'recap')
    await moveTo(page, [1100, 600])
    await S(5)
  },
}
