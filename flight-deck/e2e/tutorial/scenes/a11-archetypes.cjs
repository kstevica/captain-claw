// Admin video · Chapter 11 · Archetypes for your team. Beats follow
// docs/tutorial/admin/11-archetypes/script.md. On the admin deck after Chapter
// 8, with the team's tier set from Chapter 4: Generate a group drafts and writes
// with the real model (the filming key). The waits are long; cut them in the edit.

const path = require('path')

const SHEET = path.join(__dirname, '..', 'assets', 'northwind-services.md')
const BRIEF = 'Our consultants write public tenders and run operations reviews. They need help reading tender '
  + 'documents against the brief, drafting answers in our house style, and writing the monthly client reports.'

module.exports = {
  title: 'Archetypes for your team',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/archetypes')
    await page.getByRole('button', { name: /Generate a group/ }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const dlg = () => page.getByRole('dialog', { name: 'Generate a group of archetypes' }).or(page.locator('[aria-label="Generate a group of archetypes"]')).first()

    rec.beat(1, 'archetypes'); await S(3)
    const header = page.getByText('Ready-made agents people pick').first()
    await moveTo(page, header); await callout(page, header, 2000, 6)

    rec.beat(2, 'generate a group')
    await click(page, page.getByRole('button', { name: /Generate a group/ }).first())
    const brief = dlg().getByLabel('Who is this group for?')
    await brief.waitFor()
    await S(1.2)
    await click(page, brief)
    await page.keyboard.type(BRIEF, { delay: 12 })
    await dlg().locator('input[type=file]').setInputFiles(SHEET)
    await S(1)
    const count = dlg().locator('select').first()
    await moveTo(page, count)
    await count.selectOption('3')
    await S(0.6)
    await click(page, dlg().getByRole('button', { name: /^Draft the group/ }))
    await dlg().getByRole('button', { name: /^Write \d+ sets? of instructions/ }).waitFor({ timeout: 240000 })
    rec.beat('2x', 'drafted (cut the wait before this)')
    await S(2)

    rec.beat(3, 'the draft')
    const group = dlg().getByRole('region', { name: 'Group' }).or(dlg().locator('section[aria-label="Group"]')).first()
    await moveTo(page, group); await callout(page, group, 2200, 6)
    const cards = dlg().locator('ul[aria-label="The archetypes"]').first()
    await cards.scrollIntoViewIfNeeded()
    await moveTo(page, cards); await callout(page, cards, 2600, 6)

    rec.beat(4, 'write the instructions')
    await click(page, dlg().getByRole('button', { name: /^Write \d+ sets? of instructions/ }))
    const publish = dlg().getByRole('button', { name: /^Publish to everyone/ })
    // Bounded: a missing button must not wait forever. A card that failed gets
    // its Try again (cut in the edit).
    for (let i = 0; ; i++) {
      if (i > 600) throw new Error('the instructions were never all written')
      const writing = await dlg().getByText('Writing…').count()
      if (!writing && await publish.isEnabled({ timeout: 500 }).catch(() => false)) break
      const retry = dlg().getByRole('button', { name: /^Try again$/ })
      if (!writing && await retry.count()) { rec.beat('4r', 'a card is tried again'); await click(page, retry.first()) }
      await S(1)
    }
    rec.beat('4x', 'written (cut the wait before this)')
    await S(1.5)
    // The footer's warning (a disclaimer menu's hidden "Legal" option matches a looser text).
    const warn = dlg().getByText(/^Captain wrote these/).first()
    if (await warn.isVisible().catch(() => false)) { await moveTo(page, warn); await callout(page, warn, 2400, 6) }

    rec.beat(5, 'publish to everyone')
    await publish.scrollIntoViewIfNeeded()
    await moveTo(page, publish); await callout(page, publish, 1200, 6)
    await click(page, publish)
    await dlg().getByText(/Published to everyone/).first().waitFor({ timeout: 60000 })
    await S(2.5)
    await click(page, dlg().getByRole('button', { name: /^(Done|Close)$/ }).last()).catch(async () => {
      await page.keyboard.press('Escape')
    })
    await S(1.5)

    rec.beat(6, 'in the new agent picker')
    await click(page, page.getByRole('button', { name: /Switch to user view/ }).last())
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await S(1)
    await click(page, page.getByRole('button', { name: 'New agent' }).first())
    await S(2)
    const company = page.getByRole('button', { name: /^Company/ }).or(page.getByRole('tab', { name: /^Company/ })).first()
    if (await company.count()) { await click(page, company); await S(2) }
    await moveTo(page, [960, 520])
    await S(2.5)
    await page.keyboard.press('Escape')
    await S(0.8)
    await click(page, page.getByRole('button', { name: 'Switch to admin view' }).first())
    await page.getByText('Admin view', { exact: true }).first().waitFor()
    await S(1)

    rec.beat(7, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
