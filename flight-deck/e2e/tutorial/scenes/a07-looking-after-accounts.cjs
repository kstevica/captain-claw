// Admin video · Chapter 7 · Looking after accounts. Beats follow
// docs/tutorial/admin/07-looking-after-accounts/script.md.
// On the admin deck after Chapter 6 (Karin Lund, made there, is deleted here).

module.exports = {
  title: 'Looking after accounts',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/users')
    await page.getByPlaceholder('Search by name or email').first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const row = (name) => page.getByRole('button', { name: new RegExp(name) }).first()

    rec.beat(1, 'the list'); await S(3)
    const status = page.getByLabel('Status').first()
    await moveTo(page, status); await callout(page, status.locator('xpath=..'), 1800, 6)
    await status.selectOption({ label: 'Daily limit reached' })
    await S(2)
    const tomas = row('Tomás Ruiz')
    await moveTo(page, tomas); await callout(page, tomas, 2200, 6)
    await status.selectOption({ label: 'Any status' })
    await S(1.5)

    rec.beat(2, 'plan and role')
    await click(page, row('Sofie Lund'))
    await page.getByRole('button', { name: /^Save Changes$/ }).first().waitFor()
    await S(1.2)
    const plan = page.getByText('Plan', { exact: true }).last().locator('xpath=following::select[1]')
    await moveTo(page, plan); await callout(page, plan.locator('xpath=ancestor::div[2]'), 1800, 6)
    await plan.selectOption('premium')
    await S(0.6)
    await click(page, page.getByRole('button', { name: /^Save Changes$/ }).first())
    await S(2)

    rec.beat(3, 'set password')
    const pw = page.getByPlaceholder('New password').first()
    await pw.scrollIntoViewIfNeeded()
    await click(page, pw)
    await page.keyboard.type('northwind-reset-26', { delay: 40 })
    await click(page, page.getByPlaceholder('Confirm new password').first())
    await page.keyboard.type('northwind-reset-26', { delay: 40 })
    const signOut = page.getByText(/Sign them out everywhere/).first()
    await moveTo(page, signOut); await callout(page, signOut.locator('xpath=ancestor::*[2]'), 2000, 6)
    await click(page, page.getByRole('button', { name: /^Set password$/ }).first())
    const set = page.getByText(/^Password set\./).first()
    await set.waitFor({ timeout: 20000 })
    await moveTo(page, set); await callout(page, set, 1800, 6)
    await click(page, row('Sofie Lund'))
    await S(1)

    rec.beat(4, 'their agents')
    await click(page, row('Maya Novak'))
    await S(1)
    const agents = page.getByRole('button', { name: /^Agents$/ }).first()
    await agents.scrollIntoViewIfNeeded()
    await moveTo(page, agents); await callout(page, agents, 1400, 6)
    await click(page, agents)
    const dialog = page.getByRole('dialog', { name: /Agents of Maya/ }).or(page.locator('[aria-label^="Agents of"]')).first()
    await dialog.waitFor()
    await S(2)
    // Rows are by name: Inbox Assistant, Proposal Writer, Research Assistant.
    const writer = dialog.getByText('Proposal Writer', { exact: true }).first()
    await moveTo(page, writer); await callout(page, writer.locator('xpath=ancestor::*[3]'), 1600, 6)
    await click(page, dialog.getByRole('button', { name: /Stop/ }).nth(1))
    const start = dialog.getByRole('button', { name: /Start/ }).first()
    await start.waitFor({ timeout: 30000 })
    await S(1.5)
    await click(page, start)
    await S(3)
    await click(page, dialog.getByTitle('Close').first())
    await S(1)
    await click(page, row('Maya Novak'))
    await S(0.8)

    rec.beat(5, 'delete')
    await click(page, row('Karin Lund'))
    await S(1)
    const del = page.getByRole('button', { name: /^Delete$/ }).first()
    await del.scrollIntoViewIfNeeded()
    await moveTo(page, del); await callout(page, del, 1400, 6)
    page.once('dialog', (d) => d.accept())
    await click(page, del)
    await page.getByText('karin@northwind.example.com').first().waitFor({ state: 'detached', timeout: 20000 }).catch(() => {})
    await S(2)

    rec.beat(6, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
