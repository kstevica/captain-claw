// Admin video · Chapter 11, part B · Changing what you published. Beats follow
// docs/tutorial/admin/11-archetypes/script.md (beats 8-11). On the admin deck
// right after a11, with the Northwind Advisory group published. Nothing is
// removed: Remove this group for everyone is pointed at, not clicked.

const NEW_DESCRIPTION = "Drafts tender answers in the client's name, in Northwind's plain British house style, against the brief."

module.exports = {
  title: 'Changing what you published',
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
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(8, 'the company group')
    await click(page, page.getByRole('tab', { name: /^Company/ }).first())
    await S(1.2)
    await click(page, page.getByRole('button', { name: /^Northwind Advisory/ }).first())
    await S(1.2)
    const remove = page.getByRole('button', { name: 'Remove this group for everyone' }).first()
    await remove.waitFor()
    await moveTo(page, remove); await callout(page, remove.locator('xpath=..'), 2200, 6)

    rec.beat(9, 'edit one')
    const card = page.getByText('Tender Response Writer', { exact: true }).first()
      .locator('xpath=ancestor::*[.//button[@title="Edit"]][1]')
    await click(page, card.locator('button[title="Edit"]').first())
    const reach = page.getByText(/^Changes reach everyone on this deck/).first()
    await reach.waitFor()
    await S(1)
    await moveTo(page, reach); await callout(page, reach, 2200, 6)
    const desc = page.getByLabel('Description').first()
    const field = (await desc.count()) ? desc : page.getByText('Description', { exact: true }).first().locator('xpath=following::*[self::input or self::textarea][1]')
    await click(page, field)
    await page.keyboard.press(process.platform === 'darwin' ? 'Meta+A' : 'Control+A')
    await page.keyboard.type(NEW_DESCRIPTION, { delay: 14 })
    await S(0.8)
    await click(page, page.getByRole('button', { name: 'Save changes' }).first())
    await reach.waitFor({ state: 'detached', timeout: 20000 })
    await S(1.5)

    rec.beat(10, 'forge from documents')
    const forge = page.getByRole('button', { name: /Forge from documents/ }).first()
    await moveTo(page, forge); await callout(page, forge, 1400, 6)
    await click(page, forge)
    await S(3)
    await page.keyboard.press('Escape')
    await S(1)

    rec.beat(11, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
