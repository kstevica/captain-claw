// Admin video · Chapter 3 · The admin console. Beats follow
// docs/tutorial/admin/03-the-admin-console/script.md.
// On the admin deck (ADMIN_SEED=1) before any tier set: Lena, in admin kiosk
// mode (the app layout), with two waitlist applications and a Telegram request.

module.exports = {
  title: 'The admin console',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/overview')
    await page.getByText(/^Good (morning|afternoon|evening), Lena/).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(1, 'overview'); await S(4)

    rec.beat(2, 'the sidebar')
    const nav = page.locator('nav').first()
    await callout(page, nav, 1800, 6)
    const models = page.getByRole('button', { name: /^Models/ }).first()
    await moveTo(page, models); await S(1.2)
    const users = page.getByRole('button', { name: /^Users/ }).first()
    await moveTo(page, users); await S(1.2)

    rec.beat(3, 'what needs you')
    const waitlist = page.getByText(/waiting for approval on the waitlist/).first()
    await moveTo(page, waitlist); await callout(page, waitlist.locator('xpath=ancestor::*[2]'), 1800, 6)
    const telegram = page.getByText(/asked to use the team's Telegram bot/).first()
    await moveTo(page, telegram); await callout(page, telegram.locator('xpath=ancestor::*[2]'), 1800, 6)

    rec.beat(4, 'the tiles')
    const people = page.getByText('People', { exact: true }).first()
    await moveTo(page, people)
    await callout(page, people.locator('xpath=ancestor::*[4]'), 2600, 6)

    rec.beat(5, 'set up the deck')
    const setup = page.getByText('Set up the deck', { exact: true }).first()
    await setup.scrollIntoViewIfNeeded()
    await moveTo(page, setup); await callout(page, setup.locator('xpath=ancestor::*[3]'), 3000, 6)

    rec.beat(6, 'this machine, quick actions')
    const machine = page.getByText('This machine', { exact: true }).first()
    await moveTo(page, machine); await callout(page, machine.locator('xpath=ancestor::*[3]'), 1800, 6)
    const quick = page.getByText('Quick actions', { exact: true }).first()
    await moveTo(page, quick); await callout(page, quick.locator('xpath=ancestor::*[2]'), 1800, 6)

    rec.beat(7, 'the user view and back')
    const toUser = page.getByRole('button', { name: /Switch to user view/ }).last()
    await moveTo(page, toUser); await callout(page, toUser, 1400, 6)
    await click(page, toUser)
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await S(3)
    const toAdmin = page.getByRole('button', { name: 'Switch to admin view' }).first()
    await moveTo(page, toAdmin); await callout(page, toAdmin, 1400, 6)
    await click(page, toAdmin)
    await page.getByText(/^Good (morning|afternoon|evening), Lena/).first().waitFor()
    await S(2)

    rec.beat(8, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
