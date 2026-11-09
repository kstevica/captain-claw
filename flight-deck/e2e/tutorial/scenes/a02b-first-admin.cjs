// Admin video · Chapter 2, second take · the first account. Beats follow
// docs/tutorial/admin/02-starting-a-deck/script.md (7–9).
//
// Needs a brand-new deck on localhost:25080: this checkout's code with an empty
// FD_DATA_DIR, the same FD_PUBLIC_URL as the terminal take, started off camera.
// The first account made here becomes its admin, so a retake needs the deck
// started again on a fresh data folder. The password is a fixture of this deck.

module.exports = {
  title: 'The first account',
  signedIn: false,

  async before({ page, lib }) {
    await page.goto('http://localhost:25080/')
    await page.getByRole('button', { name: /^Create admin account$/ }).waitFor()
    await lib.sleep(1500)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep, type } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(7, 'the first account')
    const heading = page.getByText('Create the admin account', { exact: true }).first()
    await moveTo(page, heading); await callout(page, heading.locator('xpath=..'), 2800, 10)

    rec.beat(8, 'create it')
    const field = (label) => page.getByLabel(label, { exact: true }).or(page.getByPlaceholder(label)).first()
    await click(page, field('Display name')); await type(page, 'Lena Park')
    await click(page, field('Email')); await type(page, 'lena@northwind.example.com')
    await click(page, field('Password')); await type(page, 'northwind-demo-2026', { cps: 20 })
    await S(0.6)
    await click(page, page.getByRole('button', { name: /^Create admin account$/ }))

    rec.beat(9, 'the console')
    const models = page.getByText('Models', { exact: true }).first()
    await models.waitFor({ timeout: 30000 })
    await page.waitForLoadState('networkidle').catch(() => {})
    await S(2.5)
    const header = page.locator('h1, h2').first()
    await moveTo(page, header); await callout(page, header.locator('xpath=ancestor::*[2]'), 2600, 8)
    await S(3)
  },
}
