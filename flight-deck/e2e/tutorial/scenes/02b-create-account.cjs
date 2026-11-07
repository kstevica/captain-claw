// Chapter 2, beat 9: the Create account tab, on a deck with open sign-up.
// Record with: FD_REGISTRATION_OPEN=true NO_MAYA=1 SCENES=02b run.sh

module.exports = {
  title: 'Getting in: Create account',
  signedIn: false,

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/')
    await page.getByRole('tab', { name: 'Create account' }).waitFor()
    await page.mouse.move(960, 760)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    rec.beat(9, 'create account')
    await sleep(1500)
    const tab = page.getByRole('tab', { name: 'Create account' })
    await moveTo(page, tab)
    await callout(page, tab, 1800, 6)
    await click(page, tab)
    await sleep(4500)
  },
}
