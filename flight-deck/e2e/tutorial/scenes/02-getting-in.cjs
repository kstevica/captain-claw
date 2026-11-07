// Chapter 2 · Getting in. Beats follow docs/tutorial/user/02-getting-in/script.md.
// Needs a deck without Maya: NO_MAYA=1 SCENES=02 run.sh. Beat 1 is a title card
// (made in the edit) and beat 9, Create account, needs open sign-up: scene 02b.

const NEW_PASSWORD = 'northwind-demo-2026'   // the deck's test fixture, as everywhere in run.sh
const ADMIN_SET = 'temporary-1234'           // what the admin "gave" Luka, replaced on camera

let inviteUrl = ''

module.exports = {
  title: 'Getting in',
  signedIn: false,

  async setup({ lib }) {
    const admin = await lib.apiAs('admin')
    const made = await admin('POST', '/fd/admin/invites', {
      email: 'maya@northwind.example.com', display_name: 'Maya Novak', kiosk: true, send_via: 'link',
    })
    // The deck answers with its own address; the browser reaches it the same way.
    inviteUrl = made.url.replace(/^https?:\/\/[^/]+/, lib.BASE)
    // An account the admin made, with a password Luka has to replace (beat 11).
    await admin('POST', '/fd/admin/users', {
      email: 'luka@northwind.example.com', password: ADMIN_SET, display_name: 'Luka Horvat',
      role: 'user', kiosk: true, must_change_password: true,
    }).catch((e) => { if (!/already/i.test(String(e))) throw e })
  },

  async before({ page }) {
    await page.goto(inviteUrl)
    await page.getByText("You're invited").first().waitFor()
    await page.mouse.move(960, 700)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(2, 'the invitation page')
    await S(3)
    const card = page.locator('form').first()
    await callout(page, page.getByText(/invited/i).first(), 3500)
    await moveTo(page, page.locator('input[type=email]').first())
    await S(3)

    rec.beat(3, 'choose a password')
    const pw = page.locator('input[type=password]')
    await click(page, pw.nth(0)); await type(page, NEW_PASSWORD)
    await click(page, pw.nth(1)); await type(page, NEW_PASSWORD)
    await S(1)
    await click(page, card.locator('button[type=submit]'))

    rec.beat(4, 'in, with the guide')
    await page.getByText('Getting started').first().waitFor({ timeout: 30000 })
    await S(4)

    rec.beat(5, 'the guide steps')
    for (const step of ['Create an agent', 'Give it work', 'Good to know']) {
      await click(page, page.getByRole('dialog').getByText(step, { exact: true }).first())
      await S(3.5)
    }

    rec.beat(6, 'do not show again')
    const optOut = page.getByRole('dialog').getByText('Do not show again').first()
    await moveTo(page, optOut)
    await callout(page, optOut, 1500, 6)
    await click(page, optOut)
    await S(1.5)
    await click(page, page.getByRole('dialog').getByRole('button', { name: /close/i }).first())
    await S(2)

    rec.beat(7, 'sign out')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(1.5)
    const signOut = page.getByRole('dialog').getByText('Sign out', { exact: true }).first()
    await moveTo(page, signOut)
    await callout(page, signOut, 1500, 8)
    await click(page, signOut)
    await page.locator('input[type=email]').first().waitFor({ timeout: 20000 })
    await S(2)

    rec.beat(8, 'sign in')
    await click(page, page.locator('input[type=email]').first()); await type(page, 'maya@northwind.example.com')
    await click(page, page.locator('input[type=password]').first()); await type(page, NEW_PASSWORD)
    await click(page, page.locator('button[type=submit]').first())
    await page.getByRole('button', { name: 'New agent' }).first().waitFor({ timeout: 30000 })
    await S(3)

    // Cut point for the edit: out again, to show the other ways in.
    rec.beat('8x', 'cut: sign out again')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await click(page, page.getByRole('dialog').getByText('Sign out', { exact: true }).first())
    await page.locator('input[type=email]').first().waitFor({ timeout: 20000 })
    await S(1)

    rec.beat(10, 'join the waitlist')
    const tab = page.getByRole('tab', { name: 'Join waitlist' })
    await moveTo(page, tab)
    await callout(page, tab, 1500, 6)
    await click(page, tab)
    await S(1)
    await click(page, page.locator('input[placeholder="Your name"]').first()); await type(page, 'Sara Lind')
    await click(page, page.locator('input[type=email]').first()); await type(page, 'sara@northwind.example.com')
    await click(page, page.locator('input[type=password]').first()); await type(page, NEW_PASSWORD, { cps: 30 })
    await click(page, page.locator('input[placeholder="Who recommended you"]').first()); await type(page, 'Maya Novak')
    await click(page, page.locator('input[placeholder="them@example.com"]').first()); await type(page, 'maya@northwind.example.com', { cps: 24 })
    await click(page, page.locator('button[type=submit]').first())
    await page.getByText("You're on the waitlist").first().waitFor({ timeout: 20000 })
    await S(4)

    // Cut point: back to sign in, as an account the admin made.
    rec.beat('10x', 'cut: sign in as Luka')
    await page.goto(lib.BASE + '/')
    await page.locator('input[type=email]').first().waitFor()
    const loginTab = page.getByRole('tab', { name: 'Sign in' })
    if (await loginTab.count()) await loginTab.click()
    await page.locator('input[type=email]').first().fill('luka@northwind.example.com')
    await page.locator('input[type=password]').first().fill(ADMIN_SET)
    await page.locator('button[type=submit]').first().click()

    rec.beat(11, 'choose your own password')
    await page.getByText('Choose your own password').first().waitFor({ timeout: 20000 })
    await S(3)
    const fields = page.locator('input[type=password]')
    const n = await fields.count()
    // Current (the admin's) password first when the page asks for it, then the new one twice.
    if (n >= 3) { await click(page, fields.nth(0)); await type(page, ADMIN_SET, { cps: 30 }) }
    await click(page, fields.nth(n - 2)); await type(page, NEW_PASSWORD, { cps: 30 })
    await click(page, fields.nth(n - 1)); await type(page, NEW_PASSWORD, { cps: 30 })
    await click(page, page.locator('button[type=submit]').first())

    rec.beat(12, 'in')
    await page.getByRole('button', { name: 'New agent' }).first().waitFor({ timeout: 30000 })
    if (await page.getByRole('dialog').getByText('Getting started').count()) {
      await page.getByRole('dialog').getByRole('button', { name: /close/i }).first().click()
    }
    await moveTo(page, [1100, 560])
    await S(4)
  },
}
