// Admin video · Chapter 6 · Bringing in your team. Beats follow
// docs/tutorial/admin/06-bringing-in-your-team/script.md.
// On the admin deck after Chapter 12, with Lena's Google connected (Maya's demo
// account, decision A7). One invitation really goes out by Gmail, to a +address
// of that demo inbox. Waitlist approvals don't email: the applicants are made up.

const INVITEE = { name: 'Astrid Holm', email: 'maya.novak.captain+astrid@gmail.com' }
const LINK_ONLY = { name: 'Erik Nyberg', email: 'erik@northwind.example.com' }
const NEW_USER = { name: 'Karin Lund', email: 'karin@northwind.example.com' }

module.exports = {
  title: 'Bringing in your team',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    // An earlier take's invitations and account go, so this one makes them again.
    const inv = await api('GET', '/fd/admin/invites?status=all')
    for (const i of inv.invites || []) {
      if ([INVITEE.email, LINK_ONLY.email].includes(i.email)) await api('DELETE', `/fd/admin/invites/${i.id}`)
    }
    const users = await api('GET', '/fd/admin/users?limit=1000')
    const karin = (users.users || []).find((u) => u.email === NEW_USER.email)
    if (karin) await api('DELETE', `/fd/admin/users/${karin.id}`)
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/users')
    await page.getByText('Search by name or email').first().waitFor().catch(() => {})
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const tab = (name) => page.getByRole('radio', { name: new RegExp('^' + name) }).first()

    rec.beat(1, 'users, invitations, waitlist'); await S(3)
    const tabs = tab('Invitations').locator('xpath=ancestor::*[@role="radiogroup"][1]')
    await moveTo(page, tabs); await callout(page, tabs, 1800, 6)

    rec.beat(2, 'an emailed invitation')
    await click(page, tab('Invitations'))
    await S(1.2)
    await click(page, page.getByRole('button', { name: /Invite by email/ }).first())
    await S(1)
    await click(page, page.getByPlaceholder('teammate@example.com').first())
    await type(page, INVITEE.email)
    await click(page, page.getByPlaceholder('They can change it').first())
    await type(page, INVITEE.name)
    await click(page, page.getByPlaceholder(/Welcome aboard/).first())
    await type(page, 'Welcome to Northwind! Your agents are ready for you.')
    await S(0.6)
    const gmail = page.getByText(/^Email from Gmail/).first()
    await moveTo(page, gmail); await callout(page, gmail.locator('xpath=ancestor::label[1]').or(gmail.locator('xpath=..')).first(), 1600, 6)
    await click(page, page.getByRole('button', { name: /^Send invitation/ }).first())
    const sent = page.getByText(/Invitation emailed/).first()
    await sent.waitFor({ timeout: 45000 })
    await moveTo(page, sent); await callout(page, sent.locator('xpath=ancestor::*[2]'), 2400, 6)

    rec.beat(3, 'a link instead')
    await click(page, page.getByRole('button', { name: /Invite by email/ }).first())
    await S(1)
    await click(page, page.getByPlaceholder('teammate@example.com').first())
    await type(page, LINK_ONLY.email)
    await click(page, page.getByPlaceholder('They can change it').first())
    await type(page, LINK_ONLY.name)
    await click(page, page.getByText(/^Don't email/).first())
    await S(0.8)
    await click(page, page.getByRole('button', { name: /^Create invitation link/ }).first())
    const copy = page.getByRole('button', { name: /Copy link/ }).first()
    await copy.waitFor({ timeout: 20000 })
    await moveTo(page, copy); await callout(page, copy, 1600, 6)

    rec.beat(4, 'the list')
    const expired = page.getByRole('radio', { name: /^Expired/ }).first()
    await moveTo(page, expired); await callout(page, expired.locator('xpath=..'), 1600, 6)
    await click(page, expired)
    await S(1.5)
    const fresh = page.getByRole('button', { name: /New link/ }).first()
    if (await fresh.count()) { await moveTo(page, fresh); await callout(page, fresh, 1400, 6) }
    await click(page, page.getByRole('radio', { name: /^Pending/ }).first())
    await S(1)

    rec.beat(5, 'add a user')
    await click(page, tab('Users'))
    await S(1)
    await click(page, page.getByRole('button', { name: /^Add user/ }).first())
    await S(1)
    await click(page, page.getByPlaceholder('teammate@example.com').first())
    await type(page, NEW_USER.email)
    await click(page, page.getByPlaceholder('At least 6 characters').first())
    await page.keyboard.type('northwind-start-26', { delay: 40 })
    await click(page, page.getByPlaceholder('Defaults to the email name').first())
    await type(page, NEW_USER.name)
    const choose = page.getByText(/They choose their own password at first sign-in/).first()
    await moveTo(page, choose); await callout(page, choose.locator('xpath=..'), 1800, 6)
    await click(page, page.getByRole('button', { name: /^Create user/ }).first())
    await page.getByText(NEW_USER.email).first().waitFor({ timeout: 20000 })
    await S(1.5)

    rec.beat(6, 'the waitlist')
    await click(page, tab('Waitlist'))
    await S(1.5)
    const kiosk = page.getByText(/Approve them into kiosk mode/).first()
    await moveTo(page, kiosk); await callout(page, kiosk.locator('xpath=..'), 1600, 6)
    // The applicants are made up: approve without an email.
    const via = page.locator('#waitlist-via')
    await moveTo(page, via); await callout(page, via.locator('xpath=..'), 1600, 6)
    await via.selectOption('none')
    await S(0.8)
    // Each application's row: the buttons next to its name.
    const row = (name) => page.locator('div').filter({ hasText: name }).filter({ has: page.getByRole('button', { name: /^Reject$/ }) }).last()
    const freja = row('Freja Nielsen')
    await moveTo(page, freja.getByText('Freja Nielsen').first()); await callout(page, freja, 1800, 6)
    await click(page, freja.getByRole('button', { name: /^Approve$/ }))
    await S(2.5)
    page.once('dialog', (d) => d.accept())
    await click(page, row('Lars Petersen').getByRole('button', { name: /^Reject$/ }))
    await S(2)

    rec.beat(7, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
