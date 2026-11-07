// Chapter 21 · Your profile and account. Beats follow
// docs/tutorial/user/21-profile-and-account/script.md. Needs TUTORIAL_KEY_FILE:
// Fill it in for me drafts on the team's real model.

const fs = require('fs')
const path = require('path')

const FILES = path.join(__dirname, '..', '.run', 'files')
const ONE_PAGER = `# Northwind Advisory

Northwind Advisory is a 40-person operations and pricing consultancy based in
Copenhagen, working with logistics, retail and public-sector clients across the
Nordics and Central Europe. We run route reviews, pricing studies and tender
responses, and we're known for short, evidence-led reports.

## Maya Novak, Senior Consultant

Maya leads pricing and tender work. She writes proposals, prices bids and
briefs clients. She prefers short bullet points over long prose, British
English, and sources cited for every number. Meetings are Tuesday to Thursday;
Mondays are for writing.
`

module.exports = {
  title: 'Your profile and account',
  settings: { guide: false },

  async setup({ lib }) {
    fs.mkdirSync(FILES, { recursive: true })
    fs.writeFileSync(path.join(FILES, 'northwind-one-pager.md'), ONE_PAGER)
    const admin = await lib.apiAs('admin')
    await admin('PUT', '/fd/admin/profile-defaults', {
      company: 'Northwind Advisory: operations and pricing consultancy, Copenhagen. Clients in logistics, retail and the public sector.',
      instructions: 'Write in British English. Never send anything to a client without a person approving it. Cite a source for every number.',
    })
  },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(1500)
    await page.mouse.move(1100, 600)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const dlg = () => page.getByRole('dialog').last()
    const openSettings = async () => {
      await click(page, page.getByRole('button', { name: /^Settings/ }).first())
      await S(1)
    }

    rec.beat(1, 'the user view'); await S(5)

    rec.beat(2, 'profile')
    await openSettings()
    await click(page, dlg().getByText('Profile', { exact: true }).first())
    await page.getByText('Who you are').first().waitFor()
    await S(5)

    rec.beat(3, 'the basics')
    await click(page, page.locator('input[placeholder="The name it goes by"]').first())
    await type(page, 'Northwind Advisory')
    await S(0.8)
    const chooser = page.waitForEvent('filechooser')
    await click(page, page.getByRole('button', { name: 'Upload' }).first())
    await (await chooser).setFiles(path.join(FILES, 'northwind-one-pager.md'))
    await S(3)

    rec.beat(4, 'save details')
    await click(page, page.getByRole('button', { name: 'Save details' }).first())
    await S(2)

    rec.beat(5, 'fill it in for me')
    const fill = page.getByText('Fill it in for me').first()
    await fill.scrollIntoViewIfNeeded()
    await callout(page, fill, 1800, 10)
    await click(page, page.getByRole('button', { name: /Research and draft/ }).first())
    await S(3)

    rec.beat(6, 'the drafts')
    await page.getByRole('button', { name: 'Use this' }).first().waitFor({ timeout: 240000 })
    await S(2)
    await page.mouse.wheel(0, 400); await S(3)

    rec.beat(7, 'use them, save')
    const all = page.getByRole('button', { name: 'Use all three' }).first()
    if (await all.count()) { await callout(page, all, 1200, 6); await click(page, all) }
    else await click(page, page.getByRole('button', { name: 'Use this' }).first())
    await S(2)
    const save = page.getByRole('button', { name: /^Save$/ }).last()
    await save.scrollIntoViewIfNeeded()
    await click(page, save)
    await S(2.5)

    rec.beat(8, 'what your agents receive')
    const receive = page.getByText('What your agents receive').first()
    await receive.scrollIntoViewIfNeeded()
    await callout(page, receive, 1500, 8)
    await click(page, page.getByRole('button', { name: 'full', exact: true }).first())  // lowercase in the DOM, capitalised by CSS
    await S(4)

    rec.beat(9, 'deck-wide')
    await page.mouse.wheel(0, -3000); await S(0.8)
    await click(page, page.getByRole('button', { name: /Deck-wide/ }).or(page.getByRole('tab', { name: /Deck-wide/ })).first())
    await S(5)

    rec.beat(10, 'password')
    await click(page, page.getByRole('button', { name: /^Password/ }).or(page.getByRole('tab', { name: /Password/ })).first())
    await S(2)
    const out = page.getByText(/Sign out my other devices/).first()
    if (await out.count()) { await moveTo(page, out); await callout(page, out, 2500, 8) }
    await S(2)

    rec.beat(11, 'info')
    await page.keyboard.press('Escape'); await S(0.8)
    if (await page.getByRole('dialog').count()) { await page.keyboard.press('Escape'); await S(0.6) }
    await click(page, page.locator('button[aria-label="Info"]').first())
    await S(2)
    const account = page.getByText('Your account').first()
    if (await account.count()) { await moveTo(page, account); await callout(page, account, 2200, 10) }
    await page.mouse.wheel(0, 500); await S(2.5)
    await page.mouse.wheel(0, 500); await S(2.5)

    rec.beat(12, 'your own AI keys')
    await page.keyboard.press('Escape'); await S(0.8)
    await openSettings()
    await click(page, dlg().getByText('Your own AI keys').first())
    await S(2)
    const add = page.getByRole('button', { name: 'Add key' }).first()
    if (await add.count()) { await click(page, add); await S(3) }
    await page.keyboard.press('Escape'); await S(0.8)
    if (await page.getByRole('dialog').count()) { await page.keyboard.press('Escape'); await S(0.6) }

    rec.beat(13, 'sign out')
    await openSettings()
    await click(page, dlg().getByText('Sign out', { exact: true }).first())
    await page.locator('input[type=email]').first().waitFor({ timeout: 20000 })
    await S(3)
  },
}
