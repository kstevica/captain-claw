// Admin video · Chapter 12 · Google and Microsoft for the team. Beats follow
// docs/tutorial/admin/12-google-microsoft/script.md. Needs TUTORIAL_GOOGLE_FILE
// (the existing OAuth client, decision A6): its ID and secret are filled in by
// the rig (the secret shows as dots; blur the ID in the edit). Setup removes the
// placeholder client run.sh made, so the form starts empty.

const fs = require('fs')

const SCOPES = ['Gmail (read)', 'Gmail (drafts + send)', 'Gmail (send)', 'Gmail (read + modify)', 'Calendar (read + write)']

module.exports = {
  title: 'Google and Microsoft for the team',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    if (!process.env.TUTORIAL_GOOGLE_FILE) throw new Error('TUTORIAL_GOOGLE_FILE is needed (decision A6)')
    await api('POST', '/fd/google/config', { clear: true })
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/connections')
    await page.getByText('For everyone', { exact: false }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const raw = JSON.parse(fs.readFileSync(process.env.TUTORIAL_GOOGLE_FILE, 'utf8'))
    const client = raw.web || raw.installed || raw

    rec.beat(1, 'connections'); await S(3)
    const list = page.getByText('For everyone', { exact: false }).first()
    await moveTo(page, list); await callout(page, list.locator('xpath=ancestor::*[2]'), 2000, 6)

    rec.beat(2, 'google: the client')
    await click(page, page.getByRole('button', { name: /^Google/ }).first())
    await page.getByText('Client ID', { exact: false }).first().waitFor()
    await S(1.5)
    const redirect = page.getByText(/Redirect URI/).first()
    await moveTo(page, redirect); await callout(page, redirect.locator('xpath=..'), 2200, 6)
    const id = page.getByPlaceholder('xxxxxx.apps.googleusercontent.com').first()
    await click(page, id)
    await id.fill(client.client_id)
    const secret = page.getByPlaceholder(/GOCSPX|leave blank to keep/).first()
    await click(page, secret)
    await secret.fill(client.client_secret)
    await S(1)

    rec.beat(3, 'scopes')
    const req = page.getByText('Requested scopes').first()
    await req.scrollIntoViewIfNeeded()
    await moveTo(page, req); await callout(page, req.locator('xpath=ancestor::*[2]'), 1800, 6)
    for (const label of SCOPES) {
      const box = page.locator('label').filter({ hasText: label }).first().locator('input[type=checkbox]')
      if (await box.count() && !(await box.isChecked())) { await click(page, box); await S(0.4) }
    }
    await S(0.8)
    const save = page.getByRole('button', { name: /Save credentials/ }).first()
    await save.scrollIntoViewIfNeeded()
    await click(page, save)
    await S(2.5)

    rec.beat(4, 'what members see')
    await click(page, page.getByRole('button', { name: /Switch to user view/ }).last())
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await S(1)
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(1)
    await click(page, page.getByRole('button', { name: /^Connections/ }).first())
    await S(1.2)
    await click(page, page.getByRole('tab', { name: /^Google/ }).first())
    await S(1.5)
    const ready = page.getByText(/already set up Google for everyone/).first()
    await moveTo(page, ready); await callout(page, ready.locator('xpath=..'), 2400, 6)
    await page.keyboard.press('Escape')
    await S(0.8)
    await page.keyboard.press('Escape').catch(() => {})
    await click(page, page.getByRole('button', { name: 'Switch to admin view' }).first())
    await page.getByText('Admin view', { exact: true }).first().waitFor()
    await S(1)

    rec.beat(5, 'microsoft')
    await page.goto(lib.BASE + '/console/connections')
    await click(page, page.getByRole('button', { name: /^Microsoft/ }).first())
    await page.getByText(/Application \(client\) ID/).first().waitFor()
    await S(1.2)
    const ms = page.getByText(/Application \(client\) ID/).first()
    await moveTo(page, ms); await callout(page, ms.locator('xpath=ancestor::*[3]'), 2400, 6)

    rec.beat(6, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
