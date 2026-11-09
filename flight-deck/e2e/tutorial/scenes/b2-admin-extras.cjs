// Admin video · Bonus B2 · Admin-only extras in the user view, first take: a
// folder from the server, and the admin's own Crew. Beats follow
// docs/tutorial/admin/b2-admin-extras/script.md (1–4); Captain Swarm is the
// second take (b2b, the Android app).
//
// Needs /Users/Shared/Northwind (Templates, Tender archive), a neutral folder on
// this machine, so no home folder shows. setup takes back an earlier take's link.

const FOLDER = '/Users/Shared/Northwind'

module.exports = {
  title: 'Admin-only extras',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    for (const name of ['Northwind', 'northwind']) await api('DELETE', `/fd/vfs/links/${name}`).catch(() => {})
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/overview')
    await page.getByText('Switch to user view').first().waitFor()
    await lib.sleep(1200)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep, type } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(1, 'the user view')
    await click(page, page.getByText('Switch to user view').first())
    await page.getByRole('button', { name: 'Folders', exact: true }).first().waitFor({ timeout: 30000 })
    await S(2)

    rec.beat(2, 'link a folder')
    await click(page, page.getByRole('button', { name: 'Folders', exact: true }).first())
    const link = page.getByRole('button', { name: /^Link a folder/ }).first()
    await link.waitFor()
    await S(1)
    await moveTo(page, link); await callout(page, link, 1600, 4)
    await click(page, link)
    const path = page.getByPlaceholder('/Users/you/Documents/Reports')
    await path.waitFor()
    await S(0.8)
    await click(page, path)
    await type(page, FOLDER)
    await click(page, page.getByRole('button', { name: /^Browse$/ }))
    const tree = page.getByText('Tender archive', { exact: true }).first()
    await tree.waitFor()
    await S(0.8)
    await moveTo(page, tree); await callout(page, tree.locator('xpath=ancestor::ul[1]'), 1800, 4)
    await click(page, page.getByRole('button', { name: /^Use this folder$/ }))
    // The name comes from the folder's: "Northwind", reached as vfs:northwind/.
    await page.getByPlaceholder('reports', { exact: true }).waitFor()
    await S(0.6)
    const readOnly = page.getByRole('button', { name: /^Read only/ })
    await click(page, readOnly)
    await moveTo(page, page.getByText(/^Your agents reach it as vfs:/).first())
    await callout(page, readOnly.locator('xpath=..'), 1800, 4)
    await click(page, page.getByRole('button', { name: /Link folder$/ }))
    const linked = page.getByText(/^Linked folder ·/).first()
    await linked.waitFor({ timeout: 20000 })
    await S(1.5)
    await moveTo(page, linked); await callout(page, linked.locator('xpath=ancestor::div[2]'), 2400, 6)
    await page.keyboard.press('Escape').catch(() => {})
    await S(0.6)

    rec.beat(3, 'crew, as an admin')
    await click(page, page.getByRole('button', { name: 'Crew', exact: true }).first())
    await click(page, page.getByRole('button', { name: /^New task$/ }).first())
    const logins = page.getByText("Ready, on this computer's login").first().locator('xpath=ancestor::*[contains(@class,"grid")][1]')
    await logins.waitFor()
    await S(1)
    await moveTo(page, logins); await callout(page, logins, 2200, 6)
    const here = page.getByRole('radio', { name: 'A folder here' }).or(page.getByRole('button', { name: 'A folder here' })).first()
    await here.scrollIntoViewIfNeeded()
    await click(page, here)
    const where = page.getByPlaceholder('/path/to/a/git/repository')
    await where.waitFor()
    await S(0.6)
    await callout(page, where.locator('xpath=ancestor::fieldset[1]'), 2200, 6)
    await click(page, page.getByRole('button', { name: /^Cancel$/ }).last())
    await S(0.8)

    rec.beat(4, 'an app that runs')
    await click(page, page.getByRole('button', { name: /^Live sites/ }).first())
    await click(page, page.getByRole('button', { name: /Publish$/ }).first())
    await click(page, page.getByRole('radio', { name: /^One of your folders/ }).or(page.getByRole('button', { name: /^One of your folders/ })).first())
    const app = page.getByRole('button', { name: /^An app that runs/ }).first()
    await app.waitFor()
    await S(0.6)
    await click(page, app)
    await callout(page, app.locator('xpath=..'), 2600, 6)
    await page.keyboard.press('Escape')
    await S(1)

    rec.beat(5, 'recap')
    await moveTo(page, [1100, 500])
    await S(3)
  },
}
