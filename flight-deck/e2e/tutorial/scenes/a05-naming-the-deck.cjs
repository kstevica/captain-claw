// Admin video · Chapter 5 · Naming the deck, and what every agent knows.
// Beats follow docs/tutorial/admin/05-naming-the-deck/script.md. On the admin
// deck after Chapter 4. Setup clears any branding and deck-wide text a take
// before left, so each take starts from the defaults.

const path = require('path')

const LOGO = path.join(__dirname, '..', 'assets', 'northwind-logo.svg')
const COMPANY = 'Northwind Advisory is a small consultancy in Aarhus. We write public tenders and run operations reviews '
  + 'for municipalities and logistics companies in Denmark and Sweden. Clients expect plain, careful writing.'
const EVERYONE = 'Write in British English. Never quote prices or day rates outside Northwind.'

module.exports = {
  title: 'Naming the deck',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    await api('PUT', '/fd/admin/config', { instance_name: 'Captain', instance_description: 'Agent Management Console' })
    await api('DELETE', '/fd/admin/branding/logo').catch(() => {})
    await api('PUT', '/fd/admin/profile-defaults', { company: '', instructions: '' }).catch(() => {})
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/overview')
    await page.getByText('Set up the deck').first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const replace = async (loc, text) => {
      await click(page, loc)
      await page.keyboard.press('ControlOrMeta+A')
      await type(page, text)
    }

    rec.beat(1, 'name the deck')
    const step = page.getByText('Name the deck', { exact: true }).first()
    await step.scrollIntoViewIfNeeded()
    await moveTo(page, step); await callout(page, step.locator('xpath=ancestor::*[2]'), 1600, 6)
    await click(page, step)
    await page.getByText('Instance name').first().waitFor()
    await S(1.5)

    rec.beat(2, 'branding')
    await page.locator('input[type=file]').first().setInputFiles(LOGO)
    await S(2)
    await replace(page.getByText('Instance name').first().locator('xpath=following::input[1]'), 'Northwind Advisory')
    await replace(page.getByText('Short description').first().locator('xpath=following::textarea[1]'), 'Our agents, for tenders and client work')
    await S(0.6)
    await click(page, page.getByRole('button', { name: /^Save$/ }).first())
    await S(1.5)
    const powered = page.getByText(/Powered by Captain. on the sign-in page/).first()
    await moveTo(page, powered); await callout(page, powered.locator('xpath=ancestor::*[2]'), 1800, 6)

    rec.beat(3, 'the sign-in page')
    await click(page, page.getByRole('button', { name: 'Sign out' }).first())
    await page.locator('input[type=email]').waitFor()
    await S(4)
    await click(page, page.locator('input[type=email]'))
    await type(page, lib.PEOPLE.admin.email)
    await click(page, page.locator('input[type=password]'))
    await page.keyboard.type(lib.PEOPLE.admin.password, { delay: 40 })
    await click(page, page.locator('button[type=submit]'))
    await page.waitForURL(/\/console\//, { timeout: 30000 })
    await S(1.5)

    rec.beat(4, 'what every agent knows')
    await page.goto(lib.BASE + '/console/settings')
    const company = page.getByLabel('Company', { exact: true }).first()
    await company.waitFor()
    await company.scrollIntoViewIfNeeded()
    await S(1)
    await click(page, company)
    await page.keyboard.type(COMPANY, { delay: 8 })
    await click(page, page.getByLabel('Instructions for everyone').first())
    await type(page, EVERYONE)
    await S(0.6)
    await click(page, page.getByRole('button', { name: /^Save defaults$/ }).first())
    const saved = page.getByText(/^Saved — /).first()
    await saved.waitFor({ timeout: 20000 })
    await moveTo(page, saved); await callout(page, saved, 1800, 6)

    rec.beat(5, 'what members see')
    await click(page, page.getByRole('button', { name: /Switch to user view/ }).last())
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await S(1)
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(1)
    await click(page, page.getByRole('button', { name: /^Profile/ }).first())
    await S(1.5)
    await click(page, page.getByRole('tab', { name: /Deck-wide/ }).or(page.getByRole('button', { name: /^Deck-wide/ })).first())
    await S(1.5)
    const ro = page.getByText('Instructions for everyone').last()
    await moveTo(page, ro); await callout(page, ro.locator('xpath=ancestor::*[3]'), 2400, 6)
    const hint = page.getByText(/To change them/).first()
    if (await hint.count()) { await moveTo(page, hint); await callout(page, hint, 1800, 6) }
    await page.keyboard.press('Escape')
    await S(0.8)
    await page.keyboard.press('Escape').catch(() => {})
    await click(page, page.getByRole('button', { name: 'Switch to admin view' }).first())
    await page.getByText('Admin view', { exact: true }).first().waitFor()
    await S(1.5)

    rec.beat(6, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
