// Admin video · Chapter 15 · Crew and custom tools for the team. Beats follow
// docs/tutorial/admin/15-crew-and-custom-tools/script.md.
//
// setup takes Elif off Crew and runs seed_custom_tool.py: Jonas's tool
// "Working days left", published and offered to everybody, waits for the admin,
// with Custom tools switched off so the take turns them on.

const path = require('path')
const { execFileSync } = require('child_process')

const HERE = path.join(__dirname, '..')

module.exports = {
  title: 'Crew and custom tools for the team',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api, lib }) {
    const { users } = await api('GET', '/fd/admin/users?limit=1000')
    const elif = users.find((u) => u.email === 'elif@northwind.example.com')
    await api('PUT', `/fd/admin/users/${elif.id}`, { crew: { approved: false, harnesses: [], max_parallel: 2, terminal: false } })
    execFileSync('python3', [path.join(HERE, 'seed_custom_tool.py'), lib.BASE, path.join(HERE, '.run', 'fd-data')], { stdio: 'inherit' })
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/users')
    await page.getByPlaceholder('Search by name or email').first().waitFor()
    await lib.sleep(1500)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(1, 'crew for a member')
    await click(page, page.getByRole('button', { name: /Elif Demir/ }).first())
    const crew = page.getByRole('checkbox', { name: /Crew — coding agents run for them/ })
    await crew.waitFor()
    await crew.scrollIntoViewIfNeeded()
    await S(0.8)
    await click(page, crew)
    const clis = page.getByRole('checkbox', { name: 'Claude Code' }).locator('xpath=ancestor::div[1]')
    await clis.waitFor()
    await S(0.6)
    await moveTo(page, clis); await callout(page, clis, 2000, 6)
    const terminal = page.getByRole('checkbox', { name: /^Terminal/ })
    await moveTo(page, terminal); await callout(page, terminal.locator('xpath=ancestor::label[1]'), 1800, 4)
    const warning = page.getByText(/^Their coding agents run commands on this server/).first().locator('xpath=ancestor::div[1]')
    await moveTo(page, warning); await callout(page, warning, 2600, 4)
    await click(page, page.getByRole('checkbox', { name: /I trust Elif Demir with this server/ }))
    await S(0.5)
    await click(page, page.getByRole('button', { name: /^Save Changes$/ }).first())
    await page.getByRole('checkbox', { name: /I trust Elif Demir/ }).waitFor({ state: 'detached', timeout: 15000 }).catch(() => {})
    await S(1.5)

    rec.beat(2, 'custom tools on')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    const title = page.getByText('Custom tools', { exact: true }).first()
    await title.waitFor()
    await title.scrollIntoViewIfNeeded()
    await page.mouse.move(1100, 600); await page.mouse.wheel(0, 250)
    await S(1)
    const card = title.locator('xpath=ancestor::*[contains(@class,"rounded")][1]')
    const sandboxLine = page.getByText(/^This host has (no )?sandbox/).first()
    await moveTo(page, sandboxLine); await callout(page, sandboxLine, 2000, 4)
    const on = page.getByRole('switch', { name: 'Custom tools' })
    await click(page, on)
    await page.waitForFunction(() => document.querySelector('[role=switch][aria-label="Custom tools"]')?.getAttribute('aria-checked') === 'true', null, { timeout: 15000 }).catch(() => {})
    await S(1)
    const approval = page.getByText('Approve tools shared with everybody', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"flex")][2]')
    await moveTo(page, approval); await callout(page, approval, 2400, 4)
    const sandbox = page.getByText('Run tools only in the sandbox', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"flex")][2]')
    await moveTo(page, sandbox); await callout(page, sandbox, 2200, 4)
    await callout(page, card, 1200, 6)

    rec.beat(3, 'approve a tool')
    await click(page, page.getByText('Switch to user view').first())
    await page.getByRole('button', { name: /^Settings/ }).first().waitFor({ timeout: 30000 })
    await S(1.5)
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    const tile = page.getByRole('button', { name: /^Custom tools/ }).first()
    await tile.waitFor()
    await S(0.8)
    await click(page, tile)
    const tab = page.getByRole('radio', { name: /^Approvals/ }).or(page.getByRole('button', { name: /^Approvals/ })).first()
    await tab.waitFor({ timeout: 20000 })
    await S(1)
    await click(page, tab)
    const offer = page.getByText('Working days left', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded")][1]')
    await offer.waitFor()
    await S(1)
    await moveTo(page, offer); await callout(page, offer, 3200, 6)
    await click(page, page.getByRole('button', { name: /^Approve$/ }).first())
    await page.getByText('Nothing waits for approval', { exact: true }).first().waitFor({ timeout: 15000 })
    await S(1.5)

    rec.beat(4, 'recap')
    await moveTo(page, [1100, 500])
    await S(4)
  },
}
