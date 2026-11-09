// Admin video · Bonus B1 · Connecting decks with BotPort. Beats follow
// docs/tutorial/admin/b1-botport/script.md.
//
// Needs partner.sh beside run.sh: a local BotPort hub with Northwind and
// Lindqvist Logistics added, Lindqvist's deck connected and sharing its Route
// Planner, and Northwind's join code in .run/botport/northwind.join. setup
// takes this deck off the hub and back to nothing exposed, so it can be retaken.

const fs = require('fs')
const path = require('path')

const JOIN = path.join(__dirname, '..', '.run', 'botport', 'northwind.join')

module.exports = {
  title: 'Connecting decks with BotPort',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    if (!fs.existsSync(JOIN)) throw new Error('No join code: start partner.sh first')
    await api('PUT', '/fd/botport/config', {
      enabled: false, url: '', deck_name: '', key: '', clear_secret: true, expose: [], accept_from: ['*'],
      allow_outbound: true, max_concurrent: 4, max_inbound_timeout: 900, deny_tools: [],
    })
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/network')
    await page.getByText('Join code', { exact: true }).first().waitFor()
    await lib.sleep(1500)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep, type } = lib
    const S = (n) => sleep(n * 1000)
    const card = (title) => page.getByText(title, { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded")][1]')
    // The status pill (not the "Connected" field under it); a saved change reconnects the link.
    const live = () => card('Status').locator('span').filter({ hasText: /^Connected$/ }).first().waitFor({ timeout: 45000 })

    rec.beat(1, 'off the network'); await S(2)
    const status = card('Status')
    await moveTo(page, status); await callout(page, status, 2200, 6)

    rec.beat(2, 'the join code')
    const join = page.getByLabel('Join code')
    await click(page, join)
    await join.fill(fs.readFileSync(JOIN, 'utf8').trim())
    const filled = page.getByText(/^Filled in for/).first()
    await filled.waitFor()
    await S(1)
    await moveTo(page, filled); await callout(page, filled.locator('xpath=ancestor::*[contains(@class,"rounded-xl")][1]'), 2400, 6)
    const on = page.getByRole('switch', { name: 'Connect to BotPort' })
    if ((await on.getAttribute('aria-checked')) !== 'true') await click(page, on)
    const hub = page.getByPlaceholder('ws://host:23180/ws')
    await hub.scrollIntoViewIfNeeded()
    await moveTo(page, hub); await callout(page, hub.locator('xpath=ancestor::*[contains(@class,"space-y")][1]'), 1800, 6)
    const save = card('Connection').getByRole('button', { name: /^Save$/ })
    await click(page, save)
    await page.mouse.move(1100, 500); await page.mouse.wheel(0, -4000)
    await live()
    await S(1.2)

    rec.beat(3, 'connected')
    await moveTo(page, card('Status')); await callout(page, card('Status'), 2600, 6)

    rec.beat(4, 'exposed agents')
    const exposed = card('Exposed agents')
    await exposed.scrollIntoViewIfNeeded()
    await page.mouse.wheel(0, 200)
    await S(1)
    const research = exposed.getByRole('checkbox').nth(0)
    await click(page, research)
    await S(0.5)
    await moveTo(page, research); await callout(page, research.locator('xpath=ancestor::*[contains(@class,"rounded")][1]'), 1800, 4)
    await click(page, page.getByRole('radio', { name: 'Only these decks' }).or(page.getByRole('button', { name: 'Only these decks' })).first())
    const decks = page.getByPlaceholder('deck-a, deck-b')
    await click(page, decks)
    await type(page, 'lindqvist')
    const atOnce = page.getByText('Remote tasks at once', { exact: true }).first().locator('xpath=following::input[1]')
    await click(page, atOnce)
    await page.keyboard.press('ControlOrMeta+a'); await type(page, '2')
    const longest = page.getByText(/^Longest remote task/).first().locator('xpath=following::input[1]')
    await click(page, longest)
    await page.keyboard.press('ControlOrMeta+a'); await type(page, '600')
    const deny = page.getByPlaceholder('shell, scripts, write, edit')
    await click(page, deny)
    await type(page, 'shell, scripts')
    await S(0.6)
    await callout(page, deny.locator('xpath=ancestor::*[contains(@class,"rounded")][1]'), 1600, 6)
    await click(page, exposed.getByRole('button', { name: /^Save$/ }))
    await S(1)
    await live()
    await S(1)

    rec.beat(5, 'the network')
    const network = card('Network')
    await network.scrollIntoViewIfNeeded()
    await page.mouse.wheel(0, 150)
    const partner = network.getByText(/lindqvist/i).first()
    await partner.waitFor({ timeout: 30000 })
    await S(1)
    await moveTo(page, partner); await callout(page, network, 3000, 6)

    rec.beat(6, 'activity')
    const activity = card('Activity')
    await activity.scrollIntoViewIfNeeded()
    await S(0.8)
    await moveTo(page, activity.getByText('Done for others', { exact: true })); await callout(page, activity, 2600, 6)

    rec.beat(7, 'recap')
    await moveTo(page, [1100, 500])
    await S(4)
  },
}
