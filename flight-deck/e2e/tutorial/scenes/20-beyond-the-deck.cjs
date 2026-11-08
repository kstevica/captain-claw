// Chapter 20 · Captain beyond the deck. Beats follow
// docs/tutorial/user/20-beyond-the-deck/script.md. The deck's side of each:
// the Chrome and Mac apps' setup, Agent access for Claude (a token for this
// throwaway deck), an MCP server's form, and a system's link. The extension,
// the Mac app, Claude and a voice device themselves aren't filmed.

module.exports = {
  title: 'Captain beyond the deck',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const tab = (name) => page.getByRole('tab', { name: new RegExp(name) }).or(page.getByRole('button', { name: new RegExp('^' + name) })).first()

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'chrome and mac')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(1)
    await click(page, page.getByRole('button', { name: /^Connections/ }).first())
    await S(1.5)
    await click(page, tab('Browser'))
    await S(2)
    const chrome = page.getByText('Captain for Chrome', { exact: true }).first()
    await moveTo(page, chrome); await callout(page, chrome.locator('xpath=ancestor::*[3]'), 3000, 6)
    const mac = page.getByText('Captain for Mac', { exact: true }).first()
    await mac.scrollIntoViewIfNeeded()
    await moveTo(page, mac); await callout(page, mac.locator('xpath=ancestor::*[2]'), 3000, 6)

    rec.beat(3, 'agent access for claude')
    await click(page, tab('MCP Servers'))
    await S(1.5)
    await click(page, page.getByText('Agent access for Claude (MCP)').first())
    await S(2)
    const desktop = page.getByText(/Claude Desktop \/ claude\.ai/).first()
    await moveTo(page, desktop); await callout(page, desktop.locator('xpath=..'), 2400, 6)
    const cli = page.getByText(/Claude Code \(CLI\)/).first()
    await moveTo(page, cli); await callout(page, cli.locator('xpath=..'), 2400, 6)
    await click(page, page.getByPlaceholder(/Token name/))
    await type(page, 'my-laptop')
    await S(0.5)
    await click(page, page.getByRole('button', { name: /Generate token/ }))
    await S(3)

    rec.beat(4, 'an mcp server')
    await click(page, page.getByRole('button', { name: /Add MCP server/ }))
    await S(1.5)
    await click(page, page.getByPlaceholder('mymcp'))
    await type(page, 'docs')
    await click(page, page.getByPlaceholder('https://example.com/mcp'))
    await type(page, 'https://docs.example.com/mcp')
    await S(1)
    const allowed = page.getByText('Allowed agents', { exact: true }).first()
    await moveTo(page, allowed); await callout(page, allowed.locator('xpath=ancestor::*[2]'), 2400, 6)
    await S(1)

    rec.beat(5, 'systems')
    await click(page, tab('Systems'))
    await S(1.5)
    const how = page.getByText('How a system connects', { exact: true }).first()
    await moveTo(page, how); await callout(page, how.locator('xpath=..'), 2600, 6)
    await click(page, page.getByRole('button', { name: /New link/ }))
    await S(1.5)
    await click(page, page.getByPlaceholder('e.g. Acme CRM'))
    await type(page, 'Shop orders')
    await click(page, page.getByPlaceholder(/^e\.g\. For each new lead/))
    await type(page, 'For each new order, check the stock table and reply with the delivery date.')
    await S(1)
    const make = page.getByRole('button', { name: /^(Create|Make|Add|Save)( the)? link|^Create$|^Save$/ }).last()
    if (await make.count()) {
      await click(page, make)
      await S(3)
    }

    rec.beat(6, 'recap')
    await moveTo(page, [1100, 600])
    await S(5)
  },
}
