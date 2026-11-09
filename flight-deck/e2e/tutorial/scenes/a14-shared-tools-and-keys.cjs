// Admin video · Chapter 14 · Shared tools and keys. Beats follow
// docs/tutorial/admin/14-shared-tools-and-keys/script.md.
//
// run.sh serves the tender portal's MCP server (demo_mcp.py, HTTP) and puts the
// handbook's stdio server on the deck's PATH (bin/northwind-handbook-mcp). The
// Jev and Soniox keys typed here are demo values that fake_apis.py accepts.
// setup puts back what a take changes: the tender portal Lena's own, private;
// no handbook server; no team keys. The confirm box Share with everyone opens
// is the browser's own, which the recording doesn't show.

const TENDERS = { name: 'tenders', transport: 'http', url: 'http://tenders.northwind.localhost:26993/mcp', enabled: true }

module.exports = {
  title: 'Shared tools and keys',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    const listed = await api('GET', '/fd/mcp/servers')
    const servers = Array.isArray(listed) ? listed : listed.servers || []
    if (servers.some((s) => s.name === 'handbook')) await api('DELETE', '/fd/mcp/servers/handbook')
    const tenders = servers.find((s) => s.name === 'tenders')
    if (!tenders) await api('POST', '/fd/mcp/servers', { ...TENDERS, deck_wide: false })
    else if (tenders.deck_wide) await api('POST', '/fd/mcp/servers/tenders/sharing', { deck_wide: false })
    await api('POST', '/fd/mcp/servers/tenders/test').catch(() => {})
    await api('DELETE', '/fd/jev/shared-key').catch(() => {})
    await api('DELETE', '/fd/soniox/shared-key').catch(() => {})
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/connections')
    await page.getByText('MCP servers', { exact: true }).first().waitFor()
    await lib.sleep(1500)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep, type } = lib
    const S = (n) => sleep(n * 1000)
    // The deck-wide card: "MCP servers" / "Jev team key" / "Soniox team key" and what's under it.
    const shareCard = (title) => page.locator('div.rounded-md.space-y-2', { hasText: title }).first()

    rec.beat(1, 'share an mcp server')
    await click(page, page.getByText('MCP servers', { exact: true }).first())
    const card = shareCard('MCP servers')
    const share = card.getByRole('button', { name: /^Share with everyone$/ })
    await share.waitFor()
    await S(1.2)
    await moveTo(page, share); await callout(page, card, 2400, 6)
    page.once('dialog', (d) => d.accept())
    await click(page, share)
    await card.getByText(/^Shared with everyone · 1 server/).waitFor({ timeout: 15000 })
    await S(1)
    await callout(page, card, 2200, 6)

    rec.beat(2, 'deck-wide')
    const row = page.locator('div.rounded-md', { has: page.getByText('tenders', { exact: true }) }).filter({ hasText: 'tools discovered' }).first()
      .or(page.locator('div.rounded-md', { has: page.getByText('tenders', { exact: true }) }).last())
    await row.scrollIntoViewIfNeeded()
    const badge = row.getByText('Deck-wide', { exact: true }).first()
    await badge.waitFor({ timeout: 15000 })
    await moveTo(page, badge); await callout(page, row, 2600, 4)

    rec.beat(3, 'a stdio server')
    await click(page, page.getByRole('button', { name: /^Add MCP server$/ }).first())
    await page.getByText('Add MCP server', { exact: true }).last().waitFor()
    await S(0.8)
    await click(page, page.getByRole('button', { name: 'stdio', exact: true }))
    await click(page, page.getByPlaceholder('mymcp'))
    await type(page, 'handbook')
    await click(page, page.getByPlaceholder('uvx'))
    await type(page, 'northwind-handbook-mcp')
    await S(0.5)
    const everyone = page.getByText(/^Share with everyone on this deck/).first()
    await moveTo(page, everyone); await callout(page, everyone.locator('xpath=..'), 1800, 6)
    await click(page, everyone.locator('xpath=preceding-sibling::input[1]'))
    await S(0.5)
    await click(page, page.getByRole('button', { name: /^Save server$/ }))
    const handbook = page.locator('div.rounded-md', { has: page.getByText('handbook', { exact: true }) }).last()
    await handbook.getByText('Deck-wide', { exact: true }).waitFor({ timeout: 20000 })
    await S(0.8)
    // A new server starts the first time it's used: Test starts it and lists its tools.
    await click(page, handbook.getByRole('button', { name: /Test/ }))
    await handbook.getByText(/^Probe ok — \d+ tools?/).waitFor({ timeout: 20000 })
    await S(0.8)
    await moveTo(page, handbook); await callout(page, handbook, 2800, 4)

    rec.beat(4, 'jev team key')
    await click(page, page.getByText('Jev', { exact: true }).first())
    const jev = shareCard('Jev team key')
    await jev.waitFor()
    await S(1)
    await click(page, jev.getByPlaceholder(/^Jev API key/))
    await type(page, 'jev-northwind-demo-2026', { cps: 22 })
    await click(page, jev.getByRole('button', { name: /^Share$/ }))
    await jev.getByText(/^Shared ·/).waitFor({ timeout: 15000 })
    await S(0.8)
    await moveTo(page, jev.getByText(/^Shared ·/)); await callout(page, jev, 2800, 6)

    rec.beat(5, 'soniox team key')
    await click(page, page.getByText('Soniox', { exact: true }).first())
    const soniox = shareCard('Soniox team key')
    await soniox.waitFor()
    await S(1)
    await click(page, soniox.getByPlaceholder(/^Soniox API key/))
    await type(page, 'soniox-northwind-demo-2026', { cps: 22 })
    await click(page, soniox.getByRole('button', { name: /^Share$/ }))
    await soniox.getByText(/^Shared ·/).waitFor({ timeout: 15000 })
    await S(0.8)
    await moveTo(page, soniox.getByText(/^Shared ·/)); await callout(page, soniox, 2800, 6)

    rec.beat(6, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
