// Chapter 3 · Finding your way around. Beats follow
// docs/tutorial/user/03-finding-your-way/script.md (rec.beat ids = row numbers).

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const row = (name) => `button[title="Chat with ${name}"]`

async function send(page, lib, agent, text) {
  await page.locator(row(agent)).first().click()
  const box = page.locator(CHAT_INPUT).first()
  await box.waitFor()
  await box.fill(text)
  await box.press('Enter')
  await lib.sleep(800)
}

module.exports = {
  title: 'Finding your way around',
  settings: { guide: false },

  // Off camera: one agent busy (amber), one with a reply waiting (blue), the
  // Research Assistant's chat open.
  async before({ page, lib }) {
    await page.locator(row('Research Assistant')).first().waitFor()
    await send(page, lib, 'Proposal Writer', 'Draft a two-line intro for the Lindqvist proposal.')
    await send(page, lib, 'Inbox Assistant', "Anything urgent in this morning's mail?")
    await page.locator(row('Research Assistant')).first().click()
    await lib.sleep(6000)  // the Proposal Writer's reply lands while another chat is open
    await page.mouse.move(1100, 560)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(1, 'the whole view'); await S(8)

    rec.beat(2, 'agents column')
    await moveTo(page, row('Inbox Assistant'), { offset: [-40, 0] })
    await moveTo(page, row('Research Assistant'), { offset: [-40, 0], speed: 0.8 })
    await S(6)

    rec.beat(3, 'state dots')
    for (const name of ['Research Assistant', 'Inbox Assistant', 'Proposal Writer']) {
      await callout(page, page.locator(row(name)).first().locator('span').first(), 2600, 6)
    }
    await S(2)

    rec.beat(4, 'open Proposal Writer')
    await click(page, row('Proposal Writer'), { offset: [-30, 0] })
    await S(5)

    rec.beat(5, 'power switch')
    const power = page.getByRole('switch', { name: 'Research Assistant power' })
    await moveTo(page, power)
    await callout(page, power, 4000, 6)
    await S(5)

    rec.beat(6, 'the Line')
    const line = page.locator('button[title^="Line"]').first()
    await moveTo(page, line)
    await callout(page, line, 2500)
    await click(page, line)
    await S(5)
    // Its close button, not Escape: after Escape the bell needs two clicks (a deck bug, noted).
    await click(page, page.getByRole('dialog').getByRole('button', { name: /close/i }).first()); await S(1)

    rec.beat(7, 'the bell')
    const bell = page.locator('button[title="Notifications"]').first()
    await click(page, bell)
    await S(5)
    await click(page, bell); await S(1)  // Escape doesn't close the bell (a deck bug, noted)

    rec.beat(8, 'the tiles')
    for (const label of ['Taskboard', 'Scheduled tasks', 'File library', 'Data library', 'Shared folders']) {
      const tile = page.locator(`button[title^="${label}"]`).first()
      await moveTo(page, tile)
      await callout(page, tile, 2400, 4)
    }
    await S(2)

    rec.beat(9, 'Settings')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(8)
    await page.keyboard.press('Escape'); await S(1)

    rec.beat(10, 'Info')
    await click(page, page.locator('button[aria-label="Info"]').first())
    await S(3)
    await page.mouse.wheel(0, 500); await S(3)
    await page.mouse.wheel(0, 500); await S(3)
    await page.keyboard.press('Escape'); await S(1)

    rec.beat(11, 'fold the column')
    await click(page, page.locator('button[title="Hide agents"]').first())
    await S(3)
    await click(page, page.locator('button[title="Show agents"]').first())
    await S(2)

    rec.beat(12, 'dark and light')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    const theme = page.getByRole('dialog').locator('button, [role=switch]').filter({ hasText: 'Dark theme' }).first()
    await click(page, theme)
    await S(2.5)
    await click(page, theme)
    await S(1.5)
    await page.keyboard.press('Escape')

    rec.beat(13, 'wrap')
    await moveTo(page, [1100, 560])
    await S(5)
  },
}
