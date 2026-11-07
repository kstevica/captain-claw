// Chapter 4 · Your first agent. Beats follow
// docs/tutorial/user/04-your-first-agent/script.md. Needs TUTORIAL_KEY_FILE:
// a new agent and Forge's plan run on the team's real model; the waits for
// them are long, and beats.json says where the edit can trim.

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'

module.exports = {
  title: 'Your first agent',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(1500)
    await page.mouse.move(1100, 600)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const picker = () => page.getByRole('dialog').filter({ hasText: 'Pick an archetype' }).first()
    const search = () => page.locator('input[placeholder^="Search by role"]').first()

    rec.beat(1, 'the user view'); await S(5)

    rec.beat(2, 'new agent')
    await click(page, page.getByRole('button', { name: 'New agent' }).first())
    await picker().waitFor()
    await S(4)

    rec.beat(3, 'the shelves')
    await moveTo(page, page.getByText('GENERALISTS', { exact: false }).first())
    await moveTo(page, page.getByText('SPECIALISTS', { exact: false }).first(), { speed: 0.8 })
    await page.mouse.wheel(0, 300); await S(2)
    await page.mouse.wheel(0, -300); await S(2)

    rec.beat(4, 'search')
    await click(page, search())
    await type(page, 'tender')
    await S(2)

    rec.beat(5, 'the detail')
    await click(page, picker().getByText('RFP & Tender Response Writer', { exact: true }).first())
    await S(5)

    rec.beat(6, 'name it')
    const name = picker().locator('input').filter({ hasNot: page.locator('[placeholder^="Search"]') }).last()
    await click(page, name)
    await page.keyboard.press(process.platform === 'darwin' ? 'Meta+A' : 'Control+A')
    await type(page, 'Tender Writer')
    await S(1.5)

    rec.beat(7, 'way of working switch')
    const setup = picker().getByText('Set up its way of working next').first()
    await moveTo(page, setup); await callout(page, setup, 3500, 8)
    await S(2)

    rec.beat(8, 'create')
    await click(page, picker().getByRole('button', { name: /^Create/ }).last())
    // The new agent starts, then its chat opens by itself.
    await page.locator('button[title="Chat with Tender Writer"]').first().waitFor({ timeout: 120000 })
    await page.getByText(/Good (morning|afternoon|evening), Maya|Ask anything/).first().waitFor({ timeout: 120000 })
    await S(5)

    // Cut point: back to the picker, for a mail agent.
    rec.beat('8x', 'cut: the picker again')
    await page.getByRole('button', { name: 'New agent' }).first().click()
    await picker().waitFor()
    await search().fill('inbox')
    await S(1)

    rec.beat(9, 'a mail agent asks to connect')
    await click(page, picker().getByText('Inbox & Calendar Manager', { exact: true }).first())
    await S(2)
    const note = picker().getByText(/Connect (Google|Microsoft)/).first()
    if (await note.count()) { await moveTo(page, note); await callout(page, note, 3500, 8) }
    await S(2)
    await search().fill('')

    rec.beat(10, 'forge agents')
    const forge = picker().getByText('Describe it').first()
    await moveTo(page, forge); await callout(page, forge, 1500, 8)
    await click(page, forge)
    const ask = page.locator('textarea[aria-label="What do you need?"]').first()
    await ask.waitFor()
    await S(2)

    rec.beat(11, 'describe the job')
    await click(page, ask)
    await type(page, 'We answer public tenders: find new ones each week, draft our answer, and check the pricing.', { cps: 22 })
    await S(1)
    await click(page, page.getByRole('button', { name: /Plan my team/ }).first())

    rec.beat(12, 'the plan')
    await page.getByText(/Here's the team Captain suggests|Create as it is|Create \d+ agents?/).first().waitFor({ timeout: 240000 })
    await S(3)
    await page.mouse.move(1000, 600)
    await page.mouse.wheel(0, 400); await S(3)
    await page.mouse.wheel(0, 400); await S(3)

    rec.beat(13, 'create the team')
    const create = page.getByRole('button', { name: /^Create \d+ agents?$|^Create as it is$/ }).last()
    await create.scrollIntoViewIfNeeded()
    await click(page, create)
    await page.getByText('Your team is ready').first().waitFor({ timeout: 300000 })
    await S(5)

    rec.beat(14, 'the new agents')
    await page.keyboard.press('Escape'); await S(1)
    if (await page.getByRole('dialog').count()) await page.keyboard.press('Escape')
    await moveTo(page, page.getByRole('button', { name: 'New agent' }).first(), { offset: [0, 120] })
    await S(5)
  },
}
