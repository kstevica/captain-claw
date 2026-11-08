// Chapter 11 · Its instructions, model and identity. Beats follow
// docs/tutorial/user/11-instructions-model-identity/script.md. Needs TUTORIAL_KEY_FILE.
//
// Builds on Chapter 10's Tender Writer (its insights, its skills from the
// setup): `KEEP_RUN=1 SCENES=11 run.sh` on the deck scene 10 / 10b left. On a
// fresh deck it makes and sets one up first (tender_writer.cjs), with fewer
// insights. The take changes the agent: its instructions, an insight, its
// model (to Haiku) and its identity — restore the deck before another take.

const tw = require('../tender_writer.cjs')

const AGENT = tw.NAME
let madeAt = 0

async function waitIdle(page, lib, ms = 180000) {
  const end = Date.now() + ms
  await lib.sleep(1500)
  while (Date.now() < end) {
    if (!(await page.locator('text=/^(Thinking|Working|Waking up)/').count())) return
    await lib.sleep(500)
  }
  throw new Error('agent still busy after ' + ms + ' ms')
}

module.exports = {
  title: 'Its instructions, model and identity',
  settings: { guide: false },

  async setup({ api }) {
    madeAt = await tw.ensure(api)
  },

  async before({ page, lib, api }) {
    await tw.ready(page, lib, madeAt)
    await tw.giveDocuments(page, lib, api)
    await page.reload()
    await page.locator(`button[title="Chat with ${AGENT}"]`).first().click()
    await page.locator(tw.CHAT_INPUT).first().waitFor()
    await lib.sleep(3000)
    await lib.moveTo(page, [1760, 700])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const menuDialog = () => page.getByRole('dialog', { name: AGENT })
    // The row's ⋯ shows on hover: hover the row, then click the ⋯ where it is now.
    const openMenu = async () => {
      await moveTo(page, page.locator(`button[title="Chat with ${AGENT}"]`).first(), { offset: [-40, 0] })
      await S(0.5)
      await click(page, page.getByRole('button', { name: `More for ${AGENT}` }))
      await menuDialog().waitFor()
      await S(0.8)
    }
    const pick = async (item) => click(page, menuDialog().getByRole('button', { name: new RegExp('^' + item) }).first())

    rec.beat(1, 'the Tender Writer'); await S(5)

    rec.beat(2, 'its menu')
    await openMenu()
    const knows = menuDialog().getByText('What it knows').first()
    await moveTo(page, knows); await callout(page, knows.locator('xpath=ancestor::*[.//button][1]'), 2200, 6)
    await pick('Instructions, insights')
    const box = page.getByRole('dialog', { name: /^Instructions, insights & skills/ })
    await box.waitFor()
    await S(2)

    rec.beat(3, 'insights')
    await click(page, box.getByRole('tab', { name: /^Insights/ }))
    await S(2)
    const first = box.getByText(/^Keep checks, assumptions|^Write all amounts/).first()
    await moveTo(page, first); await S(0.8)
    const tools = first.locator('xpath=ancestor::*[.//button[@aria-label="Forget"]][1]')
    await callout(page, tools.getByRole('button', { name: 'Edit' }), 1400, 4)
    await callout(page, tools.getByRole('button', { name: 'Forget' }), 1400, 4)
    await click(page, box.getByRole('button', { name: /Teach it something/ }))
    await S(0.8)
    await type(page, "Lindqvist Logistics' tender closes on 28 November at 12:00, Copenhagen time.")
    await S(1)
    await click(page, box.getByRole('button', { name: /^Remember it/ }))
    await box.getByText(/^Lindqvist Logistics' tender closes/).first().waitFor({ timeout: 30000 })
    await S(2)

    rec.beat(4, 'skills')
    await click(page, box.getByRole('tab', { name: /^Skills/ }))
    await S(1.5)
    await click(page, box.getByRole('button', { name: /^Fee build/ }).first())
    await S(3)
    const sw = box.getByRole('switch').first()
    await moveTo(page, sw); await callout(page, sw, 1400, 6)
    await click(page, sw)
    await S(2)
    await click(page, sw)
    await S(1.5)

    rec.beat(5, 'instructions')
    await click(page, box.getByRole('tab', { name: /^Instructions/ }))
    await S(1.5)
    const text = box.locator('textarea').first()
    await moveTo(page, text); await S(1.5)
    await text.evaluate((t) => { t.focus(); t.setSelectionRange(t.value.length, t.value.length); t.scrollTop = t.scrollHeight })
    await S(1)
    await type(page, '\n\n## Sign-off\nSign every cover letter as Maya Novak, Partner.')
    await S(1)
    // Save closes the dialog: the change goes with its next reply.
    await click(page, box.getByRole('button', { name: /^Save$/ }).first())
    await box.waitFor({ state: 'hidden', timeout: 15000 })
    await S(1.5)

    rec.beat(6, 'how hard it thinks')
    const effort = page.getByRole('button', { name: /^Auto$/ }).first()
    await click(page, effort)
    await S(2)
    await click(page, page.getByText('Light thinking — faster and cheaper').first())
    await S(1)
    await click(page, page.locator(tw.CHAT_INPUT).first())
    await type(page, "In one line: what's our analyst day rate?")
    await S(0.4)
    await page.keyboard.press('Enter')
    await waitIdle(page, lib)
    await moveTo(page, [1760, 700])
    await S(4)
    await click(page, page.getByRole('button', { name: /^Low$/ }).first())
    await S(0.8)
    await click(page, page.getByText("The model's default").first())
    await S(1)

    rec.beat(7, 'settings')
    await openMenu()
    await pick('Settings')
    const set = page.getByRole('dialog', { name: /^Agent settings/ }).or(page.locator('[role=dialog]').filter({ hasText: 'Agent settings' })).first()
    await set.getByText('How it thinks').first().waitFor()
    await S(1.5)
    const model = set.locator('input[value="claude-sonnet-5-5"]').first()
    await moveTo(page, model); await callout(page, model, 1800, 6)
    const vision = set.getByText('Whether its own model looks at the pictures').first()
    await moveTo(page, vision); await callout(page, vision.locator('xpath=..'), 1800, 6)
    const thinks = set.getByText('Its cognitive mode').first()
    await moveTo(page, thinks); await callout(page, thinks.locator('xpath=..'), 1800, 6)
    await click(page, set.getByRole('tab', { name: /Reasoning effort/ }))
    await S(2)
    const bySource = set.getByText('A level of its own for a source').first()
    await moveTo(page, bySource); await callout(page, bySource.locator('xpath=..'), 2200, 6)
    await click(page, set.getByRole('tab', { name: /Model & thinking/ }))
    await S(1)
    await click(page, model)
    await page.keyboard.press('ControlOrMeta+A')
    await type(page, 'claude-haiku-5-5')
    await S(0.8)
    await click(page, set.getByRole('button', { name: /Save model/ }))
    const restart = set.getByRole('button', { name: /Restart now/ })
    await restart.waitFor({ timeout: 30000 })
    await S(1.5)
    await moveTo(page, restart); await callout(page, restart.locator('xpath=..'), 1800, 6)
    // "Restart Tender Writer? Anything it is doing will be interrupted." (the browser's own confirm)
    page.once('dialog', (d) => d.accept())
    await click(page, restart)
    await set.getByText(/Restarting/).first().waitFor({ timeout: 30000 })
    await S(2.5)
    await click(page, set.getByRole('button', { name: 'Close' }).first())
    await S(1)

    rec.beat(8, 'identity')
    await openMenu()
    await pick('Identity')
    const id = page.locator('[role=dialog]').filter({ hasText: 'Identity & email' }).last()
    await id.getByPlaceholder('e.g. Researcher').waitFor()
    await S(1.5)
    await click(page, id.getByPlaceholder('e.g. Researcher'))
    await type(page, 'Tender writer')
    await click(page, id.getByPlaceholder(/^e\.g\. Finds numbers/))
    await type(page, "Drafts tender responses in Northwind's style, with fees from our day rates.")
    await S(1)
    const inbox = id.getByText('Its own inbox', { exact: true }).first()
    await inbox.scrollIntoViewIfNeeded()
    await moveTo(page, inbox); await callout(page, inbox.locator('xpath=..'), 2400, 6)
    const names = id.getByText('Names it answers to', { exact: true }).first()
    await names.scrollIntoViewIfNeeded()
    await click(page, names.locator('xpath=following::input[1]'))
    await type(page, 'Tender Writer, TW')
    await S(0.8)
    const only = id.getByText('Only these', { exact: true }).first()
    await only.scrollIntoViewIfNeeded()
    await S(0.6)
    await click(page, only)
    await S(0.8)
    await click(page, id.getByRole('checkbox', { name: /Proposal Writer/ }).first())
    await S(1)
    await click(page, id.getByRole('button', { name: /^Save$/ }))
    await id.getByRole('button', { name: /^Saved$/ }).waitFor({ timeout: 15000 })
    await S(2)
    await click(page, id.getByRole('button', { name: /^Close$/ }).last())

    rec.beat(9, 'recap')
    await moveTo(page, [1760, 700])
    await S(6)
  },
}
