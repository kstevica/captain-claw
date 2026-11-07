// Chapter 8 · The queue. Beats follow docs/tutorial/user/08-the-queue/script.md;
// the agent's words are replies/08-queue.json (Bikeshare fails once).

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const TASK_INPUT = 'textarea[aria-label="New task"]'
const row = (name) => `button[title="Chat with ${name}"]`

module.exports = {
  title: 'The queue',
  settings: { guide: false, queue: false },

  async before({ page, lib }) {
    await page.locator(row('Research Assistant')).first().click()
    await page.locator(CHAT_INPUT).first().waitFor()
    await lib.sleep(1500)
    await page.mouse.move(1100, 600)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const btn = (name) => page.getByRole('button', { name }).first()
    // The Auto | Step by step switch is a radio group.
    // Exact: the lane tabs include "Auto - Research Assistant".
    const opt = (name) => page.getByRole('radio', { name, exact: true }).or(page.getByRole('button', { name, exact: true })).first()
    const taskBox = () => page.locator(TASK_INPUT).first()
    const waitText = (re, ms = 60000) => page.getByText(re).first().waitFor({ timeout: ms })

    rec.beat(1, 'the chat'); await S(4)

    rec.beat(2, 'open the queue')
    await click(page, page.locator('button[title^="Show queue"]').first())
    await taskBox().waitFor()
    await S(3)

    rec.beat(3, 'add a task')
    // Hold the queue while the list goes in; Start comes in beat 6.
    await click(page, btn('Add several first'))
    await S(0.8)
    await click(page, taskBox())
    await type(page, "Summarise Swapfiets' terms in three bullets.")
    await click(page, btn(/^Add to queue/))
    await S(1.5)

    rec.beat(4, 'paste a list')
    await click(page, taskBox())
    await page.locator(TASK_INPUT).first().fill(
      "- Summarise Dance's terms in three bullets.\n- Summarise Rebike's terms in three bullets.\n- List two risks for our €72 price.")
    await S(1.2)
    const split = btn(/separate tasks/)
    await moveTo(page, split); await callout(page, split, 1500, 6)
    await click(page, split)
    await S(1.5)

    rec.beat(5, 'auto or step by step')
    await moveTo(page, opt('Auto')); await callout(page, opt('Auto'), 1800, 4)
    await moveTo(page, opt('Step by step')); await callout(page, opt('Step by step'), 2200, 4)

    rec.beat(6, 'start, step by step')
    await click(page, opt('Step by step'))
    await S(0.8)
    await click(page, btn(/^(Start|Resume|Start the queue|Run next task)/))
    await S(3)

    rec.beat(7, 'your turn')
    await waitText(/Your turn|Mark done/)
    await S(3)

    rec.beat(8, 'mark done, next starts')
    await click(page, btn(/Mark done & start next|Mark done/))
    await S(2.5)

    rec.beat(9, 'reorder (while task 2 runs)')
    // Do this next shows while a task runs: task 4 goes to the front.
    await click(page, page.getByRole('button', { name: 'Task 4 options' }))
    await S(0.8)
    await click(page, page.getByRole('menuitem', { name: /Do this next/ }).or(page.getByRole('button', { name: /Do this next/ })).first())
    await S(1.5)

    rec.beat(10, 'insert now')
    const insert = page.locator('button[title^="Hand this to the running task now"]').first()
    if (await insert.count()) { await moveTo(page, insert); await callout(page, insert, 2200, 6) }
    // (Narrated, not clicked: it would fold a waiting task into the running one.)
    await waitText(/Your turn|Mark done/)
    await S(1.5)

    rec.beat(11, 'auto, and an error')
    await click(page, taskBox())
    await type(page, "Check Bikeshare's price page.", { cps: 18 })
    await click(page, btn(/^Add (to queue|& start)/))
    await S(0.8)
    await click(page, opt('Auto'))
    await S(1)
    await click(page, btn(/Mark done & start next|Mark done/)).catch(() => {})
    await waitText(/Try again/, 120000)
    await S(3)

    rec.beat(12, 'try again')
    await click(page, btn(/^Try again/))
    await waitText(/All done|done/, 60000).catch(() => {})
    await S(3)

    rec.beat(13, 'edit, remove, undo')
    // Hold the queue so new tasks wait, then change one and take one back.
    await click(page, page.getByRole('button', { name: 'Queue options' }))
    await S(0.6)
    await click(page, page.getByRole('menuitem', { name: /Pause/ }).or(page.getByRole('button', { name: /^Pause the queue/ })).first())
    await S(0.8)
    await click(page, taskBox())
    await type(page, 'Add the student discount to the Dance summary.', { cps: 22 })
    await click(page, btn(/^Add (to queue|& start)/))
    await click(page, taskBox())
    await type(page, 'Which provider has the best repair promise?', { cps: 22 })
    await click(page, btn(/^Add (to queue|& start)/))
    await S(1)
    const removeBtn = page.locator('button[aria-label^="Remove task"]').last()
    const lastCard = page.locator('[aria-label^="Task "][aria-label*=":"]').last()
    await moveTo(page, lastCard); await S(0.6)
    await click(page, removeBtn)
    await S(1)
    const undo = btn(/^Undo/)
    if (await undo.count()) { await moveTo(page, undo); await callout(page, undo, 1200, 6); await click(page, undo) }
    await S(2)

    rec.beat(14, 'done list')
    await page.waitForTimeout(8000)
    const done = page.getByText(/^Done$/).first()
    if (await done.count()) { await click(page, done); await S(2) }
    const again = btn(/^Add again/)
    if (await again.count()) { await moveTo(page, again); await callout(page, again, 1500, 6) }
    await S(2)

    rec.beat(15, 'cmd+enter from the chat')
    const chat = page.locator(CHAT_INPUT).first()
    await click(page, chat)
    await type(page, 'Which provider has the best repair promise?', { cps: 20 })
    await page.keyboard.press(process.platform === 'darwin' ? 'Meta+Enter' : 'Control+Enter')
    await S(3)

    rec.beat(16, 'plan tasks')
    await click(page, btn('Plan tasks'))
    await S(3)
    await page.keyboard.press('Escape')
    await S(1)

    rec.beat(17, 'wrap')
    await moveTo(page, [1100, 560]); await S(5)
  },
}
