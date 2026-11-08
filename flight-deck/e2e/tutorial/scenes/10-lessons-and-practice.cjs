// Chapter 10 · Lessons and practice (the exam beats are 10b). Beats follow
// docs/tutorial/user/10-lessons-practice-exams/script.md. Needs TUTORIAL_KEY_FILE:
// the Tender Writer runs on the team's real model, which answers, drafts the
// lessons and notices the correction. Before recording, it is given Chapter
// 9's documents (make_docs.py) and reads them, unfilmed. A fresh deck for
// every take: the agent also keeps what it's told in its own memory.

const tw = require('../tender_writer.cjs')

const AGENT = tw.NAME
const CHAT_INPUT = tw.CHAT_INPUT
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
  title: 'Lessons and practice',
  settings: { guide: false },

  async setup({ api }) {
    madeAt = await tw.ensure(api)
  },

  // Where Chapter 9 left it: the three documents read and applied (unfilmed).
  async before({ page, lib, api }) {
    await tw.ready(page, lib, madeAt)
    await tw.giveDocuments(page, lib, api)
    await page.reload()
    await page.locator(`button[title="Chat with ${AGENT}"]`).first().click()
    await page.locator(CHAT_INPUT).first().waitFor()
    await lib.sleep(3000)
    await lib.moveTo(page, [1760, 700])
  },

  async run({ page, api, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const input = () => page.locator(CHAT_INPUT).first()
    const say = async (text) => {
      await click(page, input())
      await type(page, text)
      await S(0.5)
      await page.keyboard.press('Enter')
    }
    const onboarding = () => page.getByRole('dialog', { name: `${AGENT}'s onboarding` })
    // The row's ⋯ shows on hover: hover the row, then click the ⋯ where it is now.
    const openOnboarding = async () => {
      await moveTo(page, page.locator(`button[title="Chat with ${AGENT}"]`).first(), { offset: [-40, 0] })
      await S(0.5)
      await click(page, page.getByRole('button', { name: `More for ${AGENT}` }))
      await S(0.8)
      await click(page, page.getByRole('menuitem', { name: /^Onboarding/ }).or(page.getByRole('button', { name: /^Onboarding/ })).first())
      await onboarding().waitFor()
    }

    rec.beat(1, 'the Tender Writer'); await S(5)

    rec.beat(2, 'a fee section')
    await say('Draft the fee section for the Lindqvist Logistics tender: 12 senior consultant days and 20 analyst days.')
    await waitIdle(page, lib)
    await moveTo(page, [1760, 700])
    await S(5)

    rec.beat(3, 'correct it')
    await say("From now on, write amounts as EUR 29,500, never with the € sign: the buyers' portals mangle it.")
    const chip = page.getByRole('button', { name: 'Save as a lesson?' }).last()
    await chip.waitFor()
    await S(1)
    await moveTo(page, chip); await callout(page, chip, 1600, 6)
    await click(page, chip)

    rec.beat(4, 'save as a lesson')
    const save = page.getByRole('dialog', { name: 'Save as a lesson' })
    const teach = save.getByRole('button', { name: /^Teach it/ })
    await teach.waitFor({ timeout: 60000 })
    await S(1.5)
    const lesson = save.getByRole('textbox')
    await moveTo(page, lesson); await callout(page, lesson, 2200, 6)
    const always = save.getByRole('checkbox', { name: /^Always in mind/ })
    if (!(await always.isChecked())) await click(page, always)
    await moveTo(page, always); await callout(page, always.locator('xpath=..'), 1800, 6)
    await click(page, teach)
    await save.getByText(/Taught — it/).waitFor({ timeout: 30000 })
    await S(2)
    await click(page, save.getByRole('button', { name: 'Done' }))

    rec.beat(5, 'its answer')
    await waitIdle(page, lib)
    await moveTo(page, [1760, 700])
    await S(5)

    rec.beat(6, 'going forward')
    // A standing rule, in words the chip doesn't pick up ("going forward"): the agent notices it.
    await say('Going forward, keep your checks out of my drafts. Put them in a short list after the draft.')
    await waitIdle(page, lib)
    await moveTo(page, [1760, 700])
    await S(2)
    // The agent drafts a lesson of its own from that, a few seconds after its answer
    // (and maybe one from the EUR correction too, which the chip taught already).
    const end = Date.now() + 120000
    let noticedText = '', dup = ''
    for (;;) {
      const r = await api('GET', '/fd/lesson-proposals')
      const waiting = ((r.agents || []).find((x) => x.name === AGENT) || { waiting: [] }).waiting
      noticedText = (waiting.find((w) => !/EUR|€/.test(w.text || '')) || {}).text || ''
      dup = (waiting.find((w) => /EUR|€/.test(w.text || '')) || {}).text || ''
      if (noticedText) break
      if (Date.now() > end) throw new Error(AGENT + ' noticed no lesson in "Going forward"')
      await S(1)
    }
    const badge = page.getByRole('button', { name: /lessons? to approve/ }).first()
    await badge.waitFor({ timeout: 30000 })
    rec.beat('6x', 'the badge lights up')
    await S(1.5)
    await moveTo(page, badge); await callout(page, badge, 1600, 5)

    rec.beat(7, 'lessons to approve')
    await click(page, badge)
    const inbox = page.getByRole('dialog', { name: 'Lessons to approve' })
    await inbox.waitFor()
    await S(2)
    // By the lesson's own words: a card also holds the conversation it came from.
    const cards = inbox.getByRole('listitem')
    // The chat's EUR lesson, if it noticed that one too: taught already.
    if (dup) {
      await click(page, cards.filter({ hasText: dup.slice(0, 60) }).first().getByRole('button', { name: 'Dismiss' }))
      await S(1.5)
    }
    const card = cards.filter({ hasText: noticedText.slice(0, 60) }).first()
    await moveTo(page, card); await callout(page, card, 2600, 6)
    await click(page, card.getByRole('button', { name: 'Edit' }))
    await S(1.2)
    const every = card.getByRole('checkbox')
    if (!(await every.isChecked())) await click(page, every)
    await S(1)
    await click(page, card.getByRole('button', { name: 'Approve' }))
    await inbox.getByText(/learned it/).first().waitFor({ timeout: 30000 })
    await S(1.5)
    const undo = inbox.getByRole('button', { name: /Undo/ }).first()
    await moveTo(page, undo); await callout(page, undo, 1500, 5)
    await click(page, inbox.getByRole('button', { name: 'Close' }))

    rec.beat(8, 'its lessons')
    await openOnboarding()
    await click(page, onboarding().getByRole('tab', { name: /^Lessons/ }))
    await S(2)
    const about = onboarding().getByText(/What you and its setups taught/).first()
    await moveTo(page, about); await callout(page, about, 2600, 6)
    await click(page, onboarding().getByRole('tab', { name: /^Always in mind/ }))
    await S(3)
    const fromChat = onboarding().getByRole('listitem').filter({ hasText: /taught in a chat/ }).first()
    await moveTo(page, fromChat); await callout(page, fromChat, 1800, 6)
    const noticed = onboarding().getByRole('listitem').filter({ hasText: /noticed in a chat/ }).first()
    await moveTo(page, noticed); await callout(page, noticed, 1800, 6)
    // Its pin: always in mind, or only when a message is about it.
    const pin = noticed.getByRole('button', { name: /^(Always in mind|When it matters)/ }).or(noticed.locator('button[aria-pressed]')).first()
    await click(page, pin)
    await S(1.8)
    await click(page, onboarding().getByRole('tab', { name: /^All/ }))
    await S(1.5)
    await click(page, onboarding().getByRole('listitem').filter({ hasText: /noticed in a chat/ }).first().locator('button[aria-pressed]'))
    await S(1.5)

    rec.beat(9, 'practice')
    await click(page, onboarding().getByRole('tab', { name: /^Practice/ }))
    await S(2)
    await click(page, onboarding().getByPlaceholder(/^e\.g\. A customer writes/))
    await type(page, 'A buyer emails: "What is your day rate for an analyst?" Write the two-line reply.')
    await S(0.5)
    await click(page, onboarding().getByRole('button', { name: /^Try it/ }))
    const fix = onboarding().getByRole('button', { name: /^Fix it/ }).first()
    await fix.waitFor({ timeout: 180000 })
    await moveTo(page, onboarding().getByRole('listitem').first()); await S(4)

    rec.beat(10, 'fix it')
    await click(page, fix)
    await S(0.8)
    await click(page, onboarding().getByPlaceholder(/^e\.g\. A damaged parcel/))
    // Something it can't know: Maya's direct line (a UK drama number, made for fiction).
    await type(page, 'Sign replies to buyers as Maya Novak, with her direct line: +44 7700 900123.')
    await S(0.5)
    await click(page, onboarding().getByRole('button', { name: /Make it a lesson/ }))
    const teach2 = onboarding().getByRole('button', { name: /^Teach it/ })
    await teach2.waitFor({ timeout: 60000 })
    await S(1)
    const drafted = onboarding().getByRole('textbox', { name: /The lesson, as it should follow it/ })
    await moveTo(page, drafted); await callout(page, drafted, 2200, 6)
    await click(page, teach2)

    rec.beat(11, 'try again')
    const again = onboarding().getByRole('button', { name: /^Try again/ }).first()
    await again.waitFor({ timeout: 30000 })
    await S(1.5)
    await click(page, again)
    await onboarding().getByText(/try 2/).first().waitFor({ timeout: 180000 })
    await moveTo(page, onboarding().getByRole('listitem').first()); await S(4)
    await click(page, onboarding().getByRole('button', { name: /^Good/ }).first())
    await S(2)

    rec.beat(12, 'recap')
    await click(page, onboarding().getByRole('button', { name: 'Close' }))
    await moveTo(page, [1760, 700])
    await S(6)
  },
}
