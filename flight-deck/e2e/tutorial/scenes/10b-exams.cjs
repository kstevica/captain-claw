// Chapter 10, part 2 · Exams. Beats 13–18 of
// docs/tutorial/user/10-lessons-practice-exams/script.md. Needs TUTORIAL_KEY_FILE.
//
// Builds on scene 10: `SCENES=10,10b run.sh` records both on one deck, and
// `KEEP_RUN=1 SCENES=10b run.sh` takes it again on the deck scene 10 left.
// On a fresh deck it makes and sets up the Tender Writer first (tender_writer.cjs).
//
// The exam is real: a Quick exam (10 questions, about 2 minutes, roughly 400k
// tokens), then the same questions again (as much again). Which question went
// wrong differs from take to take: the scene opens one it can explain — a point
// missed, or a wrong place looked — and the script follows the take.

const tw = require('../tender_writer.cjs')

const AGENT = tw.NAME
let madeAt = 0

module.exports = {
  title: 'Exams',
  settings: { guide: false },

  async setup({ api }) {
    madeAt = await tw.ensure(api)
    // A retake on a kept deck: earlier exams forgotten, so Exams opens on a new one.
    const o = await api('GET', `/fd/agent-exam/${tw.SLUG}`).catch(() => null)
    for (const e of (o && o.exams) || []) await api('DELETE', `/fd/agent-exam/${tw.SLUG}/${e.id}`)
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

  async run({ page, api, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const onboarding = () => page.getByRole('dialog', { name: `${AGENT}'s onboarding` })
    const score = () => onboarding().getByText(/^\d+ of \d+ right$/).first()

    rec.beat(13, 'exams')
    await moveTo(page, page.locator(`button[title="Chat with ${AGENT}"]`).first(), { offset: [-40, 0] })
    await S(0.5)
    await click(page, page.getByRole('button', { name: `More for ${AGENT}` }))
    await S(0.8)
    await click(page, page.getByRole('menuitem', { name: /^Onboarding/ }).or(page.getByRole('button', { name: /^Onboarding/ })).first())
    await onboarding().waitFor()
    await S(1.5)
    await click(page, onboarding().getByRole('tab', { name: /^Exams/ }))
    const start = onboarding().getByRole('button', { name: /Start the exam/ })
    await start.waitFor()
    await S(2.5)
    const quick = onboarding().getByRole('radio', { name: /^Quick/ }).first()
    await moveTo(page, quick); await callout(page, quick, 2400, 6)
    await S(1)

    rec.beat(14, 'start it')
    await click(page, start)
    await S(9)
    await moveTo(page, [1760, 700])
    await score().waitFor({ timeout: 900000 })
    rec.beat('14x', 'the results (cut the wait before this)')
    await S(2)

    rec.beat(15, 'the score')
    const section = score().locator('xpath=ancestor::section[1]')
    await moveTo(page, score()); await callout(page, section, 2600, 6)
    await S(1.5)

    // The question to open: one that went wrong for a reason it can show.
    const exams = await api('GET', `/fd/agent-exam/${tw.SLUG}`)
    const exam = await api('GET', `/fd/agent-exam/${tw.SLUG}/${exams.exams[0].id}`)
    const qs = exam.questions || []
    const wrong = qs.filter((q) => q.verdict && q.verdict !== 'right')
    const pick = wrong.find((q) => (q.missing || []).length && q.cause !== 'made_up')
      || wrong.find((q) => (q.missing || []).length) || wrong.find((q) => q.cause !== 'made_up') || wrong[0]
    console.log('   exam:', exam.summary && exam.summary.pct + '%', '· opening', pick ? `[${pick.verdict}/${pick.cause}] ${pick.question}` : 'none wrong')
    const row = (q) => onboarding().locator('button[aria-expanded]').filter({ hasText: q.question.slice(0, 60) }).first()

    if (pick) {
      const notRight = onboarding().getByRole('tab', { name: /^Not right/ })
      await click(page, notRight)
      await S(1.5)

      rec.beat(16, 'why it went wrong')
      await click(page, row(pick))
      const why = onboarding().getByText('Why it went wrong').first()
      await why.waitFor()
      await S(1)
      await why.scrollIntoViewIfNeeded()
      await S(1.5)
      const panel = why.locator('xpath=ancestor::section[1]')
      await moveTo(page, why); await callout(page, panel, 3400, 6)
      await S(2)

      rec.beat(17, 'teach it this, ask again')
      await click(page, onboarding().getByRole('button', { name: /Teach it this/ }).first())
      await onboarding().getByText(/Taught — a lesson/).first().waitFor({ timeout: 30000 })
      await S(2.5)
      const again = onboarding().getByRole('button', { name: /Ask the same again/ })
      await again.scrollIntoViewIfNeeded()
      await S(1)
      await click(page, again)
      await S(6)
      await moveTo(page, [1760, 700])
      const since = onboarding().getByText('Since last time').first()
      await since.waitFor({ timeout: 900000 })
      rec.beat('17x', 'asked again (cut the wait before this)')
      await S(2)
      await moveTo(page, score()); await callout(page, score().locator('xpath=ancestor::section[1]'), 2600, 6)
      await moveTo(page, since); await callout(page, since.locator('xpath=..'), 2600, 6)
      // The question taught: how it went this time.
      const taught = qs.indexOf(pick)
      const now = await api('GET', `/fd/agent-exam/${tw.SLUG}`)
      const after = await api('GET', `/fd/agent-exam/${tw.SLUG}/${now.exams[0].id}`)
      const q2 = (after.questions || [])[taught]
      console.log('   asked again:', after.summary && after.summary.pct + '%', '· the taught one now', q2 && q2.verdict)
      if (q2) {
        await click(page, onboarding().getByRole('tab', { name: /^All/ }))
        await S(1)
        await click(page, row(q2))
        await S(3)
      }
    } else {
      // Nothing went wrong: open one, and how it was graded.
      rec.beat(16, 'how it was graded')
      await click(page, row(qs[0]))
      const how = onboarding().getByText('How it was graded').first()
      await how.waitFor()
      await how.scrollIntoViewIfNeeded()
      await moveTo(page, how); await callout(page, how.locator('xpath=ancestor::section[1]'), 3000, 6)
    }

    rec.beat(18, 'recap')
    await moveTo(page, [1760, 700])
    await S(6)
  },
}
