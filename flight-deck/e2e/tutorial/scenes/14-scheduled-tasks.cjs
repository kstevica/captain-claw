// Chapter 14 · Scheduled tasks. Beats follow
// docs/tutorial/user/14-scheduled-tasks/script.md. On the scripted model:
// the replies are in replies/07-topics.json (the morning price check) and
// replies/14-scheduled.json (the new tenders task).

const JOB = {
  name: 'Morning price check', schedule: 'daily 07:30', agent_slug: 'research-assistant',
  prompt: 'Check the e-bike subscription sites for price changes since yesterday.',
  delivery_kind: 'agent', delivery: { chat: true },
}

module.exports = {
  title: 'Scheduled tasks',
  settings: { guide: false },

  // A task that has run twice already.
  async setup({ api }) {
    const jobs = await api('GET', '/scheduler/jobs')
    const list = Array.isArray(jobs) ? jobs : (jobs.jobs || [])
    let job = list.find((j) => j.name === JOB.name)
    if (!job) {
      const made = await api('POST', '/scheduler/jobs', JOB)
      job = made.job || made
      for (let i = 0; i < 2; i++) await api('POST', `/scheduler/jobs/${job.id}/run`)
    }
  },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const tile = () => page.locator('button[title^="Scheduled tasks"]').first()
    const sched = () => page.locator('[role=dialog]').filter({ hasText: 'Your agents on a timer' }).last()
    const line = () => page.locator('[role=dialog]').filter({ hasText: 'What the deck and your agents did' }).last()
    const openChannels = async () => {
      await click(page, page.getByRole('button', { name: /^Line/ }).first())
      await line().waitFor()
      await S(1.5)
      await click(page, page.locator('button[title^="Where your Line reaches you"]').first())
      await S(1.5)
    }

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'a task that runs every morning')
    await moveTo(page, tile()); await callout(page, tile(), 1400, 6)
    await click(page, tile())
    await sched().waitFor()
    await S(1.5)
    await click(page, sched().getByText(JOB.name).first())
    await S(2)
    const facts = sched().getByText('Next run', { exact: false }).first()
    await moveTo(page, facts); await callout(page, facts.locator('xpath=ancestor::*[3]'), 2400, 6)
    const history = sched().getByText('History', { exact: true }).first()
    await moveTo(page, history); await callout(page, history.locator('xpath=ancestor::*[2]'), 2600, 6)
    await S(1)

    rec.beat(3, 'new task')
    await click(page, sched().getByRole('button', { name: /^New task/ }))
    await S(1.5)
    // The ideas go once something is typed: show them first.
    const ideas = sched().getByRole('button', { name: /Morning briefing/ }).first()
    await moveTo(page, ideas); await callout(page, ideas.locator('xpath=..'), 1800, 6)
    await click(page, sched().getByPlaceholder(/^e\.g\. Every morning/))
    await type(page, 'List new public tenders for logistics consulting in Denmark, with their closing dates.')
    await S(0.8)
    await click(page, sched().getByRole('button', { name: 'Research Assistant', exact: true }).first())
    await S(1)
    const when = sched().getByText('Weekdays', { exact: true }).first()
    await click(page, when)
    await S(0.8)
    const next = sched().getByText(/^Next:/).first()
    await moveTo(page, next); await callout(page, next, 2000, 6)

    rec.beat(4, 'where the result goes')
    const email = sched().getByText('Email', { exact: true }).first()
    const telegram = sched().getByText('Telegram', { exact: true }).first()
    await moveTo(page, sched().getByText('Agent chat', { exact: true }).first())
    await callout(page, sched().getByText('Agent chat', { exact: true }).first().locator('xpath=ancestor::*[3]'), 1600, 6)
    await moveTo(page, email); await callout(page, email.locator('xpath=ancestor::*[3]'), 1600, 6)
    await moveTo(page, telegram); await callout(page, telegram.locator('xpath=ancestor::*[3]'), 1600, 6)
    await click(page, sched().locator('#task-name'))
    await type(page, 'New logistics tenders')
    await S(0.8)

    rec.beat(5, 'create and run now')
    await click(page, sched().getByRole('button', { name: /Create & run now/ }))
    const result = sched().getByText(/^New tenders this morning/).first()
    await result.waitFor({ timeout: 120000 })
    await S(1.5)
    await moveTo(page, result); await callout(page, result.locator('xpath=ancestor::*[2]'), 2600, 6)
    await S(1)

    rec.beat(6, 'continue in chat')
    await click(page, sched().getByRole('button', { name: /Continue in chat/ }).first())
    await S(4)
    await moveTo(page, [1100, 600])
    await S(2)

    rec.beat(7, 'a daily summary of your Line')
    await openChannels()
    const pickAgent = page.locator('select').filter({ has: page.locator('option', { hasText: 'Inbox Assistant' }) }).first()
    await moveTo(page, pickAgent); await callout(page, pickAgent.locator('xpath=ancestor::*[3]'), 1800, 6)
    await pickAgent.selectOption({ label: 'Inbox Assistant' })
    await S(1.5)
    // The summary card follows the agent picked once the Line is opened again.
    await click(page, line().getByRole('button', { name: /^Close/ }).first())
    await S(1)
    await openChannels()
    const setUp = page.getByRole('button', { name: /^Set it up/ }).first()
    await setUp.scrollIntoViewIfNeeded()
    await moveTo(page, setUp); await callout(page, setUp.locator('xpath=ancestor::*[4]'), 2400, 6)
    await click(page, setUp)
    await page.getByText(/sums up your Line every day/).first().waitFor({ timeout: 30000 })
    await S(3)
    await click(page, line().getByRole('button', { name: /^Close/ }).first())
    await S(1)

    rec.beat(8, 'it is a scheduled task')
    await click(page, tile())
    await sched().waitFor()
    await S(1.5)
    const summary = sched().getByText(/Summary of your Line|Line summary/).first()
    await moveTo(page, summary); await callout(page, summary.locator('xpath=ancestor::*[2]'), 2200, 6)
    await S(2)

    rec.beat(9, 'recap')
    await moveTo(page, [1100, 600])
    await S(5)
  },
}
