// Chapter 23 · Crew: coding agents working for you. Beats follow
// docs/tutorial/user/23-crew/script.md. Needs TUTORIAL_KEY_FILE: Claude Code
// runs for real on this computer, on Haiku (crew.cjs). Before recording, the
// project's page is made and merged, and a look-and-report task is run.

const crew = require('../crew.cjs')

module.exports = {
  title: 'Crew: coding agents working for you',
  settings: { guide: false },

  async setup() {
    const m = await crew.ready()
    await crew.project(m)
  },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const d = () => page.locator('[role=dialog]').filter({ hasText: 'Coding agents working for you' }).last()

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'crew')
    const tile = page.locator('button[title^="Crew"]').first()
    await moveTo(page, tile); await callout(page, tile, 1400, 6)
    await click(page, tile)
    await d().waitFor()
    await S(2)
    const counts = d().getByText('Working', { exact: true }).first()
    await moveTo(page, counts); await callout(page, counts.locator('xpath=ancestor::*[3]'), 2600, 6)
    const project = d().getByText(crew.PROJECT, { exact: true }).first()
    await moveTo(page, project); await callout(page, project.locator('xpath=ancestor::*[2]'), 1800, 6)

    rec.beat(3, 'logins')
    await click(page, d().getByRole('button', { name: 'Logins' }))
    await S(2)
    const agents = d().getByText('Your coding agents').first()
    await moveTo(page, agents); await callout(page, agents.locator('xpath=ancestor::*[2]'), 2400, 6)
    const gh = d().getByText('GitHub', { exact: true }).first()
    await gh.scrollIntoViewIfNeeded()
    await moveTo(page, gh); await callout(page, gh.locator('xpath=ancestor::*[2]'), 2000, 6)

    rec.beat(4, 'new task')
    await click(page, d().getByRole('button', { name: /^New task$/ }).first())
    await S(1.5)
    await click(page, d().locator('textarea').first())
    await type(page, 'In formatDate, show the dates as 21 November 2026 instead of 2026-11-21.')
    await S(0.8)
    for (const label of ['Who does it', 'Model', 'Where', 'What kind of task']) {
      const l = d().getByText(label, { exact: true }).first()
      if (await l.count()) { await moveTo(page, l); await callout(page, l.locator('xpath=..'), 1500, 6) }
    }
    await click(page, d().getByRole('button', { name: /^Start$/ }))

    rec.beat(5, 'watching it work')
    await S(4)
    const landed = d().getByRole('button', { name: /^Merge into / }).first()
    await landed.waitFor({ timeout: 600000 })
    rec.beat('5x', 'ready (cut the wait before this)')
    await S(2)

    rec.beat(6, 'what changed')
    const changed = d().getByText(/files? changed/).first()
    await moveTo(page, changed); await callout(page, changed.locator('xpath=..'), 2000, 6)
    await click(page, d().getByText('Changes', { exact: true }).last())
    await S(4)
    await click(page, d().getByText('Files', { exact: true }).last())
    await S(2.5)
    await click(page, d().getByText('Activity', { exact: true }).last())
    await S(2)

    rec.beat(7, 'merge it')
    await click(page, landed)
    await S(1)
    const yes = d().getByRole('button', { name: /Yes, merge it/ }).first()
    if (await yes.count()) await click(page, yes)
    await d().getByText(/Merged into main/).first().waitFor({ timeout: 60000 })
    await S(2.5)

    rec.beat(8, 'a report')
    const finished = d().getByText(/^Finished \(/).first()
    if (await finished.count()) { await click(page, finished); await S(0.8) }
    await click(page, d().getByText('Check the page for accessibility problems').first())
    await S(3.5)
    await moveTo(page, d().locator('main, [role=main]').first().or(d()).first(), { offset: [0, 120] }).catch(() => {})
    await S(3)

    rec.beat(9, 'recap')
    await moveTo(page, [1100, 600])
    await S(5)
  },
}
