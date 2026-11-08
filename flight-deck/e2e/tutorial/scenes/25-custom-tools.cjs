// Chapter 25 · Custom tools. Beats follow docs/tutorial/user/25-custom-tools/script.md.
// Needs TUTORIAL_KEY_FILE and Chapter 23's Crew: `KEEP_RUN=1 SCENES=25 run.sh` on
// the deck scene 23 left. Setup switches Custom tools on (the admin's switch).
// The check runs on the team's model; the build is a real Crew task (Claude Code
// on Haiku, a minute or two); the merge is approved on camera.

const lib = require('../lib.cjs')

const TOOL = 'working-days'

module.exports = {
  title: 'Custom tools',
  settings: { guide: false },

  async setup() {
    const admin = await lib.apiAs('admin')
    await admin('PUT', '/fd/admin/config', { external_tools_enabled: true })
  },

  async before({ page }) {
    await page.reload()
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, api, rec }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const top = () => page.locator('[role=dialog]').last()
    const openTools = async () => {
      const item = page.getByRole('button', { name: /^Custom tools/ }).first()
      for (let i = 0; i < 3 && !(await item.isVisible().catch(() => false)); i++) {
        await click(page, page.getByRole('button', { name: /^Settings/ }).first())
        await S(1.2)
      }
      await click(page, item)
      await S(2)
    }

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'custom tools')
    await openTools()
    const tabs = page.getByText(/Shared with me/).first()
    await moveTo(page, tabs); await callout(page, tabs.locator('xpath=ancestor::*[2]'), 2200, 6)

    rec.beat(3, 'describe it')
    await click(page, page.getByRole('button', { name: /^New tool/ }).first())
    await S(1.5)
    await click(page, top().locator('input').first())
    await type(page, TOOL)
    await click(page, top().locator('textarea').first())
    await type(page, 'Count the working days between two dates, skipping weekends and Danish public holidays.')
    await S(0.8)
    await click(page, top().getByRole('button', { name: /^Check it/ }))

    rec.beat(4, 'the check')
    await top().getByRole('button', { name: /^Build it/ }).waitFor({ timeout: 180000 })
    await S(1.5)
    const changed = top().getByText('What the check changed', { exact: false }).first()
    await moveTo(page, changed); await callout(page, changed.locator('xpath=..'), 3200, 6)
    const spec = top().getByText('The spec the coding agent gets').first()
    await moveTo(page, spec); await callout(page, spec.locator('xpath=ancestor::*[2]'), 2400, 6)

    rec.beat(5, 'build it')
    await click(page, top().getByRole('button', { name: /^Build it/ }))
    await S(3)
    // The build is a Crew task: wait until it's ready to merge.
    const end = Date.now() + 600000
    let task
    for (;;) {
      const ts = await api('GET', '/fd/crew/tasks')
      task = (Array.isArray(ts) ? ts : ts.tasks).find((t) => t.repo_kind === 'tool')
      if (task && !['running', 'queued', 'starting'].includes(task.status)) break
      if (Date.now() > end) throw new Error('the tool build never finished')
      await S(3)
    }
    rec.beat('5x', 'built (cut the wait before this)')

    rec.beat(6, 'approve the merge in crew')
    await click(page, top().getByRole('button', { name: 'Close' }).first()).catch(() => {})
    await page.keyboard.press('Escape')
    await S(1)
    await click(page, page.locator('button[title^="Crew"]').first())
    await S(2)
    const crew = () => page.locator('[role=dialog]').filter({ hasText: 'Overview' }).filter({ hasText: 'Live sites' }).last()
    await click(page, crew().getByText(/Build custom tool/).first())
    await S(2.5)
    const merge = crew().getByRole('button', { name: /^Merge into / }).first()
    await moveTo(page, merge); await callout(page, merge, 1400, 6)
    await click(page, merge)
    await S(1)
    const yes = crew().getByRole('button', { name: /Yes, merge it/ }).first()
    if (await yes.count()) await click(page, yes)
    await crew().getByText(/Merged into main/).first().waitFor({ timeout: 60000 })
    await S(2)
    await page.keyboard.press('Escape')
    await S(1)

    rec.beat(7, 'live')
    await openTools()
    const card = page.getByText(/working days/i).first()
    await card.waitFor({ timeout: 60000 })
    const live = page.getByText(/^Live · /).first()
    await live.waitFor({ timeout: 60000 })
    await moveTo(page, live); await callout(page, live.locator('xpath=ancestor::*[2]'), 1800, 6)
    await click(page, card)
    await S(2)

    rec.beat(8, 'try it')
    const inputs = page.locator('input[type=text], input:not([type])').filter({ visible: true })
    const start = page.getByText('start_date', { exact: true }).locator('xpath=following::input[1]')
    const endIn = page.getByText('end_date', { exact: true }).locator('xpath=following::input[1]')
    await click(page, start); await type(page, '2026-12-21')
    await click(page, endIn); await type(page, '2026-12-31')
    await S(0.5)
    await click(page, page.getByRole('button', { name: /^Run$/ }).first())
    await S(4)
    void inputs

    rec.beat(9, 'versions, change it, offer it')
    for (const label of ['Versions', 'Change it']) {
      const l = page.getByText(label, { exact: true }).first()
      if (await l.count()) { await l.scrollIntoViewIfNeeded(); await moveTo(page, l); await callout(page, l.locator('xpath=ancestor::*[2]'), 1800, 6) }
    }
    const people = page.getByRole('button', { name: /^People/ }).first()
    if (await people.count()) {
      await people.scrollIntoViewIfNeeded()
      await moveTo(page, people); await callout(page, people.locator('xpath=ancestor::*[2]'), 2000, 6)
    }

    rec.beat(10, 'recap')
    await moveTo(page, [900, 600])
    await S(5)
  },
}
