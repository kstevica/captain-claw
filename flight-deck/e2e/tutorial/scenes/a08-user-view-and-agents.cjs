// Admin video · Chapter 8 · The user view, and the team's agents. Beats follow
// docs/tutorial/admin/08-user-view-and-agents/script.md. On the admin deck after
// Chapter 7. Setup puts kiosk mode on "Selected users", new users not in kiosk,
// and idle agents never asleep, so each take changes them the same way.

module.exports = {
  title: "The user view, and the team's agents",
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api }) {
    await api('PUT', '/fd/admin/config', { kiosk_mode: 'selected', kiosk_new_users: false, agent_idle_stop_minutes: 0 })
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/settings')
    await page.getByText('Kiosk mode', { exact: true }).first().waitFor()
    await lib.sleep(1500)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)

    rec.beat(1, 'settings'); await S(2.5)

    rec.beat(2, 'kiosk mode')
    const kiosk = page.getByText('Kiosk mode', { exact: true }).first()
    await kiosk.scrollIntoViewIfNeeded()
    await S(0.8)
    const modes = page.getByRole('radio', { name: 'Everyone' }).first().locator('xpath=ancestor::*[@role="radiogroup"][1]')
    await moveTo(page, modes); await callout(page, modes.locator('xpath=..'), 2200, 6)
    await click(page, page.getByRole('radio', { name: 'Everyone' }).first())
    await S(2)
    await click(page, page.getByRole('radio', { name: 'Selected users' }).first())
    await S(1.5)
    const newUsers = page.getByText('New users start in kiosk mode').first()
    await moveTo(page, newUsers); await callout(page, newUsers.locator('xpath=ancestor::*[2]'), 1800, 6)
    await click(page, page.getByRole('switch', { name: 'New users start in kiosk mode' })
      .or(page.getByLabel('New users start in kiosk mode')).first())
    await S(1.5)

    rec.beat(3, "the team's agents")
    const docker = page.getByText('Docker containers', { exact: true }).first()
    await docker.scrollIntoViewIfNeeded()
    await moveTo(page, docker); await callout(page, docker.locator('xpath=ancestor::*[2]'), 1800, 6)
    const idle = page.getByText('Put idle agents to sleep', { exact: true }).first()
    await moveTo(page, idle); await callout(page, idle.locator('xpath=ancestor::*[2]'), 1800, 6)
    await click(page, page.getByRole('switch', { name: 'Put idle agents to sleep' })
      .or(page.getByLabel('Put idle agents to sleep')).first())
    await S(1)
    const after = page.getByLabel('Idle time before an agent sleeps').first()
    if (await after.isVisible().catch(() => false)) {
      await moveTo(page, after)
      await after.selectOption({ index: 2 }).catch(() => {})
      await S(1.2)
    }

    rec.beat(4, 'agent files')
    const files = page.getByText('Agent files', { exact: true }).first()
    await files.scrollIntoViewIfNeeded()
    await S(0.8)
    const trusts = page.getByText('Decks this one trusts', { exact: true }).first()
    await moveTo(page, trusts); await callout(page, files.locator('xpath=ancestor::*[2]'), 2600, 6)

    rec.beat(5, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
