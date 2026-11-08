// Chapter 24 · Crew: projects, live sites and the terminal. Beats follow
// docs/tutorial/user/24-crew-projects-sites/script.md. Builds on Chapter 23's
// project: `KEEP_RUN=1 SCENES=24 run.sh` on the deck scene 23 left (Maya's
// Crew is set up there, and the tender deadlines page is made and merged).
// Crew from a chat isn't filmed.

const crew = require('../crew.cjs')

module.exports = {
  title: 'Crew: projects, live sites and the terminal',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    // Crew's subtitle says how many sites are live once one is: find it by its sidebar.
    const d = () => page.locator('[role=dialog]').filter({ hasText: 'Overview' }).filter({ hasText: 'Live sites' }).last()
    const openCrew = async () => {
      await click(page, page.locator('button[title^="Crew"]').first())
      await d().waitFor()
      await S(1.5)
    }

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'a project')
    await openCrew()
    await click(page, d().getByText(crew.PROJECT, { exact: true }).first())
    await S(2)
    const finished = d().getByText('Finished', { exact: true }).first()
    await moveTo(page, finished); await callout(page, finished.locator('xpath=ancestor::*[3]'), 2200, 6)
    const env = d().getByText('Environment', { exact: true }).first()
    await moveTo(page, env); await callout(page, env.locator('xpath=ancestor::*[3]'), 2800, 6)
    const tasks = d().getByText('Tasks', { exact: true }).last()
    await moveTo(page, tasks); await callout(page, tasks.locator('xpath=ancestor::*[3]'), 2200, 6)

    rec.beat(3, 'the terminal')
    await click(page, d().getByRole('button', { name: /Open a terminal here/ }).first())
    await S(3)
    await page.keyboard.type('ls', { delay: 120 })
    await page.keyboard.press('Enter')
    await S(3)
    await page.keyboard.press('Escape')
    await S(1)
    if (!(await d().count())) await openCrew()

    rec.beat(4, 'publish a site')
    await click(page, d().getByText('Live sites', { exact: true }).first())
    await S(1.5)
    await click(page, d().getByRole('button', { name: /^Publish$/ }).first())
    // The panel slides in over Crew: its parts are found on the page.
    const pub = page
    await page.getByText(/Its address/).first().waitFor()
    await S(1.5)
    const made = pub.getByText('What a task made').first()
    await moveTo(page, made); await callout(page, made.locator('xpath=..'), 1600, 6)
    const address = pub.getByText(/Its address/).first()
    await moveTo(page, address); await callout(page, address.locator('xpath=..'), 2000, 6)
    await click(page, pub.getByRole('button', { name: /^Publish$/ }).last())
    await S(3)

    rec.beat(5, 'open it')
    const url = `${lib.BASE}/vfs/${crew.PROJECT}/`
    await page.goto(url)
    await S(5)
    await page.goBack()
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await S(1.5)

    rec.beat(6, 'stop, start, remove')
    await openCrew()
    await click(page, d().getByText('Live sites', { exact: true }).first())
    await S(2)
    for (const name of [/^Stop/, /^Start/]) {
      const b = d().getByRole('button', { name }).first()
      if (await b.count()) { await click(page, b); await S(2) }
    }
    const remove = d().getByRole('button', { name: /^Remove/ }).first()
    if (await remove.count()) {
      page.once('dialog', (dlg) => dlg.accept())
      await click(page, remove)
      await S(1)
      const yes = d().getByRole('button', { name: /^(Yes|Remove it)/ }).first()
      if (await yes.count()) await click(page, yes)
      await S(2)
    }

    rec.beat(7, 'tidy up')
    await click(page, d().getByText(crew.PROJECT, { exact: true }).first())
    await S(1.5)
    const tidy = d().getByRole('button', { name: /^Tidy up/ }).first()
    await moveTo(page, tidy); await callout(page, tidy, 1600, 6)
    await click(page, tidy)
    await S(1)
    await click(page, d().getByRole('button', { name: /Yes, clear them/ }).first())
    await S(2.5)

    rec.beat(8, 'recap')
    await moveTo(page, [1100, 600])
    await S(5)
  },
}
