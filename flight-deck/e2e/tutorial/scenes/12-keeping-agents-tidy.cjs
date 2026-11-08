// Chapter 12 · Keeping your agents tidy. Beats follow
// docs/tutorial/user/12-keeping-agents-tidy/script.md.
//
// Needs agent sharing on the deck: `FD_AGENT_SHARING=true SCENES=12 run.sh`.
// Maya gets four more agents (eight in all, so the column has a search), and
// Jonas Berg shares his Partner Desk with her (team.cjs). All on the scripted model.

const team = require('../team.cjs')

const MORE = [
  ['Bid Scout', 'New tenders worth a look, every morning'],
  ['Contract Checker', 'Reads contracts for risky clauses'],
  ['Meeting Notes', 'Notes and actions from client meetings'],
  ['Travel Planner', 'Trips to client sites'],
]

module.exports = {
  title: 'Keeping your agents tidy',
  settings: { guide: false },

  async setup({ api }) {
    await team.agents(api, MORE)
    await team.jonasShares()
  },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    const shared = page.getByRole('button', { name: 'Leave Partner Desk' })
    const end = Date.now() + 120000
    while (!(await shared.count()) || !(await page.getByRole('switch', { name: 'Travel Planner power' }).isChecked().catch(() => false))) {
      if (Date.now() > end) throw new Error('the team never showed up')
      await page.reload(); await lib.sleep(3000)
    }
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const column = () => page.getByRole('complementary').first()
    const row = (name) => page.locator('li').filter({ hasText: name }).first()
    const menuFor = async (name) => {
      await moveTo(page, row(name), { offset: [-40, 0] })
      await S(0.5)
      await click(page, page.getByRole('button', { name: `More for ${name}` }))
      await page.getByRole('dialog', { name }).waitFor()
      await S(0.8)
    }

    rec.beat(1, 'eight agents')
    await moveTo(page, page.getByPlaceholder(/^Search agents/).first()); await S(1)
    await callout(page, column().locator('ul').first(), 2600, 6)
    await S(1.5)

    rec.beat(2, 'new group')
    await click(page, page.getByRole('button', { name: 'New group' }))
    const make = page.getByRole('dialog').filter({ hasText: 'Agents in it' }).last()
    await make.waitFor()
    await S(1)
    await click(page, make.getByPlaceholder(/^Name it/))
    await type(page, 'Tenders')
    await S(0.6)
    await click(page, make.getByRole('radiogroup', { name: 'Colour' }).getByRole('radio').nth(3))
    await S(0.5)
    for (const n of ['Bid Scout', 'Proposal Writer']) {
      await click(page, make.getByRole('checkbox', { name: new RegExp(n) }).first())
      await S(0.5)
    }
    await click(page, make.getByRole('button', { name: /Create group/ }))
    await S(2)

    rec.beat(3, 'drag one in')
    // Where to drop it, measured before the drag starts (the column changes during one).
    const header = column().getByText('Tenders', { exact: true }).first()
    const hb = await header.boundingBox()
    await moveTo(page, row('Contract Checker'))
    await page.mouse.down(); await S(0.2)
    await moveTo(page, row('Contract Checker'), { offset: [12, 8] })
    await moveTo(page, [hb.x + hb.width / 2, hb.y + hb.height / 2])
    await S(0.6)
    await page.mouse.up()
    await S(2)

    rec.beat(4, 'edit the group')
    await moveTo(page, header); await S(0.4)
    await click(page, page.getByRole('button', { name: 'Edit group Tenders' }))
    const edit = page.getByRole('dialog').filter({ hasText: 'Agents in it' }).last()
    await edit.waitFor()
    await S(1.5)
    const pinTop = edit.getByText('Pin to the top', { exact: true }).first()
    await moveTo(page, pinTop); await callout(page, pinTop.locator('xpath=ancestor::*[.//button[@role="switch"] or .//input][1]'), 1600, 6)
    await click(page, edit.getByRole('switch').first())
    await S(1)
    await click(page, edit.getByRole('button', { name: /^Save$/ }))
    await S(2)

    rec.beat(5, 'pin an agent')
    await moveTo(page, row('Proposal Writer'), { offset: [-40, 0] }); await S(0.6)
    const pin = page.getByRole('button', { name: 'Pin Proposal Writer' })
    await callout(page, pin, 1200, 4)
    await click(page, pin)
    await S(2)

    rec.beat(6, 'search')
    await click(page, page.getByPlaceholder(/^Search agents/).first())
    await type(page, 'contr')
    await S(2.5)
    await page.keyboard.press('ControlOrMeta+A'); await page.keyboard.press('Backspace')
    await S(1.5)

    rec.beat(7, 'off and on')
    const power = page.getByRole('switch', { name: 'Travel Planner power' })
    await moveTo(page, power); await callout(page, power, 1200, 4)
    await click(page, power)
    await S(3)
    await click(page, power)
    await S(4)

    rec.beat(8, 'info')
    await menuFor('Research Assistant')
    await click(page, page.getByRole('dialog', { name: 'Research Assistant' }).getByRole('button', { name: /^Info/ }))
    const info = page.locator('[role=dialog]').filter({ hasText: 'Intentions' }).last()
    await info.waitFor()
    await S(2.5)
    await click(page, info.getByRole('tab', { name: /Topics/ }).or(info.getByRole('button', { name: /^Topics/ })).first())
    await S(3)
    await click(page, info.getByRole('button', { name: 'Close' }).first())
    await S(1)

    rec.beat(9, 'remove an agent')
    await menuFor('Meeting Notes')
    await click(page, page.getByRole('dialog', { name: 'Meeting Notes' }).getByRole('button', { name: /^Remove agent/ }))
    const rm = page.locator('[role=dialog]').filter({ hasText: 'for good?' }).last()
    await rm.waitFor()
    await S(1.5)
    const keep = rm.getByText(/Want to keep a file/).first()
    await moveTo(page, keep); await callout(page, keep.locator('xpath=ancestor::*[2]'), 2400, 6)
    await click(page, rm.getByRole('button', { name: /^Remove agent$/ }))
    await row('Meeting Notes').waitFor({ state: 'detached', timeout: 30000 }).catch(() => {})
    await S(2)

    rec.beat(10, 'leave a shared agent')
    const leave = page.getByRole('button', { name: 'Leave Partner Desk' })
    await moveTo(page, row('Partner Desk')); await S(0.8)
    await callout(page, row('Partner Desk'), 1600, 4)
    await moveTo(page, leave); await callout(page, leave, 1200, 4)
    // "Leave Partner Desk? You'll lose access until Jonas Berg shares it again." (the browser's own confirm)
    page.once('dialog', (d) => d.accept())
    await click(page, leave)
    await leave.waitFor({ state: 'detached', timeout: 30000 }).catch(() => {})
    await S(2)

    rec.beat(11, 'recap')
    await moveTo(page, [1100, 600])
    await S(5)
  },
}
