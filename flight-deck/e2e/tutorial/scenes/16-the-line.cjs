// Chapter 16 · The Line and notifications. Beats follow
// docs/tutorial/user/16-the-line/script.md. seed_line.py writes three days of
// Line and a waiting proposal; replies/16-line.json answers the hand-over and
// the approved proposal.

const path = require('path')
const { execFileSync } = require('child_process')

const RUN = path.join(__dirname, '..', '.run')

module.exports = {
  title: 'The Line and notifications',
  settings: { guide: false },

  async setup({ api, lib }) {
    const me = await api('GET', '/fd/auth/me').catch(() => null)
    const admin = await lib.apiAs('admin')
    const users = await admin('GET', '/fd/admin/users')
    const maya = (Array.isArray(users) ? users : users.users).find((u) => u.email === 'maya@northwind.example.com').id
    // The Line's agent, and approvals without the judge (whole config back).
    await api('PUT', '/fd/autonomy/notify', { agent: 'inbox-assistant', agent_level: 'needs_you' })
    const cfg = (await api('GET', '/fd/autonomy/config')).config
    await api('PUT', '/fd/autonomy/config', { config: { ...cfg, judge_mode: 'human' } })
    execFileSync('python3', ['-I', path.join(__dirname, '..', 'seed_line.py'), RUN, maya], { stdio: 'inherit' })
    void me
  },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    // The bell and the Line read their counts on a poll.
    await page.reload()
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(3000)
    await page.mouse.move(1100, 600)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const lineRow = page.locator('button[title^="Line"]').first()
    const bell = page.locator('button[title="Notifications"]').first()
    const line = () => page.getByRole('dialog', { name: 'Line' }).first()

    rec.beat(1, 'the line row'); await S(2)
    await moveTo(page, lineRow); await callout(page, lineRow, 2500)
    await S(2)

    rec.beat(2, 'the bell')
    await click(page, bell)
    await S(6)
    await click(page, bell); await S(1)

    rec.beat(3, 'the line')
    await click(page, lineRow)
    await line().waitFor()
    await S(3)
    await page.mouse.move(700, 600)
    await page.mouse.wheel(0, 400); await S(2.5)
    await page.mouse.wheel(0, -400); await S(1.5)

    rec.beat(4, 'filters')
    for (const f of ['Needs you', 'Results', 'All']) {
      await click(page, line().getByRole('button', { name: new RegExp('^' + f) }).first())
      await S(1.6)
    }

    rec.beat(5, 'the failed item')
    await click(page, line().getByText('"Weekly invoice check" failed', { exact: false }).first())
    await S(4)

    rec.beat(6, 'look into it')
    const chip = line().getByRole('button', { name: 'Look into it' }).first()
    await moveTo(page, chip); await callout(page, chip, 1500, 6)
    await click(page, chip)
    await S(1)
    await click(page, line().getByRole('button', { name: /^Hand it over|^Ask$/ }).first())
    await line().getByText(/It timed out/).first().waitFor({ timeout: 90000 }).catch(() => {})
    await S(4)

    rec.beat(7, 'approve the proposal')
    await click(page, line().getByText('Update the open tenders table', { exact: false }).first())
    await S(2.5)
    // Exact: the list row's name includes its "Approve?" pill.
    const approve = line().getByRole('button', { name: 'Approve', exact: true }).first()
    await moveTo(page, approve); await callout(page, approve, 1500, 6)
    await click(page, approve)
    await S(2)

    rec.beat(8, 'done lands')
    await line().getByText(/Done: Update the open tenders table/).first().waitFor({ timeout: 90000 }).catch(() => {})
    await S(4)

    rec.beat(9, 'channels')
    await click(page, line().getByRole('button', { name: /Channels/ }).first())
    await S(4)
    await page.mouse.wheel(0, 400); await S(3)
    await page.mouse.wheel(0, -400); await S(1)

    rec.beat(10, 'mark all read')
    const back = line().getByRole('button', { name: /^Back|Close channels/ }).first()
    if (await back.count()) { await click(page, back); await S(1) } else { await page.keyboard.press('Escape'); await S(0.8) }
    const markAll = page.getByRole('button', { name: /Mark all read/ }).first()
    if (await markAll.count() && await markAll.isEnabled()) await click(page, markAll)
    await S(2)

    rec.beat(11, 'wrap')
    if (await line().count()) await click(page, line().getByRole('button', { name: 'Close' }).first())
    await S(1)
    await moveTo(page, [1100, 560]); await S(4)
  },
}
