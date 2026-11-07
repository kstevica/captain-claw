// Chapter 15 · The Taskboard. Beats follow
// docs/tutorial/user/15-the-taskboard/script.md. Off camera: five requests go
// through the kiosk (replies/15-taskboard.json answers them and the board's
// reading of each), two follow-ups wait on other people, and a scheduled task
// that hasn't run yet is the agents' work. Then the board is read.

const path = require('path')
const { execFileSync } = require('child_process')

const RUN = path.join(__dirname, '..', '.run')
const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'

// [agent, request]: three it does, one it can't, one it does only part of.
const REQUESTS = [
  ['Research Assistant', 'Find the City of Aarhus tender documents and list the key deadlines.'],
  ['Proposal Writer', 'Draft the cover letter for the Hollis & Grey tender.'],
  ['Research Assistant', "Summarise the Brightline feedback from yesterday's call in five bullets."],
  ['Research Assistant', "Book a meeting room for Friday's call with Lindqvist."],
  ['Research Assistant', 'Get the latest Swapfiets student price list.'],
]

// Two loops other people have to close, due next week.
const FOLLOW_UPS = `
import sqlite3, sys, datetime as dt
db, uid = sys.argv[1], sys.argv[2]
now = dt.datetime.now(dt.timezone.utc)
rows = [
  ("demo-fu-lindqvist", "Lindqvist to confirm Friday 10:00", "Anna Lindqvist said she'd confirm the time for Friday's call.", 2),
  ("demo-fu-brightline", "Brightline to send the signed PO", "Brightline Retail promised the signed purchase order this week.", 4),
]
c = sqlite3.connect(db)
for fid, summary, detail, days in rows:
    made = (now - dt.timedelta(days=1)).isoformat()
    due = (now + dt.timedelta(days=days)).isoformat()
    c.execute("INSERT OR REPLACE INTO follow_ups (id, user_id, source, summary, detail, origin_event_id, status,"
              " created_at, follow_up_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
              (fid, uid, "manual", summary, detail, fid, "open", made, due, made))
c.commit()
`

async function waitIdle(page, lib, ms = 90000) {
  const end = Date.now() + ms
  await lib.sleep(1500)
  while (Date.now() < end) {
    if (!(await page.locator('text=/^(Thinking|Working|Waking up)/').count())) return
    await lib.sleep(500)
  }
  throw new Error('agent still busy after ' + ms + ' ms')
}

module.exports = {
  title: 'The Taskboard',
  settings: { guide: false },

  async setup({ api, lib }) {
    const admin = await lib.apiAs('admin')
    const users = await admin('GET', '/fd/admin/users')
    const maya = (Array.isArray(users) ? users : users.users).find((u) => u.email === 'maya@northwind.example.com').id
    // The events store makes its tables when first opened; reading the list opens it.
    await api('GET', '/fd/autonomy/follow-ups')
    execFileSync('python3', ['-I', '-c', FOLLOW_UPS, path.join(RUN, 'fd-data', 'events.db'), maya], { stdio: 'inherit' })
    const jobs = await api('GET', '/scheduler/jobs').catch(() => [])
    const list = Array.isArray(jobs) ? jobs : (jobs.jobs || [])
    if (!list.some((j) => j.name === 'Weekly pipeline report')) {
      await api('POST', '/scheduler/jobs', {
        name: 'Weekly pipeline report', schedule: 'weekly mon 08:00', agent_slug: 'proposal-writer',
        prompt: 'Every Monday, list the open tenders with their deadlines and what is still missing for each.',
        delivery_kind: 'agent', delivery: { chat: true },
      })
    }
  },

  async before({ page, api, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    for (const [agent, text] of REQUESTS) {
      const row = page.locator(`button[title="Chat with ${agent}"]`).first()
      const end = Date.now() + 120000
      while (!(await row.isEnabled().catch(() => false))) {
        if (Date.now() > end) throw new Error(agent + ' never became ready')
        await lib.sleep(1000)
      }
      await row.click()
      const box = page.locator(CHAT_INPUT).first()
      await box.waitFor()
      await box.fill(text)
      await box.press('Enter')
      await waitIdle(page, lib)
    }
    // The board reads a finished turn once it has settled (about a minute),
    // then the agent's model describes it. Sync until all five are sorted.
    const end = Date.now() + 240000
    for (;;) {
      await api('POST', '/fd/taskboard/sync').catch(() => null)
      const needs = await api('GET', '/fd/taskboard/tasks?view=needs_me&limit=50').catch(() => null)
      const done = await api('GET', '/fd/taskboard/tasks?view=done&limit=50').catch(() => null)
      const titles = [...(needs?.items || []), ...(done?.items || [])].map((t) => t.title)
      const sorted = ['Aarhus', 'Hollis', 'Brightline feedback', 'Meeting room', 'Swapfiets student']
        .filter((w) => titles.some((t) => (t || '').includes(w)))
      console.log('   board:', sorted.length, '/ 5 sorted', JSON.stringify(needs?.counts || {}))
      if (sorted.length === 5) break
      if (Date.now() > end) throw new Error('the board never sorted the five requests: ' + JSON.stringify(titles))
      await lib.sleep(10000)
    }
    // Back to the start view, the column calm.
    await page.reload()
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2500)
    await page.mouse.move(1100, 600)
  },

  async run({ page, api, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const board = page.getByRole('dialog', { name: 'Taskboard' })
    const tab = (name) => board.getByRole('tab', { name: new RegExp('^' + name) })
    const task = (title) => board.getByRole('button', { name: new RegExp('^' + title) }).first()
    const btn = (name) => board.getByRole('button', { name }).first()

    rec.beat(1, 'open the board'); await S(2)
    const tile = page.locator('button[title^="Taskboard"]').first()
    await moveTo(page, tile); await callout(page, tile, 2000, 6)
    await click(page, tile)
    await board.waitFor()
    await S(4)

    rec.beat(2, 'the lanes')
    for (const lane of ['Waiting on others', 'Agents working', 'Done', 'All']) {
      await click(page, tab(lane)); await S(lane === 'Done' ? 4 : 3)
    }
    await click(page, tab('Needs me')); await S(2)

    rec.beat(3, 'why is this here')
    await click(page, task('Swapfiets student prices')); await S(3)
    const why = btn(/Why is this here/)
    await moveTo(page, why); await callout(page, why, 1500, 6)
    await click(page, why); await S(6)
    await page.keyboard.press('Escape'); await S(1)

    rec.beat(4, 'done and undo')
    await click(page, btn(/^Done/)); await S(3)
    const undo = btn(/^Undo last change/)
    await moveTo(page, undo); await callout(page, undo, 1500, 6)
    await click(page, undo); await S(3)
    await click(page, btn('Close task')); await S(1)

    rec.beat(5, 'several at once')
    await click(page, board.getByRole('checkbox', { name: /^Pick “Swapfiets/ })); await S(0.6)
    await click(page, board.getByRole('checkbox', { name: /^Pick “Meeting room/ })); await S(1.5)
    await click(page, btn(/^Snooze/)); await S(1.5)
    await click(page, btn(/^Tomorrow 9:00/)); await S(3)
    const undoAll = board.getByRole('button', { name: /^Undo/ }).first()
    await moveTo(page, undoAll); await callout(page, undoAll, 1500, 6)
    await click(page, undoAll); await S(3)

    rec.beat(6, 'hand to an agent')
    await click(page, task('Meeting room for Friday')); await S(2.5)
    await click(page, btn('Who moves next')); await S(1.5)
    await click(page, board.getByRole('option', { name: /^The agent/ }).first()); await S(1.5)
    // A native select: its list doesn't show in a recording, so it is set directly.
    const which = board.getByRole('combobox', { name: 'Which agent' })
    await moveTo(page, which); await callout(page, which, 1200, 4)
    await which.selectOption({ label: 'Inbox Assistant' }); await S(1.5)
    await click(page, board.getByRole('textbox', { name: 'What the agent should do' }))
    await type(page, 'Draft a short email to reception asking them to book the small meeting room for Friday at 10:00, and save it in my files.')
    await S(1)
    await click(page, btn(/^Hand over/)); await S(4)

    rec.beat(7, 'the keys')
    await page.keyboard.press('?'); await S(7)
    await page.keyboard.press('Escape'); await S(1)

    rec.beat(8, 'what the agent did')
    // Off camera: the board reads the agent's turn once it has settled.
    const end = Date.now() + 240000
    for (;;) {
      await api('POST', '/fd/taskboard/sync').catch(() => null)
      const list = await api('GET', '/fd/taskboard/tasks?view=needs_me&limit=50').catch(() => null)
      const room = (list?.items || []).find((t) => (t.title || '').startsWith('Meeting room'))
      const one = room ? await api('GET', '/fd/taskboard/tasks/' + room.id).catch(() => null) : null
      if (one && JSON.stringify(one).includes('"recorded"')) break
      if (Date.now() > end) { console.log('   no proof yet after 4 min'); break }
      await sleep(5000)
    }
    await click(page, btn('Check for new tasks now')); await S(2)
    await click(page, task('Meeting room for Friday')); await S(2)
    await click(page, btn(/^Open bigger/)); await S(2)
    const did = board.getByText('What the agent did').first()
    await did.scrollIntoViewIfNeeded().catch(() => {})
    await moveTo(page, did); await callout(page, did, 2500, 10)
    // Off the label, so the verdict and what was recorded read clearly.
    await moveTo(page, [1560, 640]); await S(5)

    rec.beat(9, 'wrap')
    await click(page, btn(/^Back to the list/)); await S(1.5)
    await click(page, board.getByRole('button', { name: 'Close', exact: true })); await S(1)
    await moveTo(page, [1100, 560]); await S(4)
  },
}
