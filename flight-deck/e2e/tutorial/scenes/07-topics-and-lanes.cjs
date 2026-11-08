// Chapter 7 · Topics and lanes. Beats follow
// docs/tutorial/user/07-topics-and-lanes/script.md; the agent's words, and the
// topic titles its model writes, are replies/07-topics.json. Off camera: a
// second topic in lane A (the Aarhus deadlines) and a scheduled task that
// hasn't run. On camera the task runs, as if its time had come.

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const AGENT = 'Research Assistant'
const JOB = {
  name: 'Morning price check', schedule: 'daily 07:30', agent_slug: 'research-assistant',
  prompt: 'Check the e-bike subscription sites for price changes since yesterday and report only what changed.',
  delivery_kind: 'agent', delivery: { chat: true },
}

async function waitIdle(page, lib, ms = 90000) {
  const end = Date.now() + ms
  await lib.sleep(1500)
  while (Date.now() < end) {
    if (!(await page.locator('text=/^(Thinking|Working|Waking up)/').count())) return
    await lib.sleep(500)
  }
  throw new Error('agent still busy after ' + ms + ' ms')
}

async function openChat(page, lib) {
  const row = page.locator(`button[title="Chat with ${AGENT}"]`).first()
  const end = Date.now() + 120000
  while (!(await row.isEnabled().catch(() => false))) {
    if (Date.now() > end) throw new Error(AGENT + ' never became ready')
    await lib.sleep(1000)
  }
  await row.click()
  await page.locator(CHAT_INPUT).first().waitFor()
}

let jobId = null

module.exports = {
  title: 'Topics and lanes',
  settings: { guide: false },

  async setup({ api }) {
    const jobs = await api('GET', '/scheduler/jobs').catch(() => [])
    const list = Array.isArray(jobs) ? jobs : (jobs.jobs || [])
    const have = list.find((j) => j.name === JOB.name)
    jobId = have ? have.id : (await api('POST', '/scheduler/jobs', JOB)).id
  },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await openChat(page, lib)
    await lib.sleep(1500)
    // A second topic: the seed's comparison becomes an earlier one, and gets its title.
    await page.locator('button[title^="Start a new topic"]').first().click()
    await lib.sleep(2500)
    const box = page.locator(CHAT_INPUT).first()
    await box.fill('Find the City of Aarhus tender documents and list the key deadlines.')
    await box.press('Enter')
    await waitIdle(page, lib)
    await lib.sleep(3000)
    // A calm start: the chat open on lane A, nothing hovered.
    await page.reload()
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await openChat(page, lib)
    await lib.sleep(2500)
    // Off the messages, so none shows its hover actions. lib's own move: the
    // recording starts from the cursor position lib keeps.
    await lib.moveTo(page, [1760, 700])
  },

  async run({ page, api, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const lane = (name) => page.getByRole('button', { name: new RegExp('^' + name + ' - ' + AGENT) }).first()
    const box = () => page.locator(CHAT_INPUT).first()
    const topicsBtn = () => page.getByRole('button', { name: 'Topics', exact: true }).first()
    const send = async (text) => {
      await click(page, box())
      await type(page, text)
      await S(0.4)
      await page.keyboard.press('Enter')
    }

    rec.beat(1, 'lane A'); await S(9)

    rec.beat(2, 'the lanes')
    // The four tabs, ringed together.
    const boxes = await Promise.all(['A', 'B', 'C', 'Auto'].map((l) => lane(l).boundingBox()))
    const x = Math.min(...boxes.map((b) => b.x)), y = Math.min(...boxes.map((b) => b.y))
    const tabs = { x, y, width: Math.max(...boxes.map((b) => b.x + b.width)) - x, height: Math.max(...boxes.map((b) => b.y + b.height)) - y }
    for (const l of ['A', 'B', 'C', 'Auto']) { await moveTo(page, lane(l), { speed: 0.7 }); await S(1.2) }
    await callout(page, tabs, 3500, 6)

    rec.beat(3, 'lane B')
    await click(page, lane('B'))
    await box().waitFor()
    await S(2.5)
    await send('Draft five interview questions for the Brightline customer survey.')
    await S(1.2)

    rec.beat(4, 'A stays free')
    await click(page, lane('A'))
    await S(2)
    await callout(page, lane('B'), 1800, 4)
    // B's reply waiting: its blue dot.
    await lane('B').locator('span.bg-sky-400').waitFor({ timeout: 40000 })
    await S(0.8)
    await callout(page, lane('B'), 2400, 4)

    rec.beat(5, 'B answered')
    await click(page, lane('B'))
    await S(4)

    rec.beat(6, 'Auto')
    await click(page, lane('A'))
    await S(1.5)
    // The scheduled task's time has come.
    const ran = api('POST', `/scheduler/jobs/${jobId}/run`)
    await S(0.8)
    await moveTo(page, lane('Auto'))
    await callout(page, lane('Auto'), 1400, 4)
    await click(page, lane('Auto'))
    await ran
    // The answer shows in Auto a moment after the run reports back.
    await page.getByText('One change overnight').first().waitFor({ timeout: 30000 })
    await S(3.5)

    rec.beat(7, 'the Automatic card')
    await click(page, lane('A'))
    const card = page.locator('[data-compact="automated"]').last()
    await card.waitFor({ timeout: 30000 })
    await card.scrollIntoViewIfNeeded()
    await S(1)
    await callout(page, card, 1800, 6)
    await click(page, card.getByRole('button', { name: 'Open' }))
    await S(3)
    await page.keyboard.press('Escape')
    await S(1)

    rec.beat(8, 'new topic')
    const newTopic = page.locator('button[title^="Start a new topic"]').first()
    await moveTo(page, newTopic); await callout(page, newTopic, 1300, 4)
    await click(page, newTopic)
    await S(2)
    await send("Give me a checklist for next week's Lindqvist workshop.")
    await waitIdle(page, lib)
    await S(2.5)

    rec.beat(9, 'Topics')
    await click(page, topicsBtn())
    await page.getByRole('button', { name: 'Rename topic' }).first().waitFor()
    await S(3)

    rec.beat(10, 'rename')
    await click(page, page.getByRole('button', { name: 'Rename topic' }).first())
    await page.keyboard.press(process.platform === 'darwin' ? 'Meta+A' : 'Control+A')
    await type(page, 'Lindqvist workshop prep')
    await page.keyboard.press('Enter')
    await S(2)

    rec.beat(11, 'jump back')
    await click(page, page.getByRole('button', { name: /^E-bike subscription comparison/ }).first())
    await S(3.5)

    rec.beat(12, 'resume')
    await click(page, topicsBtn())
    const aarhus = page.locator('div', { has: page.getByRole('button', { name: /^Aarhus tender deadlines/ }) }).last()
    const resume = aarhus.getByRole('button', { name: 'Resume topic' })
    await resume.waitFor()
    await moveTo(page, resume); await callout(page, resume, 1500, 4)
    await click(page, resume)
    await page.locator('[data-topic="resume"]').last().waitFor()
    await S(2)
    await send('Which of those deadlines comes first?')
    await waitIdle(page, lib)
    await S(3)

    rec.beat(13, 'recap')
    await moveTo(page, [1150, 640])
    await S(6)
  },
}
