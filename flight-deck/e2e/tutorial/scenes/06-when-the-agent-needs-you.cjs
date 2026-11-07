// Chapter 6 · When the agent needs you. Beats follow
// docs/tutorial/user/06-when-the-agent-needs-you/script.md; the agents' words
// are replies/06-needs-you.json. The Proposal Writer is put to sleep off camera
// (sleep_agent.py) and Maya's allowance is set through the admin API.

const path = require('path')
const { execFileSync } = require('child_process')

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"], textarea[placeholder^="Asleep"]'
const row = (name) => `button[title="Chat with ${name}"]`
const RUN = path.join(__dirname, '..', '.run')

let mayaId = ''

module.exports = {
  title: 'When the agent needs you',
  settings: { guide: false },

  async setup({ lib }) {
    const admin = await lib.apiAs('admin')
    const users = await admin('GET', '/fd/admin/users')
    const list = Array.isArray(users) ? users : users.users
    mayaId = list.find((u) => u.email === 'maya@northwind.example.com').id
    // A small daily allowance, so the bar reads "N of 20" in beat 10.
    await admin('PUT', `/fd/admin/users/${mayaId}`, { messages_per_day: 20 })
  },

  async before({ page, lib }) {
    // The Proposal Writer's chat opened once already: in beat 8 it dozes off
    // while its chat is on screen, which is when the deck says "is asleep".
    await page.locator(row('Proposal Writer')).first().click()
    await page.locator(CHAT_INPUT).first().waitFor()
    await lib.sleep(2000)
    await page.locator(row('Inbox Assistant')).first().click()
    await page.locator(CHAT_INPUT).first().waitFor()
    await lib.sleep(1500)
    await page.mouse.move(1100, 600)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const box = () => page.locator(CHAT_INPUT).first()
    const idle = async (ms = 60000) => {
      const end = Date.now() + ms
      await S(1)
      while (Date.now() < end && await page.getByRole('button', { name: 'Stop' }).count()) await S(0.4)
    }

    rec.beat(1, 'the Inbox Assistant'); await S(4)

    rec.beat(2, 'ask for a reply')
    await click(page, box())
    await type(page, "Reply to the Lindqvist email about Thursday's call.")
    await page.keyboard.press('Enter')

    rec.beat(3, 'it asks')
    const ask = page.getByRole('dialog').filter({ hasText: 'Which time should I offer' }).first()
    await ask.waitFor({ timeout: 30000 })
    await S(3)
    await callout(page, ask, 2500, 6)

    rec.beat(4, 'answer')
    await click(page, ask.getByText('Friday 10:00', { exact: true }))
    await S(1)
    await click(page, ask.getByRole('button', { name: 'Send' }))
    await idle(); await S(4)

    rec.beat(5, 'a slow request')
    await click(page, page.locator(row('Research Assistant')).first(), { offset: [-30, 0] })
    await box().waitFor(); await S(1)
    await click(page, box())
    await type(page, 'Pull together every price change our competitors announced this year.', { cps: 20 })
    await page.keyboard.press('Enter')
    await S(2)

    rec.beat(6, 'write while it works')
    await click(page, box())
    await type(page, 'Also note which ones were temporary offers.', { cps: 18 })
    await page.keyboard.press('Enter')
    const waiting = page.getByText(/Sends when Research Assistant is free/).first()
    await waiting.waitFor({ timeout: 10000 })
    await S(1)
    await callout(page, waiting, 2500, 8)

    rec.beat(7, 'send at next step')
    const now = page.getByRole('button', { name: 'Send at next step' }).first()
    await moveTo(page, now); await callout(page, now, 1500, 6)
    await click(page, now)
    await idle(); await S(4)

    await click(page, page.locator(row('Proposal Writer')).first(), { offset: [-30, 0] })
    await S(2)
    // Cut point: it falls asleep with its chat open (what the idle timer does).
    rec.beat('7x', 'cut: the Proposal Writer falls asleep')
    execFileSync('python3', ['-I', path.join(__dirname, '..', 'sleep_agent.py'), RUN, 'proposal-writer'], { stdio: 'inherit' })
    const asleep = page.getByText(/Proposal Writer is asleep/).first()
    await asleep.waitFor({ timeout: 30000 })
    rec.beat(8, 'an asleep agent')
    await S(2)
    await callout(page, asleep, 2500, 8)

    rec.beat(9, 'wake it')
    await click(page, page.getByRole('button', { name: 'Wake up now' }).first())
    await page.getByText(/Proposal Writer is asleep|Waking/).first().waitFor({ state: 'detached', timeout: 90000 }).catch(() => {})
    await S(2)
    await click(page, box())
    await type(page, 'Send me the Lindqvist intro again.', { cps: 18 })
    await page.keyboard.press('Enter')
    await idle(); await S(3)

    rec.beat(10, 'the allowance bar')
    const bar = page.getByText(/messages left today/).first()
    await moveTo(page, bar); await callout(page, bar, 3000, 6)
    await S(2)

    // Cut point: the allowance runs out (set to what's used), and one free reset.
    rec.beat('10x', 'cut: allowance spent')
    const admin = await lib.apiAs('admin')
    const maya = await lib.apiAs('maya')
    const q = await maya('GET', '/fd/quota')
    await admin('PUT', `/fd/admin/users/${mayaId}`, { messages_per_day: Math.max(1, q.messages.used) })
    await admin('PUT', `/fd/admin/users/${mayaId}/usage/resets`, { balance: 1 })
    await page.reload(); await page.locator(row('Proposal Writer')).first().waitFor()
    await page.locator(row('Proposal Writer')).first().click()
    await S(2)

    rec.beat(11, 'spent')
    const spent = page.getByText(/used up|You've used/).first()
    await spent.waitFor({ timeout: 15000 })
    await callout(page, spent, 2500, 6)

    // Both ways out are on the spent bar: point at each, then use the reset
    // (after it, the bar no longer offers own keys).
    rec.beat(12, 'a free reset')
    const reset = page.getByRole('button', { name: /Use a free reset|Free reset/ }).first()
    await moveTo(page, reset); await callout(page, reset, 2200, 6)

    rec.beat(13, 'or your own keys')
    const own = page.getByRole('button', { name: 'Use my own keys' }).first()
    if (await own.count()) { await moveTo(page, own); await callout(page, own, 2500, 6) }
    await click(page, reset)
    await S(1.5)
    await click(page, page.getByRole('button', { name: 'Reset now' }).first())
    await S(3)

    rec.beat(14, 'wrap')
    await moveTo(page, [1100, 560]); await S(4)
  },
}
