// Chapter 17 · Connecting your accounts, part B: Google connected, then the rest.
// Beats 3b–12 of docs/tutorial/user/17-connecting-accounts/script.md.
//
// On the deck part A left, after Maya connected the demo Google account off
// camera: `KEEP_RUN=1 TUTORIAL_KEY_FILE=… TUTORIAL_GOOGLE_FILE=… SCENES=17b run.sh`.
// Needs the local test mail server (README: Chapter 17). Setup puts today's
// events and three emails in the demo account (google_demo.py) and undoes a
// previous take: Gmail sending off, no signature, no IMAP inbox. The Inbox
// Assistant runs on the team's real model and really reads the demo account.

const fs = require('fs')
const net = require('net')
const path = require('path')
const { execFileSync } = require('child_process')
const lib = require('../lib.cjs')

const HERE = path.join(__dirname, '..')
const REPO = path.join(HERE, '..', '..', '..')
const AGENT = 'Inbox Assistant'
const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const INBOX = 'tenders@northwind.example.com'
const INBOX_PASSWORD = 'northwind-mail-2026'  // the local test server's fixture (README)
const MAIL_HOST = 'mail.northwind.localhost'   // resolves to this machine
const ASK = "What's on my calendar today? And if anything in my inbox needs an answer from me, draft the reply."

// NO_GOOGLE=1: a rehearsal of the beats that don't need the demo account
// (Microsoft, IMAP, Notifications), on any deck.
const GOOGLE = !process.env.NO_GOOGLE

const SLUG = 'inbox-assistant'
const SETTLE_MS = 210000

// A new Inbox Assistant on the team's real model, with no memory of a take
// before. Deleting an agent keeps its folder and the deck's copy of its chat
// (session proc-<slug>), and a new agent of the same name takes both over, so
// both go first.
async function freshAgent(api) {
  const procs = await api('GET', '/fd/processes')
  const list = Array.isArray(procs) ? procs : (procs.processes || [])
  if (list.some((p) => p.slug === SLUG)) await api('DELETE', `/fd/processes/${SLUG}`)
  fs.rmSync(path.join(HERE, '.run', 'fd-data', SLUG), { recursive: true, force: true })
  await api('DELETE', `/fd/chat/sessions/proc-${SLUG}`).catch(() => {})  // none yet: fine
  await api('POST', '/fd/spawn-process', {
    name: AGENT, description: 'Morning email summaries and reply drafts', archetype: 'inbox-manager',
  })
  return Date.now()
}

const reachable = (port) => new Promise((ok) => {
  const s = net.connect(port, '127.0.0.1', () => { s.end(); ok(true) })
  s.on('error', () => ok(false))
})

module.exports = {
  title: 'Connecting your accounts (Google connected)',
  settings: { guide: false },

  async setup({ api }) {
    if (!(await reachable(993))) throw new Error('the test mail server is not running (README: Chapter 17)')
    // The deck first: the seeding below runs long enough for the deck to close
    // this process's idle connection, and a request after it can hit that.
    const acc = await api('GET', '/fd/imap/accounts')
    for (const a of (acc.accounts || acc || [])) await api('DELETE', `/fd/imap/accounts/${encodeURIComponent(a.id)}`)
    if (GOOGLE) {
      const st = await api('GET', '/fd/google/status')
      if (!st.connected) throw new Error('connect the demo Google account first (README: Chapter 17)')
      if (!process.env.TUTORIAL_GOOGLE_FILE) throw new Error('TUTORIAL_GOOGLE_FILE is needed')
      await api('PUT', '/fd/google/gmail-send', { enabled: false, allowed_recipients: [], daily_limit: 50, signature: '' })
      const madeAt = await freshAgent(api)
      execFileSync('uv', ['run', 'python', path.join(HERE, 'google_demo.py'),
        path.join(HERE, '.run', 'fd-data', 'flight-deck.db'), process.env.TUTORIAL_GOOGLE_FILE],
      { cwd: REPO, stdio: 'inherit' })
      // A new agent's own first model call comes ~2½ minutes in (tender_writer.cjs).
      const wait = SETTLE_MS - (Date.now() - madeAt)
      if (wait > 0) { console.log(`   letting the new ${AGENT} settle (${Math.round(wait / 1000)} s)`); await lib.sleep(wait) }
    }
  },

  async before({ page }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    const row = page.locator(`button[title="Chat with ${AGENT}"]`).first()
    const end = Date.now() + 180000
    while (!(await row.isEnabled().catch(() => false))) {
      if (Date.now() > end) throw new Error(AGENT + ' never became ready')
      await lib.sleep(1000)
    }
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const tab = (name) => page.getByRole('tab', { name: new RegExp('^' + name) }).first()
    const replace = async (loc, text) => {
      await click(page, loc)
      await page.keyboard.press('ControlOrMeta+A')
      await type(page, text)
    }

    rec.beat(1, 'the deck'); await S(3)

    rec.beat(2, 'google, connected')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(1)
    await click(page, page.getByRole('button', { name: /^Connections/ }).first())
    await S(1.2)
    if (GOOGLE) {
    await click(page, tab('Google'))
    await S(1.5)
    const granted = page.getByText('Granted access', { exact: true }).first()
    await moveTo(page, granted); await callout(page, granted.locator('xpath=..'), 2600, 6)

    rec.beat(3, 'email sending')
    const sending = page.getByText('Email sending', { exact: true }).first()
    await sending.scrollIntoViewIfNeeded()
    await moveTo(page, sending); await callout(page, sending.locator('xpath=..'), 1800, 6)
    await click(page, page.getByText('Let my agents send email from this account').first())
    await S(0.8)
    await click(page, page.getByPlaceholder(/^alice@example\.com/).first())
    await type(page, '@northwind.example.com')
    await page.keyboard.press('Enter')
    await type(page, '@aarhus-kommune.example')
    await S(0.5)
    const limit = page.getByText('Daily limit', { exact: true }).first().locator('xpath=following::input[1]')
    await replace(limit, '20')
    await S(0.8)

    rec.beat(4, 'signature')
    const sig = page.getByPlaceholder(/Drafted by my AI assistant/).first()
    await sig.scrollIntoViewIfNeeded()
    await click(page, sig)
    await type(page, 'Maya Novak')
    await page.keyboard.press('Enter')
    await type(page, 'Northwind Advisory')
    await S(0.6)
    await click(page, page.getByRole('button', { name: /^Save$/ }).first())
    await S(1.5)

    rec.beat(5, 'recently sent')
    const sent = page.getByText('Recently sent by your agents', { exact: true }).first()
    await sent.scrollIntoViewIfNeeded()
    await moveTo(page, sent); await callout(page, sent.locator('xpath=..'), 1800, 6)
    }

    rec.beat(6, 'microsoft')
    await click(page, tab('Microsoft'))
    await S(1.5)
    const ms = page.getByRole('button', { name: /^Connect Microsoft/ }).first()
    await moveTo(page, ms); await callout(page, ms, 1800, 6)

    rec.beat(7, 'email (imap)')
    await click(page, tab('Email \\(IMAP\\)'))
    await S(1.2)
    await click(page, page.getByRole('button', { name: /^Connect an inbox/ }).first())
    await S(1)
    await click(page, page.getByPlaceholder('you@company.com').first())
    await type(page, INBOX)
    await click(page, page.getByPlaceholder('Work').first())   // leaving the address looks up its servers
    await type(page, 'Tenders')
    await S(1.2)
    await click(page, page.getByPlaceholder('password or app password').first())
    await type(page, INBOX_PASSWORD)
    const incoming = page.getByText('Incoming mail (IMAP)', { exact: true }).first()
    await moveTo(page, incoming); await callout(page, incoming.locator('xpath=..'), 1600, 6)
    await replace(page.getByPlaceholder('imap.example.com').first(), MAIL_HOST)
    await replace(page.getByPlaceholder('smtp.example.com').first(), MAIL_HOST)
    await S(0.6)
    await click(page, page.getByRole('button', { name: /^Connect inbox/ }).first())
    await page.getByRole('button', { name: /^Connect another inbox/ }).first().waitFor({ timeout: 60000 })
    await S(1.5)
    const row = page.getByText(INBOX).first()
    await moveTo(page, row); await callout(page, row.locator('xpath=ancestor::*[3]'), 2200, 6)
    await click(page, row)
    await S(1.2)
    const which = page.getByText('Which agents can use this inbox', { exact: true }).first()
    await which.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'smooth' }))
    await S(0.8)
    await moveTo(page, which); await callout(page, which.locator('xpath=..'), 2200, 6)

    rec.beat(8, 'notifications')
    await click(page, tab('Notifications'))
    await S(1.2)
    const level = page.getByLabel('Telegram: how much of the Line').first()
    if (!(await level.isVisible().catch(() => false))) {
      await click(page, page.getByRole('button', { name: /^Notifications/ }).last())
      await S(1)
    }
    await moveTo(page, level)
    await level.selectOption({ label: 'Needs you' })
    await S(0.8)
    await callout(page, level.locator('xpath=ancestor::label[1]'), 2200, 6)

    if (!GOOGLE) return
    rec.beat(9, 'ask the inbox assistant')
    await page.keyboard.press('Escape')
    await S(1)
    if (await page.getByRole('tablist', { name: 'Connections' }).isVisible().catch(() => false)) {
      await page.keyboard.press('Escape'); await S(1)
    }
    await click(page, page.locator(`button[title="Chat with ${AGENT}"]`).first())
    const box = page.locator(CHAT_INPUT).first()
    await box.waitFor()
    await S(1)
    await click(page, box)
    await type(page, ASK)
    await S(0.6)
    await page.keyboard.press('Enter')
    await S(3)
    const end = Date.now() + 300000
    while (await page.locator('text=/^(Thinking|Working|Waking up)/').count()) {
      if (Date.now() > end) throw new Error('the Inbox Assistant is still working after 5 minutes')
      await sleep(500)
    }
    rec.beat('9x', 'answered (cut the wait before this)')
    await S(2)

    rec.beat(10, 'the answer and the draft')
    const draft = page.getByText(/drafted/i).last()
    if (await draft.count()) {
      await draft.scrollIntoViewIfNeeded()
      await moveTo(page, draft); await callout(page, draft.locator('xpath=..'), 2600, 6)
    }
    await S(4)

    rec.beat(11, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
