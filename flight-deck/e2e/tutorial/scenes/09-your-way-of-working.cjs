// Chapter 9 · Teach it your way of working. Beats follow
// docs/tutorial/user/09-your-way-of-working/script.md. Needs TUTORIAL_KEY_FILE:
// the Tender Writer runs on the team's real model, which reads the documents
// (make_docs.py) and answers the last question. The read and the answer are
// real, so their words differ a little from take to take.

const fs = require('fs')
const path = require('path')
const { execFileSync } = require('child_process')

const HERE = path.join(__dirname, '..')
const REPO = path.join(HERE, '..', '..', '..')
const DOCS = path.join(HERE, '.run', 'docs')
const AGENT = 'Tender Writer'
const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const MIME = {
  '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  '.pdf': 'application/pdf',
}
const doc = (name) => path.join(DOCS, name)
// When the agent was created. A read in its first minutes, while its own
// first-start model calls run, can take minutes: the take waits until it's settled.
let spawnedAt = 0
const SETTLE_MS = 150000

async function waitIdle(page, lib, ms = 120000) {
  const end = Date.now() + ms
  await lib.sleep(1500)
  while (Date.now() < end) {
    if (!(await page.locator('text=/^(Thinking|Working|Waking up)/').count())) return
    await lib.sleep(500)
  }
  throw new Error('agent still busy after ' + ms + ' ms')
}

/** Drop files on `target` the way a browser does: dragenter (the dialog's
 *  "Drop to add" cover shows), a moment, then the drop. */
async function dropFiles(page, target, files, lib) {
  const items = files.map((f) => ({ name: path.basename(f), type: MIME[path.extname(f)] || '', b64: fs.readFileSync(f).toString('base64') }))
  const dt = await page.evaluateHandle((items) => {
    const dt = new DataTransfer()
    for (const it of items) {
      const bin = atob(it.b64)
      const bytes = new Uint8Array(bin.length)
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
      dt.items.add(new File([bytes], it.name, { type: it.type }))
    }
    return dt
  }, items)
  await target.dispatchEvent('dragenter', { dataTransfer: dt })
  await target.dispatchEvent('dragover', { dataTransfer: dt })
  await lib.sleep(1600)
  await target.dispatchEvent('drop', { dataTransfer: dt })
}

module.exports = {
  title: 'Teach it your way of working',
  settings: { guide: false },

  async setup({ api, lib }) {
    // The documents, made fresh (no binaries in the repo).
    execFileSync('uv', ['run', 'python', path.join(HERE, 'make_docs.py'), DOCS], { cwd: REPO, stdio: 'inherit' })
    // The Tender Writer from Chapter 4, on the team's real model.
    const procs = await api('GET', '/fd/processes')
    const list = Array.isArray(procs) ? procs : (procs.processes || [])
    if (!list.some((p) => p.name === AGENT)) {
      spawnedAt = Date.now()
      await api('POST', '/fd/spawn-process', {
        name: AGENT, description: 'Tender responses in the Northwind style', archetype: 'rfp-responder',
        botport_enabled: false, web_enabled: true, web_port: 0,
      })
    }
  },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    const row = page.locator(`button[title="Chat with ${AGENT}"]`).first()
    const end = Date.now() + 180000
    while (!(await row.isEnabled().catch(() => false))) {
      if (Date.now() > end) throw new Error(AGENT + ' never became ready')
      await lib.sleep(1000)
    }
    await row.click()
    await page.locator(CHAT_INPUT).first().waitFor()
    // Its skill cards come from its model: let them arrive, and the agent settle.
    await lib.sleep(Math.max(8000, SETTLE_MS - (Date.now() - spawnedAt)))
    await lib.moveTo(page, [1760, 700])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const onboarding = () => page.getByRole('dialog', { name: `${AGENT}'s onboarding` })
    const nav = (name) => page.getByRole('button', { name: new RegExp('^' + name) }).first()
    // The row's ⋯ shows on hover, beside the power switch: hover the row, then
    // click the ⋯ where it is now.
    const openOnboarding = async () => {
      await moveTo(page, page.locator(`button[title="Chat with ${AGENT}"]`).first(), { offset: [-40, 0] })
      await S(0.5)
      await click(page, page.getByRole('button', { name: `More for ${AGENT}` }))
      await S(0.8)
      await click(page, page.getByRole('menuitem', { name: /^Onboarding/ }).or(page.getByRole('button', { name: /^Onboarding/ })).first())
    }

    rec.beat(1, 'the Tender Writer'); await S(7)

    rec.beat(2, 'Onboarding')
    await openOnboarding()
    await onboarding().waitFor()
    await S(3.5)
    const add = page.getByRole('button', { name: 'Add documents' }).first()
    await moveTo(page, add); await callout(page, add, 1500, 6)
    await click(page, add)

    rec.beat(3, 'your documents')
    const zone = page.getByText('Drop your documents here, or choose them').first()
    await zone.waitFor()
    await S(1.5)
    await moveTo(page, zone)
    await dropFiles(page, zone, [doc('Northwind writing guide.docx'), doc('Northwind day rates 2026.xlsx')], lib)
    await page.getByText('Northwind day rates 2026.xlsx').first().waitFor()
    await S(2)
    const upload = page.getByRole('button', { name: 'Upload' }).first()
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), click(page, upload)])
    await chooser.setFiles(doc('Tender process.pdf'))
    await page.getByText('Tender process.pdf').first().waitFor()
    await S(1.5)
    const library = page.getByRole('button', { name: 'From your library' }).first()
    await moveTo(page, library); await callout(page, library, 1800, 6)

    rec.beat(4, 'what it is, how to use it')
    const what = page.getByPlaceholder(/^e\.g\. Our refund policy/).last()
    await click(page, what)
    await type(page, 'Our tender process, from go/no-go to submission')
    await S(0.6)
    const usage = page.getByRole('radiogroup', { name: /Tender process\.pdf/ })
    await moveTo(page, usage); await callout(page, usage, 1600, 6)
    await click(page, usage.getByRole('radio', { name: 'Procedures' }))
    await S(1.5)

    rec.beat(5, 'the spreadsheet as tables')
    const tables = page.getByText(/Also 2 tables Tender Writer can query/).first()
    await moveTo(page, tables); await callout(page, tables, 2400, 6)

    rec.beat(6, 'how you work')
    await click(page, page.locator('#setup-instructions'))
    await type(page, 'Write in British English. Never promise a start date.')
    await S(1)

    rec.beat(7, 'usage')
    // The usage note is also in the phone layout's (hidden) block: take the shown one.
    const cost = page.getByText(/Tender Writer's own model/).filter({ visible: true }).first()
    await moveTo(page, cost); await callout(page, cost, 2600, 6)

    rec.beat(8, 'read')
    await click(page, page.getByRole('button', { name: /^Read 3 documents/ }))
    await page.getByText('Reading your material').first().waitFor()
    await S(3)

    rec.beat(9, 'close it; the bell')
    // The bell rings only for a read nobody watches: close straight away.
    await click(page, page.locator('button[title="Close"]').last())
    await onboarding().waitFor()
    await S(0.8)
    await click(page, onboarding().getByRole('button', { name: 'Close' }))
    await moveTo(page, [1760, 700])
    // By its title: with a badge, the button's accessible name is the count.
    const bell = page.locator('button[title="Notifications"]').first()
    const end = Date.now() + 300000
    while (!/\d/.test(await bell.innerText().catch(() => '')) && Date.now() < end) await S(1)
    rec.beat('9x', 'the bell lights up (cut the wait before this)')
    await S(1.5)
    await moveTo(page, bell); await callout(page, bell, 1300, 6)
    await click(page, bell)
    const notice = page.getByText(/way of working is ready to review/).first()
    await notice.waitFor({ timeout: 60000 })
    await S(2)

    rec.beat(10, 'check first')
    await click(page, notice)
    await page.getByText(`What ${AGENT} starts with`).first().waitFor()
    await S(2)
    // It opens on whichever section it likes: start from Check first.
    await moveTo(page, nav('Check first')); await callout(page, nav('Check first'), 1500, 4)
    await click(page, nav('Check first'))
    await moveTo(page, page.getByText('Check these first').first())
    await S(4)

    rec.beat(11, 'rules')
    await click(page, nav('Rules'))
    await S(2.5)
    const third = page.getByRole('checkbox', { name: 'Leave this out' }).nth(2)
    await click(page, third)
    await S(2.5)

    rec.beat(12, 'skills, facts, ask first, templates, glossary')
    for (const s of ['What it handles', 'Facts', 'When to ask you', 'Templates', 'Glossary']) {
      await click(page, nav(s))
      await S(2.4)
    }

    rec.beat(13, 'apply')
    await click(page, page.getByRole('button', { name: new RegExp('^Apply to ' + AGENT) }))
    await page.getByText(/now works your way/).first().waitFor({ timeout: 60000 })
    await S(5)

    rec.beat(14, 'materials')
    await click(page, page.getByRole('button', { name: /^Done$/ }).last())
    await S(1)
    // Opened from the bell, the review closes to the chat: Onboarding again from the menu.
    await openOnboarding()
    await onboarding().waitFor()
    await S(2.5)
    await click(page, onboarding().getByRole('tab', { name: /^Materials/ }))
    await S(1.5)
    // The model names the documents: the tender process is the one about the process.
    await click(page, onboarding().getByRole('complementary').getByRole('button', { name: /process/i }).first())
    await S(4)

    rec.beat(15, 'ask it')
    await click(page, onboarding().getByRole('button', { name: 'Close' }))
    await S(1)
    await click(page, page.locator(CHAT_INPUT).first())
    await type(page, "What's our day rate for a senior consultant, and when do you need to check with me before quoting?")
    await S(0.5)
    await page.keyboard.press('Enter')
    await waitIdle(page, lib)

    rec.beat(16, 'the answer')
    await moveTo(page, [1760, 700])
    await S(9)
  },
}
