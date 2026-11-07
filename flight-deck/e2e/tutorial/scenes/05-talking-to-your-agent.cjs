// Chapter 5 · Talking to your agent. Beats follow
// docs/tutorial/user/05-talking-to-your-agent/script.md; the agent's words are
// replies/05-talking.json. Skill cards come from the deck's fast tier, so they
// read best with TUTORIAL_KEY_FILE set (a real model writes them).

const fs = require('fs')
const path = require('path')

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const row = (name) => `button[title="Chat with ${name}"]`
const FILES = path.join(__dirname, '..', '.run', 'files')

// A one-page PDF, written by hand (no PDF library needed for a stand-in).
function tinyPdf(title) {
  const text = `BT /F1 20 Tf 72 720 Td (${title}) Tj ET`
  const objs = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
    `<< /Length ${text.length} >>\nstream\n${text}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  ]
  let out = '%PDF-1.4\n'; const offs = []
  objs.forEach((o, i) => { offs.push(out.length); out += `${i + 1} 0 obj\n${o}\nendobj\n` })
  const xref = out.length
  out += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n` + offs.map((o) => String(o).padStart(10, '0') + ' 00000 n \n').join('')
  out += `trailer\n<< /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`
  return Buffer.from(out, 'latin1')
}

module.exports = {
  title: 'Talking to your agent',
  settings: { guide: false },

  async setup() {
    fs.mkdirSync(FILES, { recursive: true })
    fs.writeFileSync(path.join(FILES, 'price-list-november.csv'),
      'service,monthly_eur,min_term_months\nSwapfiets Power 7,79,1\nDance,69,6\nRebike,59,12\n')
    fs.writeFileSync(path.join(FILES, 'northwind-pricing-policy.pdf'), tinyPdf('Northwind pricing policy'))
  },

  async before({ page, lib }) {
    await page.locator(row('Research Assistant')).first().click()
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

    rec.beat(1, 'the chat'); await S(4)

    rec.beat(2, 'write a request')
    await click(page, box())
    await type(page, 'Chart our monthly price against Dance and Swapfiets from the competitors table,')
    await page.keyboard.down('Shift'); await page.keyboard.press('Enter'); await page.keyboard.up('Shift')
    await type(page, 'and save a one-page note on where we stand.')
    await S(1)

    rec.beat(3, 'send; activity')
    await page.keyboard.press('Enter')
    await S(2.5)
    const activity = page.getByText(/^Activity/i).last()
    await callout(page, activity, 2500, 6).catch(() => {})
    await idle()
    await S(1)

    rec.beat(4, 'open a step')
    const last = page.getByText(/^Activity/i).last()
    await click(page, last)
    await S(1)
    await click(page, page.getByText(/^write$/i).last()).catch(() => {})
    await S(3)
    await click(page, last); await S(0.5)

    rec.beat(5, 'the reply and its cards')
    await page.mouse.move(1100, 500)
    await page.mouse.wheel(0, -500); await S(2.5)
    await callout(page, page.getByRole('button', { name: 'Download' }).last(), 2500, 6).catch(() => {})
    await page.mouse.wheel(0, 900); await S(2)

    rec.beat(6, 'open from Files')
    const filesBtn = page.locator('button[title="Files the agent made in this chat"]').first()
    await click(page, filesBtn)
    await S(1.2)
    // Recent files lists what the chat handed over (the chart's picture and page).
    const opens = page.locator('[role=menu] button[title="Open"]')
    await opens.first().waitFor()
    await click(page, (await opens.count()) > 1 ? opens.nth(1) : opens.first())
    await S(4)
    await page.keyboard.press('Escape'); await S(1)

    rec.beat(7, 'files menu, show in library')
    await click(page, filesBtn)
    await S(1)
    const lib1 = page.locator('[role=menu] button[title="Show in library"]').first()
    if (await lib1.count()) { await moveTo(page, lib1); await callout(page, lib1, 2500, 6) }
    await page.keyboard.press('Escape'); await S(1)

    rec.beat(8, 'a next step')
    const chip = page.getByRole('button', { name: "Check Dance's terms" }).first()
    await moveTo(page, chip); await callout(page, chip, 1500, 6)
    await click(page, chip)
    await idle(); await S(2)

    rec.beat(9, 'stop')
    await click(page, box())
    await type(page, 'Do a full market scan of every e-bike subscription in Germany, city by city.', { cps: 22 })
    await page.keyboard.press('Enter')
    await S(3)
    const stop = page.getByRole('button', { name: 'Stop' }).first()
    await moveTo(page, stop); await callout(page, stop, 1200, 6)
    await click(page, stop)
    await idle(); await S(2)

    rec.beat(10, 'attach with +')
    const chooser = page.waitForEvent('filechooser')
    await click(page, page.locator('button[title="Attach files"]').first())
    await (await chooser).setFiles(path.join(FILES, 'price-list-november.csv'))
    await S(2.5)

    rec.beat(11, 'drag a file onto the chat')
    const pdf = fs.readFileSync(path.join(FILES, 'northwind-pricing-policy.pdf')).toString('base64')
    const dt = await page.evaluateHandle(({ b64 }) => {
      const bin = atob(b64); const bytes = new Uint8Array(bin.length)
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
      const d = new DataTransfer(); d.items.add(new File([bytes], 'northwind-pricing-policy.pdf', { type: 'application/pdf' })); return d
    }, { b64: pdf })
    await moveTo(page, [1000, 520])
    await page.dispatchEvent(CHAT_INPUT, 'dragenter', { dataTransfer: dt })
    await page.dispatchEvent(CHAT_INPUT, 'dragover', { dataTransfer: dt })
    await S(1.8)
    await page.dispatchEvent(CHAT_INPUT, 'drop', { dataTransfer: dt })
    await S(2.5)

    rec.beat(12, 'ask about it')
    await click(page, box())
    await type(page, 'Which of these prices changed since last month?')
    await page.keyboard.press('Enter')
    await idle(); await S(4)

    rec.beat(13, 'what can I do')
    await click(page, page.locator('button[title="Things this agent can do for you"]').first())
    await S(3)

    rec.beat(14, 'a card that asks first')
    let card = page.locator('button:has([title="Asks you for details first"])').first()
    if (!(await card.count())) card = page.locator('[role=dialog] button[title], [data-radix-popper-content-wrapper] button[title]').first()
    if (await card.count()) {
      await click(page, card)
      await S(1.5)
      const field = page.locator('[role=dialog] textarea, [role=dialog] input[type=text]').first()
      if (await field.count()) { await click(page, field); await type(page, 'Lindqvist Logistics') }
      const start = page.getByRole('button', { name: /^Start/ }).first()
      if (await start.count()) await click(page, start)
    } else {
      await page.keyboard.press('Escape')
    }
    await S(3)

    rec.beat(15, 'send to another agent')
    const reply = page.locator('.group').filter({ hasText: "Here's where we stand" }).last()
    await reply.scrollIntoViewIfNeeded()
    await moveTo(page, reply)
    await S(1)
    await click(page, reply.locator('button[title="Send to another agent"]').first())
    await S(1)
    await click(page, page.getByRole('button', { name: 'Proposal Writer' }).last())

    rec.beat(16, 'the Proposal Writer has it')
    await idle(); await S(5)
  },
}
