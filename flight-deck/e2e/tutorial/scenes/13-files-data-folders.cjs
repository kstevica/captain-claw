// Chapter 13 · Files, data and shared folders. Beats follow
// docs/tutorial/user/13-files-data-folders/script.md. Needs TUTORIAL_KEY_FILE:
// the libraries' summaries are written by the deck's real model.

const fs = require('fs')
const path = require('path')

const CHAT_INPUT = 'textarea[placeholder^="Ask anything"], textarea[placeholder^="Message"]'
const row = (name) => `button[title="Chat with ${name}"]`
const FILES = path.join(__dirname, '..', '.run', 'files')

async function send(page, lib, agent, text) {
  await page.locator(row(agent)).first().click()
  const box = page.locator(CHAT_INPUT).first()
  await box.waitFor()
  await box.fill(text)
  await box.press('Enter')
  await lib.sleep(2000)
  const end = Date.now() + 60000
  while (Date.now() < end && await page.getByRole('button', { name: 'Stop' }).count()) await lib.sleep(500)
}

// The table's card is one button; the list re-renders as summaries arrive, so
// a click can land mid-render: try again if the table didn't open.
async function openTable(page, lib) {
  const card = page.getByRole('dialog').getByRole('button').filter({ hasText: 'open_tenders' }).first()
  for (let i = 0; i < 3; i++) {
    await card.waitFor()
    await lib.click(page, card)
    if (await page.getByText(/Rows/).first().waitFor({ timeout: 6000 }).then(() => true, () => false)) return
  }
}

module.exports = {
  title: 'Files, data and shared folders',
  settings: { guide: false },

  async setup() {
    fs.mkdirSync(FILES, { recursive: true })
    fs.writeFileSync(path.join(FILES, 'price-list-november.csv'),
      'service,monthly_eur,min_term_months\nSwapfiets Power 7,79,1\nDance,69,6\nRebike,59,12\n')
  },

  // Off camera: the files and tables, and their summaries.
  async before({ page, lib }) {
    await page.locator(row('Research Assistant')).first().waitFor()
    await send(page, lib, 'Research Assistant', 'Chart our monthly price against Dance and Swapfiets from the competitors table, and save a one-page note on where we stand.')
    await send(page, lib, 'Proposal Writer', 'Draft the Lindqvist proposal outline and keep the open tenders in a table.')
    await page.locator('button[title^="File library"]').first().click()
    // The summary's title is the model's words; the file name is fixed. Wait
    // for both files of this chapter and their summaries (tags appear with them).
    await page.getByText('lindqvist-proposal-outline.md', { exact: false }).first().waitFor({ timeout: 180000 })
    await page.getByText('where-we-stand.md', { exact: false }).first().waitFor({ timeout: 180000 })
    await lib.sleep(1500)
    await page.keyboard.press('Escape'); await lib.sleep(800)
    await page.locator('button[title^="Data library"]').first().click()
    await openTable(page, lib)
    await page.getByText(/Key facts/i).first().waitFor({ timeout: 120000 })
    await page.keyboard.press('Escape'); await lib.sleep(500)
    await page.keyboard.press('Escape'); await lib.sleep(800)
    await page.locator(row('Research Assistant')).first().click()
    await lib.sleep(1500)
    await page.mouse.move(1100, 600)
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const dlg = () => page.getByRole('dialog').last()
    // Close whatever is open (a sheet, then its dialog), the way a person would.
    const closeAll = async () => {
      for (let i = 0; i < 4 && await page.getByRole('dialog').count(); i++) {
        const x = page.getByRole('dialog').last().getByRole('button', { name: 'Close' }).first()
        if (await x.count()) await x.click().catch(() => page.keyboard.press('Escape'))
        else await page.keyboard.press('Escape')
        await S(0.6)
      }
    }

    rec.beat(1, 'the user view'); await S(5)

    rec.beat(2, 'the file library')
    await click(page, page.locator('button[title^="File library"]').first())
    await page.getByText('Every file your agents made', { exact: false }).first().waitFor()
    await S(6)

    rec.beat(3, 'filters')
    await click(page, dlg().getByRole('button', { name: /^Plan/ }).first()); await S(1.5)
    await click(page, dlg().getByRole('button', { name: /^Proposal Writer/ }).first()); await S(1.5)
    await click(page, dlg().getByRole('button', { name: /^All files/ }).first()); await S(0.6)
    await click(page, dlg().getByRole('button', { name: /^All agents/ }).first()); await S(1.5)

    rec.beat(4, 'search inside')
    const search = dlg().locator('input[placeholder^="Search summaries"]').first()
    await click(page, search)
    await type(page, '€48,000')
    await S(3)

    rec.beat(5, 'open the outline')
    await click(page, dlg().getByText('lindqvist-proposal-outline.md', { exact: false }).first())
    await S(3)

    rec.beat(6, 'open it')
    await click(page, dlg().getByRole('button', { name: 'Open' }).first())
    await S(4)
    await page.keyboard.press('Escape'); await S(1)

    rec.beat(7, 'public link')
    await click(page, page.getByRole('button', { name: /Share — public link|Public link/ }).first())
    await S(2.5)
    const create = page.getByRole('button', { name: 'Create public link' }).first()
    if (await create.count()) {
      await click(page, create)
      await page.getByText(/Link created|Anyone with the link/).first().waitFor({ timeout: 15000 }).catch(() => {})
    }
    await S(5)

    rec.beat(8, 'agent chat')
    await page.keyboard.press('Escape'); await S(1)
    const chat = page.getByRole('button', { name: /Chat with Proposal Writer|Agent chat/ }).first()
    if (await chat.count()) { await moveTo(page, chat); await callout(page, chat, 2000, 6) }
    await S(1)

    rec.beat(9, 'the data library')
    await closeAll()
    await click(page, page.locator('button[title^="Data library"]').first())
    await S(2)
    await openTable(page, lib)
    await S(2)

    rec.beat(10, 'key facts and rows')
    const facts = page.getByText(/Key facts/i).first()
    await moveTo(page, facts); await callout(page, facts, 2500, 10)
    await S(4)

    rec.beat(11, 'export')
    await click(page, page.getByRole('button', { name: /^Export/ }).first())
    await S(1.2)
    const xl = page.getByRole('menuitem', { name: /Excel/ }).or(page.getByRole('button', { name: /Excel/ })).first()
    if (await xl.count()) {
      const dl = page.waitForEvent('download', { timeout: 10000 }).catch(() => null)
      await click(page, xl)
      await dl
    }
    await S(2)

    rec.beat(12, 'a shared folder')
    await closeAll()
    await click(page, page.locator('button[title^="Shared folders"]').first())
    await S(2.5)
    await click(page, page.getByRole('button', { name: 'New folder' }).first())
    await S(0.8)
    await type(page, 'Pricing review')
    await click(page, page.getByRole('button', { name: 'Create' }).first())
    await S(2.5)

    rec.beat(13, 'add files')
    const chooser = page.waitForEvent('filechooser')
    await click(page, page.getByRole('button', { name: 'Add files' }).first())
    await (await chooser).setFiles(path.join(FILES, 'price-list-november.csv'))
    await S(3)

    rec.beat(14, 'share with people')
    await click(page, page.getByRole('button', { name: /^More for Pricing/ }).first())
    await S(1.2)
    const share = page.getByText('Share with people').first()
    await callout(page, share, 1500, 10)
    await click(page, share)
    await S(3)
    // Back to the folder: close the share sheet and the folder menu, keep Shared folders.
    for (let i = 0; i < 3 && (await page.getByText('Download as .zip').count() || await page.getByRole('dialog').filter({ hasText: /^Share/ }).count()); i++) {
      await page.keyboard.press('Escape'); await S(0.6)
    }

    rec.beat(15, 'its address')
    const addr = page.getByText(/vfs:Pricing-review/).first()
    if (await addr.count()) { await moveTo(page, addr); await callout(page, addr, 3000, 6) }
    await S(1)

    rec.beat(16, 'hand it to an agent')
    await closeAll()
    await click(page, page.locator(row('Research Assistant')).first(), { offset: [-30, 0] })
    const box = page.locator(CHAT_INPUT).first()
    await click(page, box)
    await type(page, 'Read vfs:Pricing-review/price-list-november.csv and tell me what stands out.', { cps: 22 })
    await page.keyboard.press('Enter')
    await S(2)
    const end = Date.now() + 60000
    while (Date.now() < end && await page.getByRole('button', { name: 'Stop' }).count()) await S(0.5)
    await S(4)

    rec.beat(17, 'drive and onedrive')
    await click(page, page.locator('button[title^="Shared folders"]').first())
    await S(2)
    const drive = page.getByRole('button', { name: 'Connect Google Drive' }).first()
    if (await drive.count()) { await moveTo(page, drive); await callout(page, drive, 2500, 6) }
    await S(1)

    rec.beat(18, 'wrap')
    await closeAll(); await S(1)
    await moveTo(page, [1100, 560]); await S(4)
  },
}
