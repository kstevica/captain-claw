// Chapter 18 · Talk to your agents from Telegram and WhatsApp. Beats follow
// docs/tutorial/user/18-telegram-whatsapp/script.md. The deck's side only:
// the team bot (written into the deck's settings by run.sh, never polled, and
// approving requests by itself) and WhatsApp Web, which no admin has allowed.
// Telegram and WhatsApp themselves aren't filmed.

module.exports = {
  title: 'Talk to your agents from Telegram and WhatsApp',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const tab = (name) => page.getByRole('tab', { name: new RegExp(name) }).or(page.getByRole('button', { name: new RegExp('^' + name) })).first()

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'the team bot')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(1)
    await click(page, page.getByRole('button', { name: /^Connections/ }).first())
    await S(1.5)
    await click(page, tab('Telegram'))
    await S(2)
    const head = page.getByText('Telegram — team bot').first()
    await moveTo(page, head); await callout(page, head.locator('xpath=ancestor::*[2]'), 2200, 6)
    const pick = page.locator('select').filter({ has: page.locator('option', { hasText: 'Research Assistant' }) }).first()
    await moveTo(page, pick); await callout(page, pick, 1600, 6)
    await pick.selectOption({ label: 'Research Assistant' })
    await S(1)

    rec.beat(3, 'connect')
    await click(page, page.getByRole('button', { name: /^Connect$/ }).first())
    const approved = page.getByText(/Approved — open the bot|Waiting for/).first()
    await approved.waitFor({ timeout: 30000 })
    await S(1.5)
    await moveTo(page, approved); await callout(page, approved, 2600, 6)
    await S(1)

    rec.beat(4, 'the inbox')
    const inbox = page.getByText(/Inbox — let your agents read your Telegram/).first()
    await moveTo(page, inbox); await callout(page, inbox.locator('xpath=..'), 3000, 6)
    await S(1)

    rec.beat(5, 'whatsapp web')
    await click(page, tab('WhatsApp Web'))
    await S(2)
    const wa = page.getByText('WhatsApp Web — your own account').first()
    await moveTo(page, wa); await callout(page, wa.locator('xpath=ancestor::*[3]'), 3200, 6)
    await S(1.5)

    rec.beat(6, 'recap')
    await moveTo(page, [1100, 600])
    await S(5)
  },
}
