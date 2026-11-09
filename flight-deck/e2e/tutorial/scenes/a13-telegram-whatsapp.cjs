// Admin video · Chapter 13 · The team Telegram bot and WhatsApp. Beats follow
// docs/tutorial/admin/13-telegram-whatsapp/script.md.
//
// The team bot's token is a placeholder; the deck talks to fake_telegram.py
// (run.sh), so the card says the bot is listening. Maya's request for the bot
// waits for approval (seed_admin.py). setup puts back what a take changes: her
// request waiting again, WhatsApp Web off. The two WhatsApp confirm boxes are
// the browser's own, which the recording doesn't show: the narration says them.

module.exports = {
  title: 'The team Telegram bot and WhatsApp',
  as: 'admin',
  app: true,
  settings: { guide: false },

  async setup({ api, lib }) {
    const view = await api('GET', '/fd/admin/telegram-shared')
    const maya = (view.links || []).find((l) => l.user_email === 'maya@northwind.example.com')
    if (!maya || maya.status !== 'pending') {
      if (maya) await api('DELETE', `/fd/admin/telegram-shared/links/${maya.user_id}`)
      const asMaya = await lib.apiAs('maya')
      await asMaya('POST', '/fd/telegram-shared/request', { agent_slug: 'inbox-assistant' })
    }
    if ((await api('GET', '/fd/admin/whatsapp-web')).allowed) await api('PUT', '/fd/admin/whatsapp-web', { allowed: false })
  },

  async before({ page, lib }) {
    await page.goto(lib.BASE + '/console/connections')
    await page.getByText('FOR EVERYONE', { exact: false }).first().waitFor()
    await lib.sleep(1500)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const box = (text) => page.getByText(text, { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"rounded")][1]')

    rec.beat(1, 'the team bot')
    await click(page, page.getByText('Telegram', { exact: true }).first())
    const listening = page.getByText('listening', { exact: true }).first()
    await listening.waitFor({ timeout: 30000 })
    await S(1.2)
    const bot = box('Team Telegram bot')
    await moveTo(page, page.getByText('Team Telegram bot', { exact: true }).first())
    await callout(page, listening.locator('xpath=..'), 2600, 6)

    rec.beat(2, 'approve automatically')
    const auto = box('Approve requests automatically')
    await moveTo(page, auto); await callout(page, auto, 2600, 4)

    rec.beat(3, 'a request')
    const waiting = page.getByText(/^Waiting for approval/).first()
    await waiting.scrollIntoViewIfNeeded()
    // Anchored to the list itself: the page has other, hidden "Maya Novak"s.
    const request = waiting.locator('xpath=following::div[contains(@class,"rounded-md")][1]')
    await moveTo(page, request); await callout(page, request, 2000, 4)
    await click(page, request.getByRole('button', { name: /Approve/ }))
    await waiting.waitFor({ state: 'detached', timeout: 15000 })
    await S(1.2)
    const approved = page.getByText(/^Approved \(/).first().locator('xpath=following::div[contains(@class,"rounded-md")][1]')
    await moveTo(page, approved); await callout(page, approved, 2200, 4)

    rec.beat(4, 'telegram inbox')
    const inbox = box('Telegram inbox')
    await inbox.scrollIntoViewIfNeeded()
    await moveTo(page, inbox); await callout(page, inbox, 3200, 4)

    rec.beat(5, 'the token')
    const token = page.getByText('Replace the bot token', { exact: true }).first().locator('xpath=..')
    await moveTo(page, token); await callout(page, token, 2200, 6)
    await moveTo(page, bot.getByRole('checkbox').first()); await S(0.6)

    rec.beat(6, 'whatsapp web')
    await click(page, page.getByText('WhatsApp Web', { exact: true }).first())
    const allow = page.getByRole('button', { name: /^Allow WhatsApp Web$/ })
    await allow.waitFor()
    await S(1.2)
    const everyone = page.getByText('For everyone on this deck', { exact: true }).first().locator('xpath=ancestor::*[contains(@class,"space-y")][1]')
    await moveTo(page, allow); await callout(page, everyone, 1800, 6)
    page.once('dialog', (d) => d.accept())
    await click(page, allow)
    const allowed = page.getByText(/^Allowed\./).first()
    await allowed.waitFor({ timeout: 15000 })
    await S(0.8)
    await callout(page, everyone, 2400, 6)
    page.once('dialog', (d) => d.accept())
    await click(page, page.getByRole('button', { name: /^Turn off$/ }))
    await page.getByText(/^Off\. Nobody on this deck/).first().waitFor({ timeout: 15000 })
    await S(1.5)

    rec.beat(7, 'recap')
    await moveTo(page, [1100, 600])
    await S(4)
  },
}
