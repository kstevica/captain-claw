// Chapter 19 · Captain on your phone. Beats follow
// docs/tutorial/user/19-captain-on-your-phone/script.md. The phone layout
// (390×844 at 3×), on the seeded deck and the scripted model: the answer is
// in replies/05-talking.json. The Android app's own screens aren't filmed.

async function waitIdle(page, lib, ms = 60000) {
  const end = Date.now() + ms
  await lib.sleep(1500)
  while (Date.now() < end) {
    if (!(await page.locator('text=/^(Thinking|Working|Waking up)/').count())) return
    await lib.sleep(500)
  }
}

module.exports = {
  title: 'Captain on your phone',
  form: 'phone',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [195, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, type, sleep } = lib
    const S = (n) => sleep(n * 1000)
    // Sheets close with Escape here; the Android app's Back button closes them in order (not filmed:
    // in a browser, Back leaves the page).
    const back = async () => { await page.keyboard.press('Escape'); await S(1.5) }

    rec.beat(1, 'the phone layout'); await S(4)

    rec.beat(2, 'header tools')
    const header = page.locator('header').first()
    await callout(page, header, 2600, 4)
    await S(1)

    rec.beat(3, 'agent cards and their menu')
    const card = page.locator('li').filter({ hasText: 'Inbox Assistant' }).first()
    await callout(page, card, 1600, 4)
    await click(page, page.getByRole('button', { name: 'More for Inbox Assistant' }))
    await S(2.5)
    await back()

    rec.beat(4, 'the chat')
    await click(page, page.getByText('Research Assistant', { exact: true }).first())
    await page.locator('textarea').first().waitFor()
    await S(2)
    await click(page, page.locator('textarea').first())
    await type(page, 'Which of these prices changed since last month?')
    await S(0.5)
    await click(page, page.locator('button[aria-label^="Send"], button[title^="Send"]').last())
    await waitIdle(page, lib)
    await S(3)

    rec.beat(5, 'files sheet')
    await click(page, page.getByRole('button', { name: 'Files in the File library' }))
    // Its files arrive after a moment ("Gathering your files…").
    await page.getByText(/ebike-subscriptions|E-bike subscriptions/i).first().waitFor({ timeout: 20000 }).catch(() => {})
    await S(3)
    await back()

    rec.beat(6, 'the queue, full screen')
    await click(page, page.getByRole('button', { name: 'Show queue' }))
    await S(3)
    await back()

    rec.beat(7, 'back to the agents')
    await click(page, page.getByRole('button', { name: 'More for Research Assistant' }))
    await S(2)
    await back()
    await click(page, page.getByRole('button', { name: 'Back to agents' }))
    await S(1.5)

    rec.beat(8, 'a tool, full screen')
    await click(page, header.getByRole('button').nth(3))
    await S(3)
    await back()

    rec.beat(9, 'recap')
    await moveTo(page, [195, 600])
    await S(5)
  },
}
