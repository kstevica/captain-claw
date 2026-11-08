// Chapter 17 · Connecting your accounts, part A: up to Connect Google. Beats 1–3
// of docs/tutorial/user/17-connecting-accounts/script.md. Needs a real Google
// client (TUTORIAL_GOOGLE_FILE, see run.sh), or Google's page won't open. Part B
// (17b) is recorded after the demo account is connected off camera.

module.exports = {
  title: 'Connecting your accounts (before Google)',
  settings: { guide: false },

  async before({ page, lib }) {
    await page.getByRole('button', { name: 'New agent' }).first().waitFor()
    await lib.sleep(2000)
    await lib.moveTo(page, [1100, 600])
  },

  async run({ page, rec, lib }) {
    const { click, moveTo, callout, sleep } = lib
    const S = (n) => sleep(n * 1000)
    const tab = (name) => page.getByRole('tab', { name: new RegExp('^' + name) }).first()

    rec.beat(1, 'the deck'); await S(4)

    rec.beat(2, 'connections')
    await click(page, page.getByRole('button', { name: /^Settings/ }).first())
    await S(1)
    const conn = page.getByRole('button', { name: /^Connections/ }).first()
    await moveTo(page, conn); await callout(page, conn, 1400, 6)
    await click(page, conn)
    await S(1.5)

    rec.beat(3, 'the tabs')
    const list = page.getByRole('tablist', { name: 'Connections' })
    await callout(page, list, 1200, 6)
    for (const name of ['Google', 'Microsoft', 'Email \\(IMAP\\)', 'Telegram', 'Notifications']) {
      await moveTo(page, tab(name)); await S(0.7)
    }

    rec.beat(4, 'connect google')
    await click(page, tab('Google'))
    await S(1.5)
    const connect = page.getByRole('button', { name: /^Connect Google/ }).first()
    await moveTo(page, connect); await callout(page, connect, 1600, 6)
    // Google's page opens in a window of its own: a still of it for the edit,
    // then closed. The demo account is connected off camera (README).
    const [popup] = await Promise.all([page.waitForEvent('popup'), click(page, connect)])
    await popup.waitForLoadState('domcontentloaded').catch(() => {})
    await sleep(3500)
    await popup.screenshot({ path: rec.dir + '/shots/google-sign-in.png' }).catch(() => {})
    await popup.close()
    await S(2)

    rec.beat(5, 'end')
    await moveTo(page, [1100, 600])
    await S(2)
  },
}
