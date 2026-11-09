// Admin video · Chapter 2 · Starting a deck, first take: the terminal. Beats
// follow docs/tutorial/admin/02-starting-a-deck/script.md (1–6).
//
// Needs web_terminal.py on :26994 (a real bash in a throwaway home, prompt
// "lena@northwind:~/captain$"), started with PIP_FIND_LINKS pointing at a wheel
// of this checkout (`uv build --wheel`): `pip install captain-claw` then installs
// the version the video shows, with its dependencies from PyPI. The deck this
// starts keeps running in that terminal for the second take (a02b).

const TERMINAL = 'http://127.0.0.1:26994/'

module.exports = {
  title: 'Starting a deck',
  signedIn: false,

  async before({ page, lib }) {
    await page.goto(TERMINAL)
    await page.waitForFunction(() => typeof window.termText === 'function' && /\$\s*$/.test(window.termText().trim()))
    await lib.sleep(1500)
    await page.mouse.move(1900, 1070)
  },

  async run({ page, rec, lib }) {
    const { sleep, type } = lib
    const S = (n) => sleep(n * 1000)
    const screen = () => page.evaluate(() => window.termText())
    const prompts = async () => ((await screen()).match(/lena@northwind:[^\n]*\$/g) || []).length
    // Type a command like a person, press Enter, and wait for the next prompt.
    const run = async (command, { wait = 60000, cps = 16 } = {}) => {
      const before = await prompts()
      await type(page, command, { cps })
      await S(0.4)
      await page.keyboard.press('Enter')
      await page.waitForFunction((n) => (window.termText().match(/lena@northwind:[^\n]*\$/g) || []).length > n
        && /\$\s*$/.test(window.termText().trim()), before, { timeout: wait, polling: 250 })
      await S(0.8)
    }

    rec.beat(1, 'a folder on the server'); await S(3)

    rec.beat(2, 'a virtual environment')
    await run('python3 -m venv .venv')
    await run('source .venv/bin/activate')

    rec.beat(3, 'pip install')
    const before = await prompts()
    await type(page, 'pip install captain-claw', { cps: 16 })
    await S(0.4)
    await page.keyboard.press('Enter')
    await S(4)
    rec.beat('3x', 'installing (cut most of it)')
    await page.waitForFunction((n) => (window.termText().match(/lena@northwind:[^\n]*\$/g) || []).length > n
      && /Successfully installed/.test(window.termText()), before, { timeout: 600000, polling: 500 })
    await S(2)

    rec.beat(4, 'the .env')
    await run('echo "FD_PUBLIC_URL=https://captain.northwind.example" > .env')
    await run('echo "FD_JWT_SECRET=$(openssl rand -hex 32)" >> .env')
    await run("echo 'FD_DATA_DIR=${HOME}/captain/fd-data' >> .env")
    await run('cat .env')
    await S(2)

    rec.beat(5, 'flight-deck')
    await type(page, 'flight-deck', { cps: 14 })
    await S(0.4)
    await page.keyboard.press('Enter')
    await page.waitForFunction(() => /Uvicorn running|Application startup complete|25080/.test(window.termText()), null,
      { timeout: 120000, polling: 500 })
    await S(3)

    rec.beat(6, 'recap')
    await S(4)
  },
}
