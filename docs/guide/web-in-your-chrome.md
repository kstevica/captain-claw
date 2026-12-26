# Web searches and pages in your Chrome — LinkedIn, X and sites that turn a server away

[← README](../../README.md) · [All guides](README.md)

New in 0.9.2. Your agents can read a LinkedIn profile, a post on X, or any page that turns a server away, the way you see it: in your own Chrome, signed in as you. Their web searches can run there too, on Google or another ordinary search engine, instead of the deck's paid search service. Both go through Captain for Chrome, in a background tab you never have to look at, and both stay off until you turn them on.

For LinkedIn and X, the short version is: **Web pages** on **Every page** for `linkedin.com, x.com, twitter.com`, and **Web searches** on **Google**. The steps are below, and [LinkedIn and X](#linkedin-and-x) explains why.

**New in 0.9.5, Captain for Chrome 0.14.0.** When an agent works your Mac and the window in hand shows a web page, the page goes on here: Flight Deck asks this browser whether one of its windows shows that address, and if so the agent gets the same address in a tab of its own. Your own tab stays as it is. It needs **Agents can use this browser** on, and [Captain for Mac](devices-and-channels.md#agents-working-your-mac) 0.2.0 on the same computer. Captain for Windows doesn't do this yet: there an agent works the browser's window itself.

**New in 0.9.4, Captain for Chrome 0.13.0.** One browser can stay connected to [several Flight Decks](#several-flight-decks-in-one-browser). When a site blocks the deck's own browser, the page [goes on in your Chrome](#a-blocked-site-goes-on-in-your-chrome). A playbook asks for what it needs in one dialog before it starts, with suggested answers you take with **Tab**. Flight Deck's sidebar shows [what agents are doing in your Chrome](#watching-from-flight-deck), and **Disconnect** in the panel works again.

**New in 0.9.3, Captain for Chrome 0.9.0.** A robot check is handed to you and the agent goes on once you answer it; see [A robot check: you answer it, the agent goes on](#a-robot-check-you-answer-it-the-agent-goes-on). The panel also has [playbooks](#playbooks-in-the-panel) for the site in front of you.

**On this page:** [What it does](#what-it-does) · [What you need](#what-you-need) · [Turn on web searches](#turn-on-web-searches) · [Turn on web pages](#turn-on-web-pages) · [LinkedIn and X](#linkedin-and-x) · [How pages are read](#how-pages-are-read) · [When Chrome is closed, or a site asks](#when-chrome-is-closed-or-a-site-asks) · [A robot check](#a-robot-check-you-answer-it-the-agent-goes-on) · [Playbooks in the panel](#playbooks-in-the-panel) · [Several Flight Decks](#several-flight-decks-in-one-browser) · [A blocked site goes on in your Chrome](#a-blocked-site-goes-on-in-your-chrome) · [Watching from Flight Deck](#watching-from-flight-deck) · [Search engines](#search-engines) · [Safety and privacy](#safety-and-privacy) · [Limits](#limits) · [Troubleshooting](#troubleshooting) · [For admins](#for-admins)

## What it does

Two tools every agent already has can now run in your Chrome:

- **`web_search` on a normal search engine.** Google, Bing, DuckDuckGo, Yahoo or Qwant, in a background tab, instead of the search service the deck is set up with (Brave's API by default). Google and Bing give up to 50 results a search.
- **`web_fetch` reading pages signed in as you.** A page that turns Flight Deck away opens in your Chrome the way it opens for you: LinkedIn's "999" refusal, a sign-in wall on LinkedIn, X or Facebook, a bot check. The agent reads what you would see.

The agent calls the same tools as before. When your Chrome can't help (it's closed, the setting is off, the site isn't on your list), the deck searches and reads pages itself, as it always did.

Your choice covers every agent you own. One agent can be kept out in its config; see [Safety and privacy](#safety-and-privacy).

## What you need

- **Captain for Chrome 0.14.0** (the one 0.9.5 ships), connected to your deck, in Chrome, Edge, Brave or Arc (Chromium 116+). Searches need at least 0.6.0, page reads 0.7.0, the robot-check hand-over and playbooks 0.9.0, several decks 0.10.0, the `browser` tool's `read` 0.11.0, and taking over a web page from Captain for Mac 0.14.0. To set it up the first time, see [Captain for Chrome](devices-and-channels.md#captain-for-chrome).
- **Chrome running**, with the extension connected. No window has to be in front.
- **You, signed in** to LinkedIn, X or whichever site you want read, in that same Chrome.
- For page reads, **Work on every site without asking** on in the extension, or **Allow** pressed when the panel asks. Searches need only the search engine's own site.

You don't need **Agents can use this browser**. That switch lends your Chrome to the `browser` tool, where an agent clicks and types in tabs of its own. Searches and page reads work with it on or off, and the browser tool never gets their tabs.

**Update the extension** if yours is older:

1. In Flight Deck, open **Connections → Browser** and press **Download the extension**. The version the deck has is shown beside it.
2. Unzip it over the folder Chrome loaded the extension from.
3. Open `chrome://extensions` and press the reload arrow on Captain for Chrome, or press **Reload** on the note in the panel.

From 0.5.1 on, the panel tells you itself when the deck has a newer copy, with **Download**, **Reload** and **Later**. **Connections → Browser** shows each connected browser's extension version. The panel's own version is at the bottom of its **Settings** (the gear at the top).

## Turn on web searches

1. In Flight Deck, open **Profile** (in the kiosk, **Settings → Profile**) and stay on the **Personal** tab. Scroll to the **Web searches** card.
2. In **Search through my Chrome with**, pick **Google**, **Bing**, **DuckDuckGo**, **Yahoo** or **Qwant**. The default is **Off — Flight Deck's search service**.
3. Open Captain for Chrome's panel.
   - If **Work on every site without asking** is on, searches start at once. Your pick in Flight Deck is the opt-in.
   - If not, the panel shows the card **Run your agents' searches on <engine> here?**. Press **Allow**, and Chrome asks you once to let Captain read that engine's site (for Google, `www.google.com`) and nothing else.
   - **Not in this browser** turns searches down in that browser.
4. Back in Flight Deck, the card says "Searching on <engine> in <browser>". Until then it says what's missing: Captain for Chrome not connected to the deck yet, no Chrome of yours open, or **Allow** still to press.

To stop searches in one browser, turn off **Run my agents' web searches here, on <engine>** in the panel's **Settings → Web searches**. To stop them everywhere, set the card back to **Off — Flight Deck's search service**.

Searches show in that browser's history, and in your Google or Bing activity when you're signed in there.

## Turn on web pages

1. In **Profile → Personal**, scroll to the **Web pages** card.
2. In **Read pages through my Chrome**, pick a mode. The default is **Off — Flight Deck reads pages itself**.
   - **Only pages that turn Flight Deck away**: the deck reads the page first, as always. Only when it's turned away is the page read again in your Chrome. Turned away means HTTP 401, 403, 429 or LinkedIn's 999, a dropped connection, a bot check, or a sign-in wall.
   - **Every page**: your Chrome reads first. The deck reads only when your Chrome can't.
3. In **Only these sites**, type the sites, separated by commas or spaces, and press Enter or **Save**. A site covers its subdomains: `linkedin.com` covers `www.linkedin.com` too. Empty means any site. Up to 50.
4. Read the note under it. Your agents see what you see on those sites, as you, and a page an agent reads can try to send it to others. List only the sites you need.
5. In Captain for Chrome, turn on **Work on every site without asking** (panel **Settings**, the **Every time** card). Or press **Allow** on the card **Let your agents read web pages here?** that the panel shows. Chrome asks you once, for every site. **Not in this browser** turns page reads down in that browser.
6. The card says "Reading pages in <browser>" when it's ready.

To stop page reads in one browser, turn off **Read web pages for my agents here** in the panel's **Settings → Web pages**. To stop them everywhere, set the card back to **Off — Flight Deck reads pages itself**.

**Which combination?**

| Mode | Only these sites | What your Chrome reads |
|---|---|---|
| Only pages that turn Flight Deck away | empty | Any page the deck was turned away from |
| Only pages that turn Flight Deck away | a list | Pages on those sites, after the deck was turned away |
| Every page | a list | Every page on those sites; the deck reads everything else |
| Every page | empty | Every page any of your agents reads. Not recommended |

## LinkedIn and X

The setup we recommend:

1. **Web pages** → **Every page**.
2. **Only these sites** → `linkedin.com, x.com, twitter.com`. Add `facebook.com` if you want it too.
3. **Web searches** → **Google**.
4. In that Chrome, be signed in to LinkedIn and X.

Those sites are then always read as you, and every other page is read by the deck as before.

**Why Every page.** LinkedIn answers the deck with its "999" or a sign-in page, which the deck recognises, so **Only pages that turn Flight Deck away** works there. **Every page** skips the wasted first try, and a thin public version of a page never stands in for the real one. X doesn't always answer the deck with a sign-in page. When it sends something that is neither a wall nor the post, the deck can't tell it was turned away, and your Chrome is never asked. **Every page** takes that guess away.

**Why `twitter.com` too.** The list is matched against the address the agent was given. `x.com` covers its own subdomains, not `twitter.com`, and many links (older posts, articles, embeds) still point at `twitter.com`. List both.

Things to ask, once it's on:

- **A profile, in full.** "Read `https://www.linkedin.com/in/<profile>/` and summarize their experience and education." The read waits for the sections LinkedIn draws after the page loads, and scrolls through them. A profile page lists only some roles; for all of them, add: "Also read `/in/<profile>/details/experience/` and `/in/<profile>/details/education/`."
- **Prospecting from Google.** "Search Google for `site:linkedin.com/in "head of finance" fintech <city>` and list 20 profiles with name, title and link. Then read the top five, one at a time." The search runs on Google in your Chrome (20 results is two result pages). Each profile is then a `web_fetch` of its own. "One at a time" keeps the agent from reaching for `web_fetch_batch`, which doesn't use your Chrome.
- **An X post and its replies.** "Read `https://x.com/<handle>/status/<id>` and its replies, and summarize the argument and the main objections." The read covers about eight screens of the thread; see [Limits](#limits) for longer ones.
- **A daily check.** "Every weekday at 8:00, check `https://x.com/<handle>` and tell me what they posted since yesterday. If you only get a sign-in page, say so instead of guessing." The same works for a company page, `https://www.linkedin.com/company/<company>/posts/`. Scheduled runs use your Chrome whenever it's open. When it's closed, the deck reads the page and usually gets the sign-in wall, hence the last sentence.
- **From an article to its author.** "Find the LinkedIn profile of the person who wrote `<article link>` and summarize their background." The deck reads the article (its site isn't on your list), the agent searches Google with `site:linkedin.com/in` and the author's name, and reads the profile in your Chrome.

## How pages are read

- A page opens in a **background tab** that never comes to the front, muted, in a collapsed tab group: **Captain · search** for search result pages, **Captain · reading** for pages. The tab closes when it's done. If Chrome has no window open, it opens a minimized window of its own and closes it afterwards.
- Captain waits until the page has **finished drawing**, not just loading. That means nothing on the page changes and no data arrives for about a second, nothing is marked busy, and at least 1.5 s have passed. After 10 s it reads whatever is there.
- It then **scrolls down through up to eight screens**, waiting at each for what loads as you scroll (a profile's Experience and Education, a feed, replies), lets the page settle again, and scrolls back to where it was.
- The page's HTML goes back to the deck without scripts, styles, form fields or frames. Links and pictures keep their full addresses. `web_fetch` reads it like any page it fetched: the same text (headings, lists and tables as Markdown), the same saved pictures, the same size limits.
- The agent's result starts with `[Read in the person's own Chrome (<browser>), signed in as them]` and says `[Mode: chrome]`. If the page ended up at another address, a `[Page: …]` line gives it.
- A search result page is read the same way, minus the scrolling: Captain waits for the result list (or a robot check) and sends the page back without scripts, styles or pictures. The deck picks the results out of it, so when an engine changes its page, a Flight Deck update fixes it, not a new extension.
- A page gets about 40 seconds in your Chrome. Each browser runs at most two searches and two page reads at a time.

## When Chrome is closed, or a site asks

- **Chrome closed or asleep, or the setting off.** Searches go to the deck's search service, and the deck reads pages, as before. The agent isn't told, and nothing is missing from its result.
- **A robot check.** Since 0.9.3 the tab comes to the front and the agent waits for you; see [below](#a-robot-check-you-answer-it-the-agent-goes-on). Your agents don't answer robot checks for you.
- **A cookie question on the search engine, or a check nobody answered.** The deck's search service answers that search, and the result carries a note saying why. Answer the question once in that Chrome, and later searches run there again.
- **A page your Chrome won't read.** A site not on your list, an address that isn't http or https, a [refused address](#safety-and-privacy), an agent you stopped in the panel, or a page that didn't settle in time. `web_fetch` carries on as if your Chrome weren't there.
- **Just turned it on?** An agent remembers "off" for a minute, so its first searches and reads after you turn it on may still go to the deck.

## A robot check: you answer it, the agent goes on

New in 0.9.3 (Captain for Chrome 0.9.0). When a search or a page read in your Chrome lands on a "prove you're human" page, the tab is no longer closed.

1. The tab leaves its collapsed group and comes to the front, and Chrome comes forward.
2. The agent's chat says it's waiting for you, and the panel's log shows **Waiting for you**.
3. Answer the check in that tab.
4. The search or read goes on in the same tab. When it's done the tab closes, and the tab you were on comes back.

- **How long it waits:** up to 5 minutes when you're in the agent's chat, 2 minutes for a run that started on its own.
- **Not answered in time:** the agent goes on without that page, with the deck's own search or fetch. The tab stays open for you.
- **Close the tab to say no.** That site's checks aren't shown again for 10 minutes.
- **One check per site at a time.** Other searches on that site wait for the one in front, and answering it lets them all go on.
- **Checks that pass by themselves** (Cloudflare's "Just a moment…" usually does) get a few seconds first.
- **Which checks:** Google's "unusual traffic" page, Cloudflare (Turnstile too), reCAPTCHA, hCaptcha, DataDome, PerimeterX's "Press & hold", Akamai, Amazon's "Enter the characters you see" and other common ones. A page that only refuses, with nothing to answer, isn't shown.
- **Not covered:** the `browser` tool in your Chrome (`target="chrome"`). And an agent that wasn't restarted after the update doesn't wait: its search goes to the deck's search service, as before.

## Playbooks in the panel

New in 0.9.3 (Captain for Chrome 0.9.0). A playbook is a known way to get something done on a website. Captain ships 440, and the panel offers the ones for the site you're on.

1. Under the page card, **Do it here** shows chips: the playbooks for this site, and your own recordings made there. The same brand on another country's domain counts. Past eight, **All N** opens the rest.
2. **⚡** in the panel's header opens the store: **On this site**, **My playbooks** and **Popular**, then the categories. Type to search everything. Each row says **Looks it up** or **Fills it in**, and **＋** adds it to **My playbooks**.
3. Open a playbook, fill in its short form and press **Run with ‹agent›**. You follow the run in the panel like a clip.

A playbook that fills something in stops before its last button, which you press yourself. Your recordings count as playbooks: they show in the chips, and an agent finds them with its `web_playbook` tool. **My playbooks** is the same shelf as in Flight Deck's [Playbooks](flight-deck.md#playbooks) store.

**Since 0.9.4:**

- **A playbook asks once, up front.** When an agent runs one, what only you can give comes in one ask dialog before the page opens. If you decline or don't answer, the page doesn't open. Booking playbooks take your name, email and phone, filled from what the agent already knows, so the dialog asks only for what's missing. A run you start from the panel's form opens no dialog.
- **Suggested answers.** A question can carry a suggestion, greyed in its box: **Tab** takes it and moves on, so a form the agent could fill is Tab, Tab, Enter. A suggestion you don't take is never sent, and a password field never gets one. The panel's own ask dialog does the same (0.9.1).
- **Number fields keep to their range** (0.9.2), and scrolling over one no longer changes it.
- **Every playbook runs in your Chrome** when Captain for Chrome is connected and the agent isn't stopped there, not only the ones that need your sign-in.

## Several Flight Decks in one browser

New in 0.9.4 (Captain for Chrome 0.10.0). One browser can stay connected to several decks, say one for work and one at home, and agents on each of them can use it.

1. Click the deck's name at the top of the panel. **Your Flight Decks** lists the decks this browser is connected to, each with **Use**, **Open Flight Deck** and **Disconnect**.
2. Press **Connect another Flight Deck** and pair it as you did the first.

What stays apart: each deck has its own tab groups (*Researcher · work* once two decks are connected), its own **Stop**, its own runs and **Recent**, and its own search engine and page-read choices, set in that deck's **Profile**. No deck's agents can open any connected deck's own pages. A deck that took the browser away shows **Connect again** and **Remove**. The connection you had before carries over as the first deck.

**Disconnect works again** (0.11.1). It asks in the panel's own box (Chrome's side panel ignored the old prompt without a word), and so do the recording prompts. With two of your browsers connected to one deck, agents use the one where that deck is in use in the panel; both need 0.11.1 for that.

## A blocked site goes on in your Chrome

New in 0.9.4. When a site blocks the deck's own headless browser (a bot check, HTTP 401, 403 or 429, a dropped connection), the agent's `browser` tool reopens the page in your Chrome and carries on there, without asking. A `web_fetch` that was turned away points the agent there too.

- It needs Captain for Chrome connected, with **Agents can use this browser** on.
- Not after you press **Stop** for that agent in the panel, and never on a member's turn on an agent you share.
- A page that only timed out isn't moved.

Without your Chrome, nothing changed: the agent tries another way, then asks you.

## Watching from Flight Deck

New in 0.9.4. In the kiosk's sidebar, the **Browser** group has a **Chrome extension** row. Its dot is amber when Captain for Chrome isn't connected, green when it is, and pulses while an agent works there; the line under it says what's happening (*"Researcher · Opening example.com"*, or *"Researcher needs you · robot check on example.com"*). Click it for the **Captain for Chrome** dialog: how to set it up, what each browser is lent for, and an **Activity** log of the steps agents took there, said in full (*Clicked button "Post"*, *Typed 48 characters into textbox "Comment"*). It keeps the last 60, in memory only, and never shows typed text, field values or scripts. The row isn't shown on phones.

## Search engines

| Engine | Result pages read | Results per search |
|---|---|---|
| Google | `www.google.com`, up to 5 pages | up to 50 |
| Bing | `www.bing.com`, up to 5 pages | up to 50 |
| Yahoo | `search.yahoo.com`, 7 a page, up to 5 pages | up to 35 |
| DuckDuckGo | `html.duckduckgo.com`, 1 page | up to 10 |
| Qwant | `www.qwant.com`, 1 page | up to 10 |

An agent gets 10 results unless it asks for more. The language, country, how recent, and safe search it asks for go to the engine where the engine has a matching setting. Google's redirect links are turned into the real addresses.

Three engines are left out on purpose:

- **Brave Search** hides each result's address until a real click, so its result page can't be read. (The deck's Brave API, the usual fallback, is a different thing and works as before.)
- **Startpage** and **Ecosia** answered automated checks with bot walls, so their pages couldn't be read or checked.

## Safety and privacy

- **Your agents see what you see.** On the sites they read through your Chrome, they act as you: anything your account can see, they can read. A page they read can try to send it somewhere else. List only the sites you need.
- **The sites see you.** A page read as you is a page you visited. A LinkedIn profile your agent reads can show you as a viewer, depending on your LinkedIn privacy settings, and sites limit how much one account may read. Ask for what you would open yourself.
- **Your history.** Searches show in that browser's history, and in your Google or Bing activity when you're signed in there.
- **Only your own agents' turns.** A member's turn on an agent you share never uses your Chrome: the tools don't ask, and the deck refuses member turns anyway.
- **Scheduled and automatic runs** use your Chrome whenever it's open. Nothing checks that you're at the computer.
- **Refused addresses** are never opened in your Chrome. The deck checks, the extension checks again, and so does the address a page ended up at:
  - anything but http and https;
  - IP addresses that aren't public (private, this machine, link-local and the like);
  - `localhost` and names with no dot in them;
  - names ending in `.local`, `.localhost`, `.internal`, `.lan`, `.home`, `.home.arpa`, `.intranet` or `.corp`;
  - Flight Deck's own pages.
- **Search tabs open only on the engine you picked**, on its own site.
- **Keep one agent out** in its `config.yaml`, then restart it:

  ```yaml
  tools:
    web_search:
      via_chrome: false   # its searches never run in your Chrome
    web_fetch:
      via_chrome: false   # its pages are never read in your Chrome
  ```

- **Stop one agent.** With **Agents can use this browser** on, the panel lists the agents at work in your Chrome, page reads included, each with **Stop**. A stopped agent reads no pages there, and can't use the browser tool, until you press **Let it again**. Stop doesn't cover searches; turn those off in **Settings → Web searches**.

## Limits

- **`web_fetch_batch` and `web_get` don't use your Chrome.** They read on the deck. Ask for pages one at a time, or, with **Agents can use this browser** on, for the `browser` tool's `read` (0.9.4, extension 0.11.0), which reads up to 6 pages at once in background tabs of the agent's tab group.
- **`web_search` with `enrich=true`** reads the passages from the top results on the deck, even when the search itself ran in your Chrome.
- **Long threads and feeds may come back partial.** A read covers about eight screens. For more, ask the agent to open the page in your Chrome with the browser and scroll. That's the `browser` tool with `target="chrome"`, and it needs **Agents can use this browser**.
- **Sections drawn only while they're on screen** may not draw in a background tab, so a read can miss them.
- **Robot checks and cookie questions** are yours to answer in that Chrome. Since 0.9.3 a robot check comes to the front and the agent waits for it.
- **About 3 MB of HTML** per page, and about 40 seconds.
- **Tested on stand-in pages.** The waits and the sign-in wall checks were tested on stand-in pages, not against live LinkedIn or X accounts, and both sites change their pages. If a read comes back with less than you see, tell the agent what's missing, or have it use the browser.

## Troubleshooting

**Searches still go to the deck's search service.**

1. Look at the **Web searches** card in **Profile**: its status line says what's missing.
2. Check that an engine is picked on the card, not **Off — Flight Deck's search service**.
3. Check the extension's version: 0.6.0 or later, 0.14.0 recommended. It's at the bottom of the panel's **Settings**, and on the browser's row in **Connections → Browser**.
4. In the panel's **Settings → Web searches**, **Run my agents' web searches here, on <engine>** must be on. **Not in this browser** turns it off; turn it on again there.
5. Chrome has to be running, with the extension connected to the deck.
6. Just turned it on? Give it a minute. Was the deck just updated? The agent needs a restart too.
7. Read the result. A search that ran in your Chrome names it: "Google (in the person's Chrome)". A note that starts "Searched with …" means it fell back, and says why.
8. A member's turn on a shared agent never uses your Chrome, and neither does an agent with `tools.web_search.via_chrome: false`.

**A page still comes back as a sign-in wall.**

1. Check the **Web pages** card: the mode isn't **Off — Flight Deck reads pages itself**, and for X it's **Every page**.
2. Check **Only these sites**: the site the agent was given must be on it, or be a subdomain of an entry. `x.com` doesn't cover `twitter.com`.
3. Check that you're signed in to that site in the same Chrome the extension runs in.
4. In the panel, **Work on every site without asking** is on, and so is the **Settings → Web pages** switch.
5. Check the extension's version: 0.7.0 or later, 0.14.0 recommended.
6. Check the agent isn't stopped in the panel.
7. Read the result's first line. `[Read in the person's own Chrome …]` means your Chrome read it, and the site showed you the wall too. Without that line, the deck read it.

## For admins

- **Deploy.** Pull the update, **restart Flight Deck** (the new routes and the **Profile** cards), then **restart the agents** (the new paths in `web_search` and `web_fetch`). Restart Flight Deck first: an agent that finds a deck without the new routes doesn't ask again for four minutes.
- **The extension.** Each person updates Captain for Chrome to 0.14.0 (0.9.5's copy) and reloads it, as in [What you need](#what-you-need). From 0.5.1 on, the panel says when it's behind. **Connections → Browser** shows each browser's version, with a note when it's behind or ahead of the deck's copy. An extension older than 0.5.1 can't show the note itself.
- **Older extensions** keep working for clips and the browser tool. They don't offer searches or page reads, so agents fall back to the deck. The 0.7.2 that 0.9.2 shipped closes a tab that shows a robot check instead of handing it over, and has no playbooks. The 0.9.0 that 0.9.3 shipped connects to one deck only, can't **Disconnect** from the side panel, and reads pages for the `browser` tool's `read` one at a time.
- **Per person, off by default.** Nothing changes until a person picks an engine or a page mode. There's no deck-wide switch; keep an agent out with `via_chrome: false`.
- **Keep the search service.** The fallback is still the agent's `tools.web_search.provider` (Brave by default; Tavily, You.com or Keenable). It answers whenever a person's Chrome can't, so keep its key.
- **When an engine changes its page,** the fix is a Flight Deck update, not a new extension.
