# Captain for Firefox

Captain for Chrome, in Firefox: send the page you're on to one of your Captain
agents, let your agents use this browser (signed in as you, in tabs of their
own), run their web searches and page reads here, record a process once and
run playbooks. It is the same extension: the code lives in
[`../chrome`](../chrome) and its [README](../chrome/README.md) covers what it
does. This folder holds only what Firefox needs of its own: its manifest, this
README and the builds Mozilla signed (`signed/`).

Needs **Firefox 140 or newer** (desktop).

## Install

In Flight Deck: **Connections → Browser → Install Captain for Firefox** (or
the browser row in the sidebar → Firefox). Click it in Firefox, press
**Continue to Installation**, then **Add**. Then click the Captain icon on the
toolbar (or **Alt+Shift+C** for its sidebar), type your Flight Deck's address,
press **Connect** and approve the code on your deck.

Updates: the sidebar says when your deck has a newer version. **Update** opens
it, and Firefox installs it over the old one (it asks first).

A deck without a signed build offers the **test build** instead: open
`about:debugging#/runtime/this-firefox`, press **Load Temporary Add-on…** and
pick the zip. Firefox removes it when it restarts.

## What works differently in Firefox

Firefox has no debugger API for extensions, so an agent works the way Captain
for Chrome works on a page that keeps the debugger out:

- **Clicks, typing, keys, scrolling and dragging are page events**, not real
  input. Most pages take them. A few check for real input and ignore them, so
  the agent is told to check that each one took. A link that opens a new tab
  (or a click with Ctrl/Cmd held) opens that tab in the agent's group.
- **A screenshot** brings the agent's tab to the front for a moment (Firefox
  pictures only the tab in front), then the tab you were on comes back.
- **No javascript act:** Mozilla's add-on rules let an add-on run only the
  code it shipped with, so agents read pages with read_page, find and
  page_text, and use them with click, type and press_key.
- **The console** shows what the page logged after Captain started working in
  the tab; **the network log** comes from Firefox's webRequest.
- **The whole page** is sent as one `.html` file (its styles inlined, scripts
  removed) instead of Chrome's `.mhtml`.
- **Off-limits:** Firefox's own pages (`about:`), files on this computer
  (`file://`), and Mozilla's add-on, account and support sites.
- The panel is Firefox's **sidebar** (the toolbar icon opens and closes it).
- Firefox puts an extension's background to sleep after 30 seconds without
  events. While a deck is connected, Captain keeps itself awake so agents can
  reach the browser.

## Build, try, sign (for whoever runs the deck)

```
scripts/firefox-extension.sh build [folder]   # the unsigned build (default build/captain-for-firefox)
scripts/firefox-extension.sh lint             # Mozilla's checks
scripts/firefox-extension.sh run              # Firefox with it loaded, for trying
scripts/firefox-extension.sh sign             # Mozilla signs it → signed/
```

A build is the Chrome folder's files with this manifest and this README. The
version is taken from `../chrome/manifest.json`, so a release bumps one file.

Release Firefox installs only add-ons Mozilla signed. `sign` sends the build to
addons.mozilla.org as **unlisted** (not on its public listings; Flight Deck
hands it out at `/fd/clip/extension.xpi`). Mozilla's automated review usually
signs it within minutes. It needs an API key of the account the add-on belongs
to (addons.mozilla.org → Developer Hub → Manage API Keys), in the environment:

```
export WEB_EXT_API_KEY=user:…
export WEB_EXT_API_SECRET=…
scripts/firefox-extension.sh sign
```

Mozilla signs each version once: bump the version first. Commit the new
`signed/captain-for-firefox-<version>.xpi` — decks hand out the newest one
their checkout has, and tell Firefox browsers that version.
