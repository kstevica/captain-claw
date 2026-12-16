"""Captain for Chrome connected to several Flight Decks at once
(browser-extension/chrome: lib/api.js, lib/engines.js, hands.js — run in node
with a stand-in for Chrome's APIs).

Pinned here:

* the browser keeps every deck it's connected to, one of them in use; a deck
  connected again gets its new token, not a second entry; disconnecting one
  leaves the others; a connection kept the old way (``conn``, also how Flight
  Deck seeds an agent's own browser) joins the list;
* each deck's search engine and page-read choice stay its own;
* the worker keeps a socket to every deck: each says hello with its own token,
  an act's answer goes back to the deck that asked, a Stop is told only to
  that agent's deck, and a deck disconnected loses its socket while the
  others keep theirs; each deck hears whether it's the one in use (another
  browser on that deck comes second for its agents);
* every connected deck's pages are off-limits to every deck's agents;
* a public page's connection lends that page's agent the browser only once
  its visitor turns it on there (hands only, fewer actions), and stops when
  they turn it off or the page is disconnected.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

EXTENSION = Path(__file__).resolve().parents[2] / "browser-extension" / "chrome"

# A stand-in for the bits of Chrome the modules touch: storage (with
# onChanged), events that do nothing, and a WebSocket that records what's sent.
_CHROME = r"""
const listeners = []
const area = (name) => {
  const data = {}
  return {
    data,
    async get(keys) {
      if (keys == null) return { ...data }
      const out = {}
      for (const k of typeof keys === 'string' ? [keys] : Array.isArray(keys) ? keys : Object.keys(keys)) if (k in data) out[k] = structuredClone(data[k])
      return out
    },
    async set(obj) {
      const changes = {}
      for (const [k, v] of Object.entries(obj)) { changes[k] = { oldValue: data[k], newValue: structuredClone(v) }; data[k] = structuredClone(v) }
      for (const fn of listeners) fn(changes, name)
    },
    async remove(keys) {
      const changes = {}
      for (const k of typeof keys === 'string' ? [keys] : keys) if (k in data) { changes[k] = { oldValue: data[k] }; delete data[k] }
      if (Object.keys(changes).length) for (const fn of listeners) fn(changes, name)
    },
  }
}
const event = () => ({ addListener() {} })
globalThis.chrome = {
  runtime: { getManifest: () => ({ version: '0.10.0' }), id: 'test' },
  storage: { local: area('local'), session: area('session'), onChanged: { addListener: (fn) => listeners.push(fn) } },
  alarms: { create() {}, onAlarm: event() },
  permissions: { contains: async () => false, onAdded: event(), onRemoved: event() },
  windows: { onFocusChanged: event(), WINDOW_ID_NONE: -1 },
  tabs: { onActivated: event(), onCreated: event(), onRemoved: event(), onUpdated: event(), query: async () => [] },
  debugger: { attach() {}, onDetach: event(), onEvent: event() },
  tabGroups: { update() {}, query: async () => [] },
}
globalThis.sockets = []
globalThis.WebSocket = class {
  static CONNECTING = 0; static OPEN = 1; static CLOSING = 2; static CLOSED = 3
  constructor(url) { this.url = url; this.readyState = 0; this.sent = []; sockets.push(this) }
  send(text) { this.sent.push(JSON.parse(text)) }
  close() { this.readyState = 3; this.closed = true }
  // what a deck does
  open() { this.readyState = 1; this.onopen?.() }
  say(msg) { this.onmessage?.({ data: JSON.stringify(msg) }) }
}
globalThis.tick = (ms = 30) => new Promise((r) => setTimeout(r, ms))
const root = process.argv[1]
"""


def _node(script: str) -> dict:
    if shutil.which("node") is None:
        pytest.skip("needs node")
    out = subprocess.run(["node", "--input-type=module", "-e", _CHROME + script, EXTENSION.as_uri() + "/"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_browser_keeps_every_deck_it_connects_to():
    got = _node(r"""
const api = await import(root + 'lib/api.js')
const out = {}
out.none = await api.loadDecks()
await api.saveDeck({ url: 'https://work.example.com', token: 't1', user: { name: 'Pat' } })
await api.saveDeck({ url: 'https://home.example.net', token: 't2', user: {} })
let d = await api.loadDecks()
out.two = { urls: d.decks.map((x) => x.url), use: d.use.url }
await api.saveDeck({ url: 'https://work.example.com', token: 't3', user: {} })   // connected again
d = await api.loadDecks()
out.again = { urls: d.decks.map((x) => x.url), tokens: d.decks.map((x) => x.token), use: d.use.url }
await api.useDeck('https://home.example.net')
out.used = (await api.loadConn()).url
out.next = (await api.forgetDeck('https://home.example.net')).url   // the one in use goes: the other takes over
d = await api.loadDecks()
out.left = { urls: d.decks.map((x) => x.url), use: d.use.url }
out.last = await api.forgetDeck('https://work.example.com')
out.empty = await api.loadDecks()
// kept the old way: an update from before, or Flight Deck seeding an agent's own browser
await chrome.storage.local.set({ decks: [{ url: 'https://home.example.net', token: 'old' }] })
await chrome.storage.local.set({ conn: { url: 'https://home.example.net', token: 'seeded', agent: 'researcher' } })
d = await api.loadDecks()
out.seeded = { urls: d.decks.map((x) => x.url), tokens: d.decks.map((x) => x.token), use: d.use.url, conn: 'conn' in chrome.storage.local.data }
out.onDeck = [api.onDeck('https://home.example.net/fd/x', d.decks), api.onDeck('https://home.example.net:8443/', d.decks),
              api.onDeck('https://example.org/', d.decks), api.onDeck('not a url', d.decks)]
console.log(JSON.stringify(out))
""")
    assert got["none"] == {"decks": [], "use": None}
    assert got["two"] == {"urls": ["https://work.example.com", "https://home.example.net"], "use": "https://home.example.net"}
    # Connected again: the new token, still one entry, and in use.
    assert got["again"]["urls"] == ["https://home.example.net", "https://work.example.com"]
    assert got["again"]["tokens"] == ["t2", "t3"] and got["again"]["use"] == "https://work.example.com"
    assert got["used"] == "https://home.example.net"
    assert got["next"] == "https://work.example.com"
    assert got["left"] == {"urls": ["https://work.example.com"], "use": "https://work.example.com"}
    assert got["last"] is None and got["empty"] == {"decks": [], "use": None}
    assert got["seeded"] == {"urls": ["https://home.example.net"], "tokens": ["seeded"], "use": "https://home.example.net", "conn": False}
    assert got["onDeck"] == [True, False, False, False]


def test_each_deck_keeps_its_own_search_engine_and_page_reads():
    got = _node(r"""
const eng = await import(root + 'lib/engines.js')
chrome.permissions.contains = async () => true
await eng.saveSearchPick('https://work.example.com', 'google')
await eng.saveSearchPick('https://home.example.net', 'bing')
await eng.saveSearchPick('https://home.example.net', 'nonsense')   // not an engine: off
const out = {
  work: await eng.loadSearchPick('https://work.example.com'), home: await eng.loadSearchPick('https://home.example.net'),
  served: { work: await eng.servedEngines('https://work.example.com'), home: await eng.servedEngines('https://home.example.net'),
            nobody: await eng.servedEngines('') },
}
console.log(JSON.stringify(out))
""")
    assert got["work"] == "google" and got["home"] == ""
    assert got["served"] == {"work": ["google"], "home": [], "nobody": []}


def test_the_worker_keeps_a_socket_to_every_deck():
    got = _node(r"""
const api = await import(root + 'lib/api.js')
await chrome.storage.local.set({ hands: { on: true, front: false } })
await api.saveDeck({ url: 'https://work.example.com', token: 'tw', user: {} })
await api.saveDeck({ url: 'https://home.example.net', token: 'th', user: {} })
const hands = await import(root + 'hands.js')
await hands.startHands()
await tick()
const out = {}
const byUrl = (u) => sockets.filter((s) => s.url === u && !s.closed)
const work = byUrl('wss://work.example.com/fd/clip/hands/ws')[0]
const home = byUrl('wss://home.example.net/fd/clip/hands/ws')[0]
out.sockets = sockets.map((s) => s.url)
work.open(); home.open()
out.hellos = [work.sent[0], home.sent[0]].map((h) => ({ type: h.type, token: h.token, hands: h.hands, primary: h.primary }))
work.say({ type: 'welcome', search_pick: '', fetch_mode: '' }); home.say({ type: 'welcome', search_pick: '', fetch_mode: '' })
await tick()
const status = (await chrome.storage.session.get('handsStatus')).handsStatus
out.status = Object.fromEntries(Object.entries(status).map(([k, v]) => [k, v.state]))
// the work deck put in use: both decks hear which one is in use now
await api.useDeck('https://work.example.com')
await tick()
out.inUse = { work: work.sent.filter((m) => m.type === 'prefs').pop()?.primary, home: home.sent.filter((m) => m.type === 'prefs').pop()?.primary }
// both decks have a "researcher"; each answer goes back to the deck that asked
work.say({ type: 'act', id: 'ha_w1', agent: { slug: 'researcher', name: 'Researcher' }, action: 'tabs', args: {} })
home.say({ type: 'act', id: 'ha_h1', agent: { slug: 'researcher', name: 'Researcher' }, action: 'tabs', args: {} })
await tick(80)
out.results = { work: work.sent.filter((m) => m.type === 'result').map((m) => [m.id, m.ok]),
                home: home.sent.filter((m) => m.type === 'result').map((m) => [m.id, m.ok]) }
const log = (await chrome.storage.session.get('handsLog')).handsLog
out.log = log.map((e) => [e.key, e.deck])
// Stop the work deck's researcher: only that deck hears it, and its next act is refused
await chrome.storage.local.set({ handsStopped: ['https://work.example.com|researcher'] })
await tick()
out.stopped = { work: work.sent.filter((m) => m.type === 'stopped').pop()?.agents, home: home.sent.filter((m) => m.type === 'stopped').pop()?.agents }
work.say({ type: 'act', id: 'ha_w2', agent: { slug: 'researcher', name: 'Researcher' }, action: 'tabs', args: {} })
home.say({ type: 'act', id: 'ha_h2', agent: { slug: 'researcher', name: 'Researcher' }, action: 'tabs', args: {} })
await tick(80)
out.afterStop = { work: work.sent.find((m) => m.id === 'ha_w2')?.ok, home: home.sent.find((m) => m.id === 'ha_h2')?.ok }
// each deck's agent is refused the other deck's pages
home.say({ type: 'act', id: 'ha_h3', agent: { slug: 'researcher', name: 'Researcher' }, action: 'navigate', args: { url: 'https://work.example.com/' } })
await tick(80)
out.offLimits = home.sent.find((m) => m.id === 'ha_h3')?.error || ''
// a stop kept from before decks (a bare slug) holds on every deck
await chrome.storage.local.set({ handsStopped: ['researcher'] })
await tick()
out.bare = { work: work.sent.filter((m) => m.type === 'stopped').pop()?.agents, home: home.sent.filter((m) => m.type === 'stopped').pop()?.agents }
// the home deck disconnected: its socket goes, the work deck's stays
await api.forgetDeck('https://home.example.net')
await tick()
out.after = { homeClosed: !!home.closed, workClosed: !!work.closed, open: sockets.filter((s) => !s.closed).map((s) => s.url) }
const status2 = (await chrome.storage.session.get('handsStatus')).handsStatus
out.status2 = Object.keys(status2)
console.log(JSON.stringify(out))
process.exit(0)   // the worker's ping timers would keep node up
""")
    assert sorted(got["sockets"]) == ["wss://home.example.net/fd/clip/hands/ws", "wss://work.example.com/fd/clip/hands/ws"]
    # home was connected last, so it's the deck in use
    assert got["hellos"] == [{"type": "hello", "token": "tw", "hands": True, "primary": False},
                             {"type": "hello", "token": "th", "hands": True, "primary": True}]
    assert got["inUse"] == {"work": True, "home": False}
    assert got["status"] == {"https://work.example.com": "on", "https://home.example.net": "on"}
    assert got["results"] == {"work": [["ha_w1", True]], "home": [["ha_h1", True]]}
    assert ["https://work.example.com|researcher", "https://work.example.com"] in got["log"]
    assert ["https://home.example.net|researcher", "https://home.example.net"] in got["log"]
    assert got["stopped"] == {"work": ["researcher"], "home": []}
    assert got["afterStop"] == {"work": False, "home": True}
    assert "own pages are off-limits" in got["offLimits"]
    assert got["bare"] == {"work": ["researcher"], "home": ["researcher"]}
    assert got["after"] == {"homeClosed": True, "workClosed": False, "open": ["wss://work.example.com/fd/clip/hands/ws"]}
    assert got["status2"] == ["https://work.example.com"]


def test_a_visitors_page_lends_its_agent_the_browser_only_when_they_say_so():
    """A public page's connection (…/a/<name>, plan §5.6d): no socket until the
    visitor turns on "Let <agent> use this browser" there — the person's
    "Agents can use this browser" doesn't open it; then hands only, to the
    deck's origin, fewer actions; off again (or the page disconnected) closes it."""
    got = _node(r"""
const api = await import(root + 'lib/api.js')
const PAGE = 'https://deck.example/a/helper'
await chrome.storage.local.set({ hands: { on: true, front: false } })   // the person's switch, for their own deck
await api.saveDeck({ url: 'https://deck.example', token: 'tp', user: {} })
await api.saveDeck({ url: PAGE, token: 'cc_vb_v', user: {}, visitor: { slug: 'helper', title: 'Ask the helper', path: '/a/helper' } })
const hands = await import(root + 'hands.js')
await hands.startHands()
await tick()
const out = {}
const open = () => sockets.filter((s) => !s.closed)
const helloOf = (s) => s.sent.find((m) => m.type === 'hello')
out.before = open().map((s) => { s.open(); return helloOf(s).token })
out.statusBefore = (await chrome.storage.session.get('handsStatus')).handsStatus[PAGE]?.state
out.lendsBefore = await api.visitorLends(PAGE)
await api.setVisitorLends(PAGE, true)
await tick()
out.lends = await api.visitorLends(PAGE)
const page = open().find((s) => { if (s.readyState === 0) s.open(); return helloOf(s)?.token === 'cc_vb_v' })
out.url = page?.url
const h = helloOf(page)
out.hello = { hands: h.hands, search: h.search, fetch: h.fetch, primary: h.primary }
page.say({ type: 'welcome', search_pick: '', fetch_mode: '' })
await tick()
const agent = { slug: 'helper', name: 'Ask the helper' }
page.say({ type: 'act', id: 'ha_v1', agent, action: 'tabs', args: {} })
page.say({ type: 'act', id: 'ha_v2', agent, action: 'javascript', args: { text: 'document.cookie' } })
page.say({ type: 'act', id: 'ha_v3', agent, action: 'download', args: { url: 'https://x.example/f.pdf' } })
await tick(80)
out.results = page.sent.filter((m) => m.type === 'result').map((m) => [m.id, m.ok, m.error || ''])
// Stopped on this page: "This visitor"
await chrome.storage.local.set({ handsStopped: [PAGE + '|helper'] })
await tick()
page.say({ type: 'act', id: 'ha_v4', agent, action: 'tabs', args: {} })
await tick(80)
out.stopped = page.sent.find((m) => m.id === 'ha_v4')?.error || ''
await chrome.storage.local.set({ handsStopped: [] })
await api.setVisitorLends(PAGE, false)
await tick()
out.offClosed = !!page.closed
out.statusOff = (await chrome.storage.session.get('handsStatus')).handsStatus[PAGE]?.state
const made = sockets.length
await api.setVisitorLends(PAGE, true)
await tick()
out.again = sockets.slice(made).filter((s) => !s.closed).length
await api.forgetDeck(PAGE)
await tick()
out.forgot = { lends: await api.visitorLends(PAGE), kept: (await chrome.storage.local.get('visitorHands')).visitorHands }
out.left = open().map((s) => helloOf(s)?.token)
console.log(JSON.stringify(out))
process.exit(0)   // the worker's ping timers would keep node up
""")
    # The person's own deck lends; the page doesn't until its visitor says so.
    assert got["before"] == ["tp"] and got["lendsBefore"] is False and got["statusBefore"] == "off"
    assert got["lends"] is True and got["url"] == "wss://deck.example/fd/clip/hands/ws"
    assert got["hello"] == {"hands": True, "search": [], "fetch": False, "primary": False}
    results = {act: (ok, error) for act, ok, error in got["results"]}
    assert set(results) == {"ha_v1", "ha_v2", "ha_v3"} and results["ha_v1"][0] is True
    for act in ("ha_v2", "ha_v3"):   # no scripts, no downloads
        assert results[act][0] is False and "visitor's browser" in results[act][1]
    assert got["stopped"].startswith("This visitor stopped you")
    assert got["offClosed"] is True and got["statusOff"] == "off"
    assert got["again"] == 1
    assert got["forgot"] == {"lends": False, "kept": {}}
    assert got["left"] == ["tp"]


def test_a_page_from_the_mac_opens_in_a_tab_of_the_agents_own():
    """``take_page`` (Flight Deck's question, for a web page handed over from the
    person's Mac): only when a tab of this browser shows that address does the
    agent get it — in a tab of its own group, the person's tab untouched — and
    a page that isn't here leaves no tab and no line in the panel's log."""
    got = _node(r"""
const api = await import(root + 'lib/api.js')
await chrome.storage.local.set({ hands: { on: true, front: false } })
await api.saveDeck({ url: 'https://work.example.com', token: 'tw', user: {} })
// Chrome's tabs, groups and windows, as far as the worker asks. The debugger is kept off every tab
// (as where another extension's frame is in the page), so pages open the plain way.
const SHOP = 'https://shop.example.com/orders?open=1'
let nextTab = 10, nextGroup = 100
const tabs = [
  { id: 1, windowId: 1, groupId: -1, incognito: false, active: true, status: 'complete', title: 'Orders', url: SHOP + '#top' },
  { id: 2, windowId: 2, groupId: -1, incognito: true, active: true, status: 'complete', title: 'Private', url: 'https://private.example.com/' },
  { id: 3, windowId: 1, groupId: -1, incognito: false, active: false, status: 'complete', title: 'News', url: 'https://news.example.com/' },
  { id: 4, windowId: 3, groupId: -1, incognito: false, active: true, status: 'complete', title: 'Slow', url: 'https://slow.example.com/' },
]
const groupOf = {}
chrome.tabs.query = async (q = {}) => tabs.filter((t) => (q.groupId == null || t.groupId === q.groupId)
  && (q.active == null || t.active === q.active) && (q.windowId == null || t.windowId === q.windowId)).map((t) => ({ ...t }))
chrome.tabs.get = async (id) => { const t = tabs.find((x) => x.id === id); if (!t) throw new Error('No tab'); return { ...t } }
chrome.tabs.create = async ({ windowId, url, active }) => {
  const t = { id: nextTab++, windowId, groupId: -1, incognito: false, active: !!active, status: 'complete', title: '', url }
  tabs.push(t); return { ...t }
}
// A page on slow.example.com never finishes loading.
chrome.tabs.update = async (id, change) => {
  Object.assign(tabs.find((x) => x.id === id), change, change.url ? { title: 'Orders' } : {},
                /slow\.example/.test(change.url || '') ? { status: 'loading' } : {})
}
chrome.tabs.group = async ({ groupId, tabIds, createProperties }) => {
  const g = groupId ?? nextGroup++
  if (groupId == null) groupOf[g] = { windowId: createProperties.windowId, title: '' }
  for (const id of tabIds) tabs.find((x) => x.id === id).groupId = g
  return g
}
chrome.tabGroups.get = async (id) => { if (!groupOf[id]) throw new Error('No group'); return { ...groupOf[id] } }
chrome.tabGroups.update = async (id, change) => { Object.assign(groupOf[id], change) }
chrome.windows.getLastFocused = async () => ({ id: 1 })
chrome.debugger.attach = async () => { throw new Error('Cannot access a chrome-extension:// URL of different extension') }
chrome.scripting = { executeScript: async () => { throw new Error('no scripting here') } }

const hands = await import(root + 'hands.js')
await hands.startHands()
await tick()
const work = sockets.find((s) => s.url === 'wss://work.example.com/fd/clip/hands/ws')
work.open()
work.say({ type: 'welcome', search_pick: '', fetch_mode: '' })
await tick()
const agent = { slug: 'researcher', name: 'Researcher' }
const ask = async (id, url, ms = 300, within) => {
  work.say({ type: 'act', id, agent, action: 'take_page', args: within ? { url, within } : { url } })
  for (let waited = 0; waited < ms + 6000; waited += 100) {
    await tick(100)
    const r = work.sent.find((m) => m.type === 'result' && m.id === id)
    if (r) return { ok: r.ok, data: r.data, content: r.content || '', error: r.error || '' }
  }
  return null
}
const out = {}
out.nowhere = await ask('t1', 'https://nowhere.example.com/')
out.private = await ask('t2', 'https://private.example.com/')
out.behind = await ask('t2b', 'https://news.example.com/')
out.tabsAfterNo = tabs.length
out.taken = await ask('t3', SHOP)
const mine = tabs.find((t) => t.id === out.taken?.data?.tab)
out.mine = mine && { url: mine.url, group: mine.groupId !== -1, title: groupOf[mine.groupId]?.title }
out.theirs = { url: tabs[0].url, groupId: tabs[0].groupId }
out.again = await ask('t4', SHOP + '#elsewhere')
out.tabsAfter = tabs.length
out.deck = await ask('t5', 'https://work.example.com/console')
out.file = await ask('t6', 'file:///etc/hosts')
const t0 = Date.now()
out.slow = await ask('t8', 'https://slow.example.com/', 300, 6)
out.slowMs = Date.now() - t0
await chrome.storage.local.set({ handsStopped: ['https://work.example.com|researcher'] })
await tick()
out.stopped = await ask('t7', SHOP)
const log = (await chrome.storage.session.get('handsLog')).handsLog
out.log = log.map((e) => [e.text, e.state])
console.log(JSON.stringify(out))
process.exit(0)
""")
    no = {"ok": True, "data": {"here": False}, "content": "No window of this browser shows that address.", "error": ""}
    assert got["nowhere"] == no
    assert got["private"] == no                       # a private window's tab is never matched
    assert got["behind"] == no                        # nor a tab in the background: a window shows its active tab
    assert got["tabsAfterNo"] == 4
    shop = "https://shop.example.com/orders?open=1"
    assert got["taken"]["ok"] and got["taken"]["data"] == {"here": True, "tab": 10, "opened": True}
    assert got["taken"]["content"].startswith(f"Opened in tab 10: Orders — {shop}")
    assert got["mine"] == {"url": shop, "group": True, "title": "Researcher"}
    assert got["theirs"] == {"url": shop + "#top", "groupId": -1}      # the person's tab is left as it was
    # Asked again (another place on the same page): the agent's own tab already shows it.
    assert got["again"]["data"] == {"here": True, "tab": 10, "opened": False} and "already yours" in got["again"]["content"]
    assert got["tabsAfter"] == 5
    assert got["deck"]["ok"] is False and "off-limits" in got["deck"]["error"]
    # A page that is slow to load: the answer comes while Flight Deck still waits, saying the tab is the agent's.
    assert got["slow"]["ok"] and got["slow"]["data"]["here"] is True and got["slow"]["data"]["opened"] is True
    assert "still loading" in got["slow"]["content"] and got["slowMs"] < 5000
    assert got["file"]["ok"] is False and "Only web pages" in got["file"]["error"]
    assert got["stopped"]["ok"] is False and "stopped you" in got["stopped"]["error"]
    took = "Took over shop.example.com from the Mac, in a tab of its own"
    assert [row for row in got["log"] if row[1] == "done"] == [
        [took, "done"], [took, "done"], [took.replace("shop.", "slow."), "done"]]
    assert not [row for row in got["log"] if "nowhere" in row[0] or "private" in row[0]]
