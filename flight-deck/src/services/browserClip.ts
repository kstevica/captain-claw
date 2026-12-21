// Captain for Chrome — the deck side (captain_claw/flight_deck/browser_clip.py).
//
// A browser connects by pairing: the extension shows a code and opens
// <deck>/connect-browser#<code>; the signed-in person approves it here and
// the extension gets a personal access token named "Browser · <browser>".
// Connected browsers are listed (and disconnected) in Connections → Browser.
// Captain for Mac pairs the same way (kind "desktop", token "Desktop · <Mac>")
// and is listed beside them.

import { useAuthStore, refreshAccessToken } from '../stores/authStore'

function authHeaders(): Record<string, string> {
  const { token, authEnabled } = useAuthStore.getState()
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (authEnabled && token) headers['Authorization'] = `Bearer ${token}`
  return headers
}

async function fdFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const state = useAuthStore.getState()
  if (state.authEnabled === true && !state.token) {
    if (!(await refreshAccessToken())) throw new Error('Not authenticated')
  }
  const build = (): RequestInit => ({ headers: authHeaders(), credentials: 'include', ...init })
  let res = await fetch(path, build())
  if (res.status === 401 && useAuthStore.getState().authEnabled) {
    if (!(await refreshAccessToken())) {
      useAuthStore.getState().clearAuth()
      throw new Error('Session expired')
    }
    res = await fetch(path, build())
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(typeof body.detail === 'string' && body.detail ? body.detail : `HTTP ${res.status}`)
  }
  return res.json()
}

export type ClipKind = 'browser' | 'desktop'

export interface ConnectedBrowser {
  id: string
  kind?: ClipKind
  name: string
  created_at: string
  last_used_at: string | null
  /** The extension's version as this browser last said it — for a Mac, Captain for Mac's ('' = not said yet). */
  version?: string
  /** Against this deck's copy: 'update' = the deck has a newer one, 'ahead' = the browser's (or Mac's) is newer. */
  version_state?: '' | 'same' | 'update' | 'ahead'
  /** A desktop app's OS: Captain for Mac or Captain for Windows. */
  os?: '' | 'mac' | 'windows'
}

export interface PairInfo {
  code: string
  browser: string
  kind?: ClipKind
  /** A desktop app's OS ('windows' for Captain for Windows; '' for Captain for Mac, which says none). */
  os?: string
  ip: string
  user_agent: string
  created_at: string
  same_network: boolean
  expires_in: number
}

export const EXTENSION_ZIP = '/fd/clip/extension.zip'
export const MAC_APP_ZIP = '/fd/clip/mac-app.zip'
export const WIN_APP_ZIP = '/fd/clip/win-app.zip'
export const PAIR_PATH = '/connect-browser'

export const listBrowsers = () => fdFetch<{ browsers: ConnectedBrowser[] }>('/fd/browsers').then((r) => r.browsers)

/** The connected browsers, Macs and PCs, and whether this deck has Captain for Mac and Captain for Windows to hand out. */
export const listConnections = () =>
  fdFetch<{
    browsers: ConnectedBrowser[]; mac_app?: boolean; mac_app_version?: string; mac_app_notarized?: boolean; extension_version?: string
    win_app?: boolean; win_app_version?: string; win_app_signed?: string
  }>('/fd/browsers')
    .then((r) => ({
      browsers: r.browsers, macApp: !!r.mac_app, extensionVersion: r.extension_version || '',
      // The Captain for Mac this deck hands out ('' = it doesn't know which), and whether Apple checked that copy.
      macAppVersion: r.mac_app_version || '', macAppNotarized: !!r.mac_app_notarized,
      // The Captain for Windows it hands out (a deck from before it says nothing), and who signed that copy ('' = nobody).
      winApp: !!r.win_app, winAppVersion: r.win_app_version || '', winAppSigned: r.win_app_signed || '',
    }))

/** A Mac that lends its hands to the person's agents now (Captain for Mac › Settings › Hands). */
export interface MacHands {
  id: string
  name: string
  version: string
  /** Agents the person stopped there (their ids). Only the Mac lets one again. */
  stopped: string[]
  working: { agent: string; app: string; paused: boolean } | null
  /** Its screen is locked: nothing there is read or worked until the person unlocks it. */
  locked: boolean
}

export interface MacAct {
  agent: string
  slug: string
  app: string
  mac: string
  doing?: string
  paused?: boolean
  for_s?: number
  says?: string
  ok?: boolean
  error?: string
  at?: string
}

export interface MacActivity {
  state: 'connected' | 'offline' | 'not_set_up'
  macs: MacHands[]
  now: MacAct[]
  recent: MacAct[]
}

/** What the person's Macs do for their agents now, and did last. */
export const macActivity = (recent = 5) => fdFetch<MacActivity>(`/fd/mac-hands/activity?recent=${recent}`)

/** Stop an agent on a Mac (agent '' = every agent working there). Only the Mac lets it again. */
export const stopOnMac = (mac: string, agent = '') =>
  fdFetch<{ ok: boolean; macs: number }>('/fd/mac-hands/stop', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mac, agent }),
  })

export const removeBrowser = (id: string) =>
  fdFetch<{ ok: boolean }>(`/fd/browsers/${encodeURIComponent(id)}`, { method: 'DELETE' })

export const pairInfo = (code: string) => fdFetch<PairInfo>(`/fd/browsers/pair?code=${encodeURIComponent(code)}`)

export const decidePair = (code: string, approve: boolean) =>
  fdFetch<{ ok: boolean; status: string }>('/fd/browsers/pair', {
    method: 'POST', body: JSON.stringify({ code, approve }),
  })

/** The code a pairing link carried (<deck>/connect-browser#KQ7-M2X), read once at load. */
export function pairCodeFromLocation(): string {
  if (window.location.pathname !== PAIR_PATH) return ''
  const raw = decodeURIComponent(window.location.hash.replace(/^#/, '')).toUpperCase().replace(/[^A-Z0-9]/g, '')
  return raw.length === 6 ? `${raw.slice(0, 3)}-${raw.slice(3)}` : ''
}

// ── Recordings (captain_claw/flight_deck/browser_recordings.py) ──
//
// A process the person recorded in Captain for Chrome — or, on a Mac, in
// Captain for Mac (where: 'mac', its steps in apps) — an agent does again.
// Kept on the deck: its steps, the extra data every run reads first, and how
// its runs went.

export interface RecordingAsk { id: string; label: string; was: string; kind: string; options?: string[] }

export interface RecordingSummary {
  id: string
  name: string
  about: string
  /** 'mac': shown in apps on the person's Mac; else in the browser. */
  where?: string
  /** A Mac recording's apps, in the order they come up. */
  apps?: string[]
  site: string
  start_url: string
  steps: number
  asks: RecordingAsk[]
  asks_during: string[]
  agent_decides: string[]
  created_at: string
  updated_at: string
  runs: number
  last_run_at: string
  data?: number
}

export interface RecordingData { id: string; name: string; size: number; type: string; origin: string; added_at: string }

export interface RecordingRun {
  id: string
  recording: string
  name: string
  site: string
  agent: string
  agent_slug: string
  browser: string
  started_at: string
  ended_at: string
  /** thinking | done | error | stopped | lost (the deck restarted meanwhile) */
  status: string
  note: string
  inputs: { label: string; value: string }[]
  folder: string
  vfs: string
  extra: string[]
  steps: number
  result: string
  error: string
  steps_done?: string[]
}

export interface RecordingDetail extends Omit<RecordingSummary, 'data'> {
  step_lines: string[]
  data: RecordingData[]
  /** How its runs went, the newest first (`runs` is how many). */
  history: RecordingRun[]
  limits: { files: number; bytes: number }
}

const rec = (id: string) => `/fd/browser-recordings/${encodeURIComponent(id)}`

export const listRecordings = () =>
  fdFetch<{ recordings: RecordingSummary[]; runs: RecordingRun[] }>('/fd/browser-recordings')
export const getRecording = (id: string) => fdFetch<RecordingDetail>(rec(id))
export const deleteRecording = (id: string) => fdFetch<{ ok: boolean }>(rec(id), { method: 'DELETE' })
export const addRecordingData = (id: string, ids: string[]) =>
  fdFetch<{ added: RecordingData[]; items: RecordingData[] }>(`${rec(id)}/data`, { method: 'POST', body: JSON.stringify({ ids }) })
export const dropRecordingData = (id: string, itemId: string) =>
  fdFetch<{ items: RecordingData[] }>(`${rec(id)}/data/${encodeURIComponent(itemId)}`, { method: 'DELETE' })
/** A link that opens (or downloads) one file: the sign-in token rides along, as file links do. */
export function recordingDataUrl(id: string, itemId: string, download = false): string {
  const { token, authEnabled } = useAuthStore.getState()
  const q = new URLSearchParams()
  if (download) q.set('download', 'true')
  if (authEnabled && token) q.set('fd_token', token)
  const qs = q.toString()
  return `${rec(id)}/data/${encodeURIComponent(itemId)}/file${qs ? `?${qs}` : ''}`
}

// ── The agents' web searches in the person's Chrome (browser_search.py) ──
//
// Off until the person picks an engine (Profile → Web searches); Captain for
// Chrome then asks, once, to read that engine's result pages.

export interface SearchEngineInfo {
  id: string
  name: string
  host: string
}

export interface ChromeSearchStatus {
  /** The engine picked ('' = off). */
  engine: string
  engines: SearchEngineInfo[]
  /** The person's browsers connected now and the engines each runs searches on. */
  browsers: { browser: string; version: string; engines: string[]; ready: boolean }[]
  /** Captain for Chrome is paired in one of their browsers at all. */
  extension_set_up: boolean
}

export const getChromeSearch = () => fdFetch<ChromeSearchStatus>('/fd/web-search/chrome')
export const setChromeSearch = (engine: string) =>
  fdFetch<ChromeSearchStatus>('/fd/web-search/chrome', { method: 'PUT', body: JSON.stringify({ engine }) })

// ── Pages read in the person's Chrome for their agents' web_fetch (browser_fetch.py) ──

export type ChromeFetchMode = '' | 'blocked' | 'always'

export interface ChromeFetchStatus {
  /** '' = off; 'blocked' = only pages that turn Flight Deck away; 'always' = every page. */
  mode: ChromeFetchMode
  /** Only these sites ([] = any site). */
  sites: string[]
  browsers: { browser: string; version: string; ready: boolean }[]
  extension_set_up: boolean
}

export const getChromeFetch = () => fdFetch<ChromeFetchStatus>('/fd/web-fetch/chrome')
export const setChromeFetch = (mode: ChromeFetchMode, sites: string[]) =>
  fdFetch<ChromeFetchStatus>('/fd/web-fetch/chrome', { method: 'PUT', body: JSON.stringify({ mode, sites }) })

// ── Captain for Chrome in the sidebar (browser_clip.browser_activity) ──
//
// Whether the person's Chrome is connected, what it does for their agents
// now, and what it did last — in plain words, never what was typed.

export type ChromeState = 'connected' | 'offline' | 'not_set_up'

export interface ChromeBrowserLive {
  name: string
  version: string
  version_state: '' | 'same' | 'update' | 'ahead'
  /** “Agents can use this browser” is on in its panel. */
  agents_can_use: boolean
  /** Engines it runs the agents' web searches on. */
  searches: string[]
  /** It reads pages for the agents' web_fetch. */
  reads_pages: boolean
  connected_s: number
}

export interface ChromeActNow {
  agent: string
  slug: string
  /** Short, for the sidebar's row ("Clicking"). */
  doing: string
  /** In full, for the dialog's log ("Looking for “Post”"). */
  says: string
  site: string
  /** The page its tab is on: host and path, never the query. */
  page: string
  title: string
  for_s: number
  browser: string
  /** A robot check is open in their Chrome, waiting for them. */
  needs_you: boolean
}

export interface ChromeActDone {
  agent: string
  slug: string
  /** Short ("Clicked"). */
  did: string
  /** In full ("Clicked button “Post”", "Looked for “Post” · 3 matches"). */
  says: string
  site: string
  /** The page its tab was on: host and path, never the query. */
  page: string
  title: string
  at: string
  took_s: number
  ok: boolean
  browser: string
  /** Why it didn't work (its first line). */
  error?: string
  robot?: { site: string; outcome: string }
}

export interface ChromeActivity {
  /** connected: a browser of theirs is open to Flight Deck now; offline: paired, none open; not_set_up: never paired. */
  state: ChromeState
  /** One that's connected lets the agents' browser tool use it. */
  lent: boolean
  browsers: ChromeBrowserLive[]
  paired: { name: string; last_used_at: string | null }[]
  now: ChromeActNow[]
  recent: ChromeActDone[]
  extension_version: string
  /** This Flight Deck has the extension to hand out. */
  download: boolean
}

/** `recent`: how many finished acts to send — the sidebar's row needs the newest only. */
export const getChromeActivity = (recent?: number) =>
  fdFetch<ChromeActivity>(`/fd/browsers/activity${recent === undefined ? '' : `?recent=${recent}`}`)
