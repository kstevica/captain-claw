// The visitor's side of Flight Deck's public-agent API (public_agent_routes.py):
// the page, the code, the session cookie, the visitor's name and allowance,
// and their own files and tables on the agent. Every route is under /fd/public/a/<slug>.
//
// The guest token (15 minutes) travels as a Bearer header: a file is fetched
// as a blob, so no token lands in history or a Referer. Only the socket takes
// it in its URL (a browser WebSocket can't send a header); a renewed token
// then goes over the open socket (fd_auth).

export type Theme = 'auto' | 'light' | 'dark'
export type PageStatus = 'open' | 'asleep' | 'stopped' | 'paused' | 'gone'

/** The picture the owner gave the agent in Flight Deck: an emoji, or an
 *  image served at a public URL. Absent or null: its initials. */
export type AgentPicture = { emoji: string } | { image: string }

export interface PageView {
  slug: string
  title: string
  tagline: string
  welcome: string
  starters: string[]
  accent: string
  theme: Theme
  disclaimer: string
  status: PageStatus
  files: boolean
  /** Visitors may have the agent schedule tasks (its owner can turn it off). */
  schedules?: boolean
  /** A visitor without a code can press Start and get one of their own. */
  auto: boolean
  picture?: AgentPicture | null
  /** Where the visitor's own AI assistant connects (MCP), '' when the owner keeps agents out. */
  mcp?: string
  /** Who made the agent, on which deck: a creator's page says so (null: the deck's admins'). */
  made_by?: MadeBy | null
  /** false: the owner isn't a trusted creator, so links from files and apps stay sandboxed. */
  trusted?: boolean
  /** false: the deck's admin hid "Powered by Captain" (Branding). */
  powered_by?: boolean
  /** The page's own Telegram bot (its username) when it answers: "Continue in Telegram". */
  telegram?: string
  /** Its owner lets the agent write to visitors first, now and then (check-ins). */
  checkins?: boolean
  /** The Share button: false when its owner turned it off. */
  share?: boolean
  /** Its owner's own words while they pause it ('' or absent: the standard ones). */
  paused_message?: string
  /** Answers read aloud and voice messages (public_voice): on when its owner
   *  turned voice on and has a Soniox key for it; the page's main language. */
  voice?: { on: boolean; language: string }
}

/** A creator's page (not an admin's): who made it and where; ``path`` leads to
 *  the creator's own page (/u/<handle>) when they have one. */
export interface MadeBy { name: string; deck: string; path?: string }

export interface Allowance { used: number; limit: number; remaining: number | null }

export interface Quota {
  resets_at: string
  messages: Allowance
  tokens: Allowance
  blocked: string | null
  warning: string | null
}

/** Another agent the visitor's code opens (or this page's: ``current``). */
export interface AgentChoice {
  slug: string
  title: string
  tagline: string
  accent: string
  status: PageStatus
  current: boolean
  picture?: AgentPicture | null
}

/** More of the owner's agents the visitor can add themself (/join): open to
 *  anyone and listed on the deck's sign-in page. */
export interface JoinableAgent {
  slug: string
  title: string
  tagline: string
  accent: string
  status: PageStatus
  picture?: AgentPicture | null
}

export interface Me {
  name: string
  quota: Quota | null
  agents?: AgentChoice[]
  more?: JoinableAgent[]
  /** Their own access code, for the menu; "" when Flight Deck can't read it back. */
  code?: string
  /** A Telegram account of theirs already speaks as them on this page's bot. */
  telegram?: boolean
  /** They let the agent write to them first (when the page does: page.checkins). */
  checkins?: boolean
}

/** One thing the visitor's agents keep in mind about them (visitor memory):
 *  every agent their code opens reads the same notes. */
export interface VisitorNote {
  id: string
  text: string
  /** "You", or the title of the agent that remembered it. */
  by: string
  /** An agent wrote it (else the visitor). */
  agent: boolean
  at: string
}

export interface NoteList { notes: VisitorNote[]; max: number; note_max: number }

export interface Session { token: string; expires_in: number; me: Me }

/** A new visitor's session, and the code the page just made for them
 *  (sent this once). */
export interface Started extends Session { code: string }

export interface VisitorFile {
  id: string
  path: string
  filename: string | null
  extension: string | null
  size: number | null
  modified: string | number | null
  mime_type: string | null
  is_text: boolean | null
  can_delete: boolean
}

export interface FileList {
  files: VisitorFile[]
  truncated: boolean
  upload: { max_bytes: number; extensions: string[] }
}

/** One of the visitor's own tables in the agent's datastore (read-only here:
 *  the agent makes and changes them in the chat). */
export interface VisitorTable {
  name: string
  columns: { name: string; type?: string }[] | null
  row_count: number | null
  created_at: string | null
  updated_at: string | null
}

/** A page of a table's rows. ``_mine``: the visitor added it (else the
 *  agent's owner did); ``_id`` is the row's number. */
export interface TableRows {
  columns: string[] | null
  rows: (Record<string, unknown> & { _id?: unknown; _mine?: boolean })[]
  total: number | null
  offset: number | null
  limit: number | null
}

export type ExportFormat = 'csv' | 'xlsx'

export class ApiError extends Error {
  status: number
  code: string
  constructor(status: number, code: string, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

/** The page's address: /a/<slug>. */
export const SLUG = (() => {
  const seg = window.location.pathname.split('/')[2] || ''
  try { return decodeURIComponent(seg) } catch { return seg }
})()

const BASE = `/fd/public/a/${encodeURIComponent(SLUG)}`

/** The owner's live preview: this page in an iframe of the deck's Share
 *  dialog, at /a/_preview (no real page has a "_" in its address). It never
 *  reaches Flight Deck — the dialog posts the look (preview.ts). */
export const PREVIEW_SLUG = '_preview'
export const PREVIEW = SLUG === PREVIEW_SLUG && window.parent !== window
export const PREVIEW_MESSAGE = 'This is a preview. Visitors can do this on the live page.'

/** In a chat bubble on another website (embed.js opens /a/<slug>?embed=1 in
 *  a frame). Browsers keep a third party's cookies back there, so the page
 *  keeps its session itself, in storage the browser keeps apart per website,
 *  and sends it back in a header (public_agent_routes._session_raw). */
export const EMBED = !PREVIEW && window.parent !== window
  && new URLSearchParams(window.location.search).get('embed') === '1'

const sessionKey = (slug: string) => `pub.${slug}.session`

function storage(which: 'local' | 'session'): Storage | null {
  try { return which === 'local' ? window.localStorage : window.sessionStorage } catch { return null }
}

function keptIn(which: 'local' | 'session', slug: string): string {
  try { return storage(which)?.getItem(sessionKey(slug)) || '' } catch { return '' }
}

function keptSession(): string {
  return keptIn('local', SLUG) || keptIn('session', SLUG)
}

/** In a bubble with nothing kept, there's no session to renew: a third
 *  party's cookie never rides (keeps a 401 out of the website's console). */
export const nothingKept = (): boolean => EMBED && !keptSession()

/** Keep (or with '' drop) the bubble's session for page *slug*: across
 *  visits when they ticked "remember me", else until the browser closes, as
 *  the cookie would. Without *remember*, where this page's is kept now. */
function keepSession(session: string, slug: string = SLUG, remember?: boolean): void {
  if (!EMBED) return
  const across = remember ?? !keptIn('session', SLUG)
  for (const which of ['local', 'session'] as const) {
    try { storage(which)?.removeItem(sessionKey(slug)) } catch { /* nothing kept there */ }
  }
  if (!session) return
  try { storage(across ? 'local' : 'session')?.setItem(sessionKey(slug), session) } catch { /* storage off: signed in until the bubble closes */ }
}

/** A new session from the deck for a page in a bubble (_with_session). */
function adoptKept<T>(body: T, slug: string = SLUG, remember?: boolean): T {
  const session = (body as { session?: unknown }).session
  if (typeof session === 'string') keepSession(session, slug, remember)
  return body
}

/** Tell the website around the bubble (embed.js): its close button, a reply
 *  while the chat was closed. Nothing but the type goes. */
export function tellHost(type: 'captain:close' | 'captain:reply'): void {
  if (EMBED) window.parent.postMessage({ type }, '*')
}

/** An address on this deck, kept in the bubble when the page goes there. */
export function inBubble(path: string): string {
  return EMBED ? `${path}${path.includes('?') ? '&' : '?'}embed=1` : path
}

const NETWORK_MESSAGE = "Can't reach this page right now. Check your connection and try again."
const TOO_MANY = 'Too many tries. Wait a minute, then try again.'

function errorFrom(status: number, body: unknown): ApiError {
  const detail = body && typeof body === 'object' ? (body as { detail?: unknown }).detail : null
  if (detail && typeof detail === 'object') {
    const d = detail as { code?: unknown; message?: unknown }
    return new ApiError(status, String(d.code || 'error'), String(d.message || 'Something went wrong.'))
  }
  if (status === 429) return new ApiError(status, 'rate_limited', TOO_MANY)
  if (status === 413) return new ApiError(status, 'too_large', typeof detail === 'string' ? detail : 'That file is too large.')
  return new ApiError(status, 'error', typeof detail === 'string' && detail ? detail : 'Something went wrong.')
}

export interface AskQuestion {
  id: string
  question: string
  kind: 'text' | 'choice' | 'multiple' | 'confirm' | 'secret' | 'number'
  optional?: boolean
  help?: string
  choices?: string[]
  min?: number
  max?: number
  lines?: number
  min_length?: number
  max_length?: number
  format?: string
  min_value?: number
  max_value?: number
  integer?: boolean
  default?: unknown
  suggested?: unknown
  suggested_from?: string
}

/** A question or approval card from this page's agent, waiting for the visitor. */
export interface OpenAsk {
  id: string
  source: 'agent' | 'approval' | 'tool' | 'mcp'
  title: string
  agent_name: string
  questions: AskQuestion[]
  created: number
  seconds_left: number
  detail?: { kind?: string; kind_label?: string; summary?: string }
}

export type AskReply = { answers: Record<string, unknown> } | { declined: true }

async function call<T>(path: string, init: RequestInit = {}, token = ''): Promise<T> {
  if (PREVIEW) throw new ApiError(0, 'preview', PREVIEW_MESSAGE)
  return request<T>(BASE + path, init, token)
}

async function request<T>(url: string, init: RequestInit = {}, token = ''): Promise<T> {
  const headers = new Headers(init.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (EMBED && url.startsWith(BASE)) {
    headers.set('X-FD-Embed', '1')
    const kept = keptSession()
    if (kept) headers.set('X-FD-Session', kept)
  }
  if (typeof init.body === 'string') headers.set('Content-Type', 'application/json')
  let r: Response
  try {
    r = await fetch(url, { ...init, headers, credentials: 'same-origin', cache: 'no-store' })
  } catch {
    throw new ApiError(0, 'network', NETWORK_MESSAGE)
  }
  let body: unknown = null
  try { body = await r.json() } catch { /* not JSON */ }
  if (EMBED && r.status === 401 && url === `${BASE}/refresh`) keepSession('')
  if (!r.ok) throw errorFrom(r.status, body)
  return body as T
}

export const getPage = () => call<PageView>('')

export const redeem = (code: string, remember: boolean) =>
  call<Session>('/redeem', { method: 'POST', body: JSON.stringify({ code, remember }) }).then((b) => adoptKept(b, SLUG, remember))

/** No code yet: the page makes the visitor one of their own and signs them
 *  in (only when its owner turned that on; 403 no_auto otherwise). */
export const start = (remember: boolean) =>
  call<Started>('/start', { method: 'POST', body: JSON.stringify({ remember }) }).then((b) => adoptKept(b, SLUG, remember))

/** A fresh token from this page's session cookie (401 when there is none). */
export const refreshSession = () => call<Session>('/refresh', { method: 'POST' })

export const signOut = () =>
  call<{ ok: boolean }>('/signout', { method: 'POST' }).finally(() => keepSession(''))

/** Go to another agent the code opens: Flight Deck sets that page's session
 *  cookie, then the visitor opens its path. */
export const switchAgent = (token: string, to: string) =>
  call<{ slug: string; path: string }>('/switch', { method: 'POST', body: JSON.stringify({ to }) }, token).then((b) => adoptKept(b, b.slug))

/** Add another of the owner's agents to the visitor's code, then go there
 *  as switchAgent does: one visitor on both, their memory with them. */
export const joinAgent = (token: string, to: string) =>
  call<{ slug: string; path: string }>('/join', { method: 'POST', body: JSON.stringify({ to }) }, token).then((b) => adoptKept(b, b.slug))

export const getMe = (token: string) => call<Me>('/me', {}, token)

/** A voice message's text (Flight Deck turns the recording into it). */
export const transcribeVoice = (token: string, audio: Blob) =>
  call<{ text: string }>('/voice', { method: 'POST', body: audio, headers: { 'Content-Type': audio.type || 'audio/webm' } }, token)
    .then((b) => b.text)

/** A one-time link to the page's bot that brings this visitor there: their
 *  Telegram account then speaks as them, in the same conversation. */
export const telegramLink = (token: string) =>
  call<{ link: string; expires_in: number }>('/telegram', { method: 'POST' }, token)

// ── A creator's page (/u/<handle>): no code of its own ──

/** One of the creator's agents, as their page (and the deck's sign-in page) shows it. */
export interface CreatorAgent {
  slug: string
  path: string
  title: string
  tagline: string
  accent: string
  picture: AgentPicture | null
  status: PageStatus
  /** A new visitor gets a code by pressing Start. */
  auto: boolean
  greeting: string
  starters: string[]
}

export interface CreatorView {
  handle: string
  path: string
  name: string
  bio: string
  picture: AgentPicture | null
  deck: string
  agents: CreatorAgent[]
  /** false: the deck's admin hid "Powered by Captain" (Branding). */
  powered_by?: boolean
}

/** The creator page's address: /u/<handle>. */
export const CREATOR_HANDLE = (() => {
  const [, first, second] = window.location.pathname.split('/')
  if (first !== 'u') return ''
  try { return decodeURIComponent(second || '') } catch { return second || '' }
})()

/** The page, or ``{moved}``: the creator's new address for one they let go. */
export const getCreator = (handle: string) =>
  request<CreatorView | { moved: string }>(`/fd/public/creators/${encodeURIComponent(handle)}`)

const pageBase = (slug: string) => `/fd/public/a/${encodeURIComponent(slug)}`

/** A token from another page's session cookie (its path carries it). */
export const refreshAt = (slug: string) => request<Session>(`${pageBase(slug)}/refresh`, { method: 'POST' })

/** From the page ``from`` the visitor is signed in on, go to ``to`` with the
 *  same code: switch when it opens it already, join when it may add it. */
export const goFrom = (from: string, token: string, to: string, join: boolean) =>
  request<{ slug: string; path: string }>(`${pageBase(from)}/${join ? 'join' : 'switch'}`,
    { method: 'POST', body: JSON.stringify({ to }) }, token)

/** A report of this agent to the deck's admins (C6); a copy of the
 *  conversation goes only when ``conversation`` is true. */
export interface ReportBody { reason: string; conversation: boolean; session_id: string; lane: string }

export const reportAgent = (token: string, body: ReportBody) =>
  call<{ ok: boolean; conversation: boolean }>('/report', { method: 'POST', body: JSON.stringify(body) }, token)

/** Delete the visitor's data (C7): their conversations, files, tables, memory
 *  notes and scheduled tasks on every agent their code opens, and the code.
 *  Without a token the page's cookie says who they are. */
export const deleteMyData = (token: string) =>
  call<{ ok: boolean }>('/me', { method: 'DELETE' }, token).then((r) => { keepSession(''); return r })

export const listNotes = (token: string) => call<NoteList>('/memory', {}, token)

export const addNote = (token: string, text: string) =>
  call<NoteList>('/memory', { method: 'POST', body: JSON.stringify({ text }) }, token)

export const updateNote = (token: string, id: string, text: string) =>
  call<NoteList>(`/memory/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify({ text }) }, token)

export const deleteNote = (token: string, id: string) =>
  call<NoteList>(`/memory/${encodeURIComponent(id)}`, { method: 'DELETE' }, token)

export const clearNotes = (token: string) => call<NoteList>('/memory', { method: 'DELETE' }, token)

/** A visitor's scheduled task (public_schedules.py): set up by an agent on
 *  their turn; when due, its message is said in the chat it came from. */
export interface VisitorTask {
  id: string
  name: string
  prompt: string
  schedule: string
  /** The schedule in plain words ("Every day at 08:00"). */
  when: string
  tz: string
  on: boolean
  /** ISO times; "" when none. */
  next: string
  last: string
  /** How the last run went: ok, failed, skipped, or "" (not yet). */
  outcome: '' | 'ok' | 'failed' | 'skipped'
  note: string
  /** The agent it runs on (its page's title), and the chat (lane). */
  agent: string
  ref: string
  lane: string
}

export interface TaskList { tasks: VisitorTask[]; max: number; allowed: boolean }

export const listTasks = (token: string) => call<TaskList>('/schedules', {}, token)

export const taskAction = (token: string, id: string, action: 'pause' | 'resume' | 'run') =>
  call<TaskList>(`/schedules/${encodeURIComponent(id)}/${action}`, { method: 'POST' }, token)

export const deleteTask = (token: string, id: string) =>
  call<TaskList>(`/schedules/${encodeURIComponent(id)}`, { method: 'DELETE' }, token)

/** One of the visitor's own accounts on a system the agent uses (plan
 *  §5.15): its owner chose that visitors use their own key or sign-in there.
 *  Never a key or token: only whether it's connected. */
export interface VisitorAccount {
  server: string
  title: string
  mode: 'key' | 'oauth'
  /** For a key: how it's sent (basic also takes a user name). */
  kind: '' | 'bearer' | 'header' | 'basic' | 'query'
  label: string
  help: string
  connected: boolean
  connected_at: string
}

export interface AccountList {
  accounts: VisitorAccount[]
  /** False when this deck can't keep secrets (no encryption key set). */
  available: boolean
}

/** The message a visitor's sign-in popup posts back when it ends. */
export const ACCOUNT_MESSAGE = 'captain-claw-visitor-account'

export const listAccounts = (token: string) => call<AccountList>('/accounts', {}, token)

export const saveAccountKey = (token: string, server: string, key: string, user = '') =>
  call<AccountList>(`/accounts/${encodeURIComponent(server)}`,
    { method: 'PUT', body: JSON.stringify({ key, user }) }, token)

export const disconnectAccount = (token: string, server: string) =>
  call<AccountList>(`/accounts/${encodeURIComponent(server)}`, { method: 'DELETE' }, token)

/** The popup's first address (a one-use ticket, also set as a cookie). */
export const connectAccount = (token: string, server: string) =>
  call<{ url: string }>(`/accounts/${encodeURIComponent(server)}/connect`, { method: 'POST' }, token)

// Notifications on this device (notify.ts): the deck's key, and this device on or off.
export const pushKey = (token: string) => call<{ key: string }>('/push', {}, token)

export const pushOn = (token: string, subscription: PushSubscriptionJSON, origin: string) =>
  call<{ on: boolean }>('/push', { method: 'POST', body: JSON.stringify({ subscription, origin }) }, token)

export const setCheckins = (token: string, on: boolean) =>
  call<{ on: boolean }>('/checkins', { method: 'POST', body: JSON.stringify({ on }) }, token)

export const pushOff = (token: string, endpoint: string) =>
  call<{ on: boolean }>('/push/off', { method: 'POST', body: JSON.stringify({ endpoint }) }, token)

export const setName = (token: string, name: string) =>
  call<Me>('/me', { method: 'PUT', body: JSON.stringify({ name }) }, token)

export const listFiles = (token: string) => call<FileList>('/files', {}, token)

export const deleteFile = (token: string, id: string) =>
  call<{ ok: boolean }>('/files/delete', { method: 'POST', body: JSON.stringify({ id }) }, token)

async function fetchBlob(path: string, token: string): Promise<Blob> {
  if (PREVIEW) throw new ApiError(0, 'preview', PREVIEW_MESSAGE)
  let r: Response
  try {
    r = await fetch(BASE + path, {
      headers: { Authorization: `Bearer ${token}` }, credentials: 'same-origin', cache: 'no-store',
    })
  } catch {
    throw new ApiError(0, 'network', NETWORK_MESSAGE)
  }
  if (!r.ok) {
    let body: unknown = null
    try { body = await r.json() } catch { /* not JSON */ }
    throw errorFrom(r.status, body)
  }
  return r.blob()
}

/** A file of the visitor's, as a blob (view: as the browser shows it). */
export const fetchFile = (token: string, id: string, mode: 'view' | 'download') =>
  fetchBlob(`/files/${mode}?id=${encodeURIComponent(id)}`, token)

export const listTables = (token: string) => call<{ tables: VisitorTable[] }>('/datastore/tables', {}, token)

export const tableRows = (token: string, name: string, offset: number, limit = 50) =>
  call<TableRows>(`/datastore/tables/${encodeURIComponent(name)}/rows?offset=${offset}&limit=${limit}`, {}, token)

/** The agent's open questions: at once when they differ from *known*, else
 *  after *wait* seconds (a long poll, aborted with *signal*). */
export const listAsks = (token: string, known: string[], wait: number, signal?: AbortSignal) =>
  call<{ asks: OpenAsk[] }>(`/asks?wait=${wait}&known=${encodeURIComponent(known.join(','))}`, { signal }, token)

/** The deck's update notice (deck_update.notice): ``soon`` while a new
 *  version is tried, ``restart`` from the countdown until the deck is back
 *  (*seconds_left* during the countdown), *last*: how the last one ended. */
export interface UpdateNotice {
  level: 'none' | 'soon' | 'restart'
  id?: number
  seconds_left?: number
  last?: { id: number; phase: string } | null
}

export const getUpdateNotice = (token: string) => call<UpdateNotice>('/update', {}, token)

export const answerAsk = (token: string, id: string, reply: AskReply) =>
  call<{ ok: boolean }>(`/asks/${encodeURIComponent(id)}`, { method: 'POST', body: JSON.stringify(reply) }, token)

// Captain for Chrome, connected to this page (visitor_browsers.py).

/** A browser waiting to connect, as its approval shows it. */
export interface BrowserPair { code: string; browser: string; same_network: boolean; expires_in: number }

/** A browser of the visitor's (``here``: connected to this page, not another the code opens). */
export interface VisitorBrowser { id: string; name: string; created_at: string; last_used_at: string; here: boolean }

export const browserPair = (token: string, code: string) =>
  call<BrowserPair>(`/browser/pair?code=${encodeURIComponent(code)}`, {}, token)

export const decideBrowser = (token: string, code: string, approve: boolean) =>
  call<{ ok: boolean; status: string }>('/browser/pair', { method: 'POST', body: JSON.stringify({ code, approve }) }, token)

export const listBrowsers = (token: string) =>
  call<{ browsers: VisitorBrowser[]; download: boolean; extension_version: string }>('/browsers', {}, token)

export const removeBrowser = (token: string, id: string) =>
  call<{ ok: boolean }>(`/browsers/${encodeURIComponent(id)}`, { method: 'DELETE' }, token)

/** The extension, for "Load unpacked" (Flight Deck's own copy). */
export const EXTENSION_ZIP = '/fd/clip/extension.zip'

/** A table of the visitor's as a file (every formula-like cell defused). */
export const exportTable = (token: string, name: string, format: ExportFormat) =>
  fetchBlob(`/datastore/tables/${encodeURIComponent(name)}/export?format=${format}`, token)

/** Upload into the visitor's own folder on the agent, with progress (0–1).
 *  A FormData body, so the browser sends a Content-Length (Flight Deck
 *  refuses a streamed or too-large upload before reading it). */
export function uploadFile(token: string, file: File, lane: string,
  onProgress?: (fraction: number) => void): { done: Promise<VisitorFile>; abort: () => void } {
  if (PREVIEW) return { done: Promise.reject(new ApiError(0, 'preview', PREVIEW_MESSAGE)), abort: () => {} }
  const xhr = new XMLHttpRequest()
  const done = new Promise<VisitorFile>((resolve, reject) => {
    xhr.open('POST', `${BASE}/files/upload?lane=${encodeURIComponent(lane)}`)
    xhr.setRequestHeader('Authorization', `Bearer ${token}`)
    xhr.responseType = 'json'
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total) }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response) resolve(xhr.response as VisitorFile)
      else reject(errorFrom(xhr.status, xhr.response))
    }
    xhr.onerror = () => reject(new ApiError(0, 'network', NETWORK_MESSAGE))
    xhr.onabort = () => reject(new ApiError(0, 'aborted', 'Upload cancelled'))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
  return { done, abort: () => xhr.abort() }
}

/** This device's time zone: the times a visitor gives the agent are theirs. */
export function timeZone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || ''
  } catch {
    return ''
  }
}

export function socketUrl(token: string, lane: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  const tz = timeZone()
  return `${proto}://${window.location.host}${BASE}/ws?lane=${encodeURIComponent(lane)}&token=${encodeURIComponent(token)}`
    + (tz ? `&tz=${encodeURIComponent(tz)}` : '')
}

export const manifestUrl = () => `${BASE}/manifest.webmanifest`

/** The guest token's claims (sub: the visitor, cid: their code) — read for
 *  browser-local keys only; Flight Deck checks the token itself. */
export function tokenClaims(token: string): { sub: string; cid: string } {
  try {
    const part = token.split('.')[1] || ''
    const json = atob(part.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (part.length % 4)) % 4))
    const c = JSON.parse(json) as { sub?: unknown; cid?: unknown }
    return { sub: String(c.sub || ''), cid: String(c.cid || '') }
  } catch {
    return { sub: '', cid: '' }
  }
}

// Apps the agent's owner made for visitors (agent_apps.py): each runs in a
// sandboxed frame; its records go to the app's table on the agent, as the
// visitor's own rows.

export interface PageApp { id: string; name: string; icon: string; description: string; chat: boolean; version: number }

export interface OpenedApp { app: PageApp; url: string; fields: { name: string; type: string }[] }

export interface AppRecord { _id: number; [field: string]: unknown }

export const listApps = (token: string) => call<{ apps: PageApp[] }>('/apps', {}, token)

export const openApp = (token: string, id: string) =>
  call<OpenedApp>(`/apps/${encodeURIComponent(id)}/open`, { method: 'POST' }, token)

export const appRecords = (token: string, id: string, limit: number, offset: number, order: string) =>
  call<{ rows: AppRecord[]; total: number }>(
    `/apps/${encodeURIComponent(id)}/records?limit=${limit}&offset=${offset}&order=${encodeURIComponent(order)}`, {}, token)

export const addAppRecords = (token: string, id: string, rows: unknown[]) =>
  call<{ rows: AppRecord[] }>(`/apps/${encodeURIComponent(id)}/records`, { method: 'POST', body: JSON.stringify({ rows }) }, token)

export const updateAppRecord = (token: string, id: string, rid: number, values: unknown) =>
  call<{ row: AppRecord }>(`/apps/${encodeURIComponent(id)}/records/${rid}`, { method: 'POST', body: JSON.stringify({ values }) }, token)

export const deleteAppRecord = (token: string, id: string, rid: number) =>
  call<{ ok: boolean }>(`/apps/${encodeURIComponent(id)}/records/${rid}/delete`, { method: 'POST' }, token)
