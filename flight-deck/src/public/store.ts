// The public page's state: the page, the visitor's session, and the chat
// with the agent over Flight Deck's guest socket (/fd/public/a/<slug>/ws).
//
// The socket is the member socket (agent_sharing_routes.serve_member_socket):
// the agent's own frames, relayed — welcome, replay_batch/replay_done,
// chat_message, status (… turn_end), thinking, narration, monitor,
// response_stream, next_steps, command_result, owner_message (the agent's
// owner wrote to this visitor), error — plus Flight Deck's
// fd_quota, fd_line, fd_memory, fd_account_needed, fd_pong, fd_auth_ok and fd_close. A visitor sends chat,
// cancel, fd_ping and fd_auth (a renewed guest token) only.
//
// fd_line: when many visitors (of every public agent on the deck) are talking
// at once, a message waits for a place (public_line.py): {state: waiting,
// place} while it does (again each time the place changes), then started, or
// left after Stop. A socket
// that comes back within a minute gets its place back ({back: true, text}).
//
// narration: what the agent says between its steps while it works ("Looking
// up the fee table…"). It never lands in the reply, so the page keeps it: a
// trail above the reply as it's written, then a "N steps" fold on the reply.
// The agent stores each line as a step of the turn; a replay brings them back.
//
// fd_memory: the visitor's notes changed (visitor memory: what every agent
// their code opens keeps in mind about them) — the whole list, and what
// changed when an agent remembered, updated or forgot one.
//
// fd_account_needed: a tool the agent called acts on the visitor's own
// account on another system, which they haven't connected (visitor_accounts):
// {server, title, mode}. The page offers to connect it (a key or a sign-in).
//
// Three conversations (lanes A, B, C), one socket at a time: switching lanes
// reconnects and the agent replays that lane's conversation.

import { create } from 'zustand'
import * as api from './api'
import * as notify from './notify'
import * as voice from './voice'
import { forgetVisit, noteVisit } from './visits'
import type { AgentChoice, FileList, JoinableAgent, Me, PageView, Quota, Session, VisitorNote } from './api'
import {
  activityLine, attachmentLines, cleanDraft, cleanReply, isBackgroundStatus, isIdleStatus,
  appLine, madeByTool, mergeFiles, savedRel, splitSent, toMs, uploadName, type SentFile,
} from './text'

export type Lane = 'A' | 'B' | 'C'
export const LANES: Lane[] = ['A', 'B', 'C']

export type Phase = 'boot' | 'gate' | 'name' | 'pick' | 'welcome' | 'chat' | 'blocked'
export type Conn = 'idle' | 'connecting' | 'open' | 'reconnecting'

export type BlockedKind =
  | 'gone' | 'paused' | 'revoked' | 'expired' | 'off' | 'stopped' | 'restart' | 'capacity' | 'unreachable'

export interface Blocked { kind: BlockedKind; message: string }

export interface Msg {
  id: string
  role: 'user' | 'assistant' | 'system' | 'error' | 'owner'
  text: string
  ts: number
  /** An owner row: who wrote it (the agent's owner, by name). */
  by?: string
  /** A user row the visitor's AI agent sent (over MCP), by the name it gave. */
  agent?: string
  /** A user row one of the page's apps sent (captain.send), by the app's name. */
  app?: string
  files?: SentFile[]
  /** Files the agent made in the turn this reply ends: chips under it (and the pictures as pictures). */
  made?: SentFile[]
  /** What the agent said between its steps in the turn this reply ends
   *  (narration): folded above it. */
  steps?: string[]
  /** An error card's kind: quota (allowance spent), line (the line is full) or other. */
  kind?: 'quota' | 'line'
  /** The reply to the visitor's last message never came, or stopped part
   *  way (a restart stopped the agent): what came of it, with "Ask again". */
  cut?: boolean
  /** The agent wrote first (a check-in): a quick question, or something it
   *  looked into. Not a reply to their last message. */
  checkin?: 'question' | 'finding'
}

export interface Step { label: string; action: string }

/** The visitor's message is waiting for a place: their place in the line
 *  (1 = next). */
export interface LineSpot { place: number }

/** A message that never went (Stop in the line, a full line, a place lost
 *  while away), handed back to the composer. */
export interface Returned { text: string; at: number }

export interface LaneInfo { preview: string; at: number }

/** An agent just remembered (or changed) something about the visitor: shown
 *  under the conversation for a moment, with Undo. */
export interface Remembered { id: string; text: string; by: string; kind: 'added' | 'updated' }

interface State {
  page: PageView | null
  phase: Phase
  blocked: Blocked | null
  /** A message on the code screen (signed out, a code that no longer works). */
  gateNotice: string
  me: Me | null
  quota: Quota | null
  lane: Lane
  lanes: Record<Lane, LaneInfo>
  conn: Conn
  /** The agent was asleep and is starting for this visit. */
  waking: boolean
  messages: Msg[]
  /** The reply as the model writes it (live streaming), cleaned. */
  draft: string
  busy: boolean
  activity: string
  /** What the agent has said between its steps in the turn running now
   *  (narration): shown above the reply as it's written. */
  steps: string[]
  /** Waiting in the line for a place (null when not). */
  line: LineSpot | null
  returned: Returned | null
  nextSteps: Step[]
  /** The transcript is being replayed by the agent (show a skeleton). */
  replaying: boolean
  toast: string
  files: FileList | null
  /** The visitor's own tables (null until loaded). */
  tables: api.VisitorTable[] | null
  /** On the way to another agent's page (its title), after a switch. */
  leaving: string
  /** The code the page just made for a new visitor: shown once, on the
   *  name step, so they can keep it. */
  newCode: string
  /** The visitor's memory (null until loaded) and how many notes it holds. */
  notes: VisitorNote[] | null
  notesMax: number
  remembered: Remembered | null
  /** The visitor's scheduled tasks (null until loaded), how many they may
   *  have, and whether this page lets the agent set them up. */
  tasks: api.VisitorTask[] | null
  tasksMax: number
  tasksAllowed: boolean
  /** The deck is being updated (its notice, update.ts): the chat pauses and
   *  comes back by itself. */
  updating: boolean
  /** The visitor's own accounts on the systems the agent uses (null until
   *  loaded), and whether this deck can keep them. */
  accounts: api.VisitorAccount[] | null
  accountsAvailable: boolean
  /** The agent needed one of them that isn't connected: the chat offers it. */
  accountNeeded: AccountNeeded | null
}

/** fd_account_needed: which account the agent needed; connected once the
 *  visitor has connected it (the card then offers to ask again). */
export interface AccountNeeded { server: string; title: string; mode: 'key' | 'oauth'; connected?: boolean }

export const useStore = create<State>(() => ({
  page: null,
  phase: 'boot',
  blocked: null,
  gateNotice: '',
  me: null,
  quota: null,
  lane: 'A',
  lanes: { A: { preview: '', at: 0 }, B: { preview: '', at: 0 }, C: { preview: '', at: 0 } },
  conn: 'idle',
  waking: false,
  messages: [],
  draft: '',
  busy: false,
  activity: '',
  steps: [],
  line: null,
  returned: null,
  nextSteps: [],
  replaying: false,
  toast: '',
  files: null,
  tables: null,
  leaving: '',
  newCode: '',
  notes: null,
  notesMax: 30,
  remembered: null,
  tasks: null,
  tasksMax: 5,
  tasksAllowed: true,
  updating: false,
  accounts: null,
  accountsAvailable: true,
  accountNeeded: null,
}))

const get = useStore.getState
const set = useStore.setState

// ── Session (the guest token) ──

let token = ''
let tokenExpAt = 0
let renewTimer: ReturnType<typeof setTimeout> | null = null
let renewing: Promise<boolean> | null = null

export function currentToken(): string {
  return token
}

function storageKey(what: string): string {
  const { sub } = api.tokenClaims(token)
  return `pub.${api.SLUG}.${sub || 'anon'}.${what}`
}

function readLocal<T>(what: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(storageKey(what))
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

function writeLocal(what: string, value: unknown): void {
  try { localStorage.setItem(storageKey(what), JSON.stringify(value)) } catch { /* private mode */ }
}

/** *me*, keeping the code the page already knows when Flight Deck sends none
 *  (a deck that can't read codes back: only the sign-in that saw it has it). */
function keepCode(me: Me): Me {
  return me.code ? me : { ...me, code: get().me?.code || '' }
}

function adoptSession(s: Session): void {
  token = s.token
  tokenExpAt = Date.now() + Math.max(60, s.expires_in) * 1000
  set({ me: keepCode(s.me), quota: s.me.quota })
  scheduleRenew()
  if (!api.PREVIEW) noteVisit(api.SLUG)
}

function scheduleRenew(): void {
  if (renewTimer) clearTimeout(renewTimer)
  // Three minutes early; the socket allows thirty seconds' grace after expiry.
  const wait = Math.max(15_000, tokenExpAt - Date.now() - 180_000)
  renewTimer = setTimeout(() => { void renew() }, wait)
}

/** A fresh guest token from the page's session cookie. False when there is
 *  no session any more (the visitor is shown the code screen). */
function renew(): Promise<boolean> {
  if (renewing) return renewing
  renewing = (async () => {
    try {
      const s = await api.refreshSession()
      adoptSession(s)
      sendRaw({ type: 'fd_auth', fd_token: token })
      return true
    } catch (e) {
      const err = e as api.ApiError
      if (err.status === 0 || err.status >= 500 && err.code !== 'paused') {
        // Offline or a hiccup: try again soon, the socket's grace covers it.
        if (renewTimer) clearTimeout(renewTimer)
        renewTimer = setTimeout(() => { void renew() }, 20_000)
        return false
      }
      onRefused(err)
      return false
    } finally {
      renewing = null
    }
  })()
  return renewing
}

/** Flight Deck refused the session or the code: the matching screen. */
function onRefused(err: api.ApiError): void {
  const code = err.code
  if (code === 'gone' || code === 'off') return block('gone', err.message)
  if (code === 'paused') return pausedNow(err.message)
  if (code === 'revoked' || code === 'expired') {
    closeSocket()
    token = ''
    forgetVisit(api.SLUG)
    return block(code, err.message)
  }
  toGate(code === 'signed_out' ? '' : err.message)
}

function block(kind: BlockedKind, message = ''): void {
  closeSocket()
  set({ phase: 'blocked', blocked: { kind, message }, busy: false, draft: '', activity: '', steps: [] })
}

/** Paused while the visitor is here: the screen at once, then the page again
 *  for its owner's own words (they may have written them just now). */
function pausedNow(message = ''): void {
  block('paused', message)
  void api.getPage().then((page) => {
    if (get().blocked?.kind === 'paused') set({ page })
  }).catch(() => {})
}

function toGate(notice = ''): void {
  closeSocket()
  token = ''
  forgetVisit(api.SLUG)
  if (renewTimer) clearTimeout(renewTimer)
  set({ phase: 'gate', gateNotice: notice, blocked: null, messages: [], draft: '', busy: false,
    activity: '', steps: [], me: null, quota: null, files: null, tables: null, newCode: '', notes: null, remembered: null,
    tasks: null, accounts: null, accountNeeded: null })
}

// ── Boot ──

/** The page, then a session from the cookie, or the code screen. A code in
 *  the link (#c=XXXX-XXXX-XXXX) is redeemed at once and taken out of the
 *  address bar. */
export async function boot(): Promise<void> {
  let page: PageView
  try {
    page = await api.getPage()
  } catch (e) {
    const err = e as api.ApiError
    set({ page: null })
    return block(err.code === 'network' ? 'unreachable' : 'gone', err.message)
  }
  set({ page })
  voice.useVoice.setState({ reading: !!page.voice?.on && voice.savedReading(api.SLUG) })
  if (page.status === 'paused') return block('paused')

  const linkCode = readLinkCode()
  if (linkCode) {
    const ok = await enterCode(linkCode, true, true)
    if (ok) return
  }
  if (api.nothingKept()) return toGate()
  try {
    adoptSession(await api.refreshSession())
    afterSignIn(false)
  } catch (e) {
    const err = e as api.ApiError
    if (err.status === 401 || err.code === 'signed_out') return toGate()
    onRefused(err)
  }
}

// A question from a link (#ask=…, a starter on the deck's sign-in page):
// put in the message box once the chat opens, never sent by itself. Read
// before anything else touches the address.
const ASK_HASH = /(?:^#|&)ask=([^&]*)/
const ASK_MAX = 2000
let askText = readAsk()

function readAsk(): string {
  const m = window.location.hash.match(ASK_HASH)
  if (!m) return ''
  const rest = window.location.hash.replace(ASK_HASH, '').replace(/^#&?/, '')
  history.replaceState(null, '', window.location.pathname + window.location.search + (rest ? `#${rest}` : ''))
  let text = m[1]
  try { text = decodeURIComponent(text.replace(/\+/g, ' ')) } catch { /* as it came */ }
  return text.trim().slice(0, ASK_MAX)
}

/** The link's question, for the message box (once: see clearAsk). */
export function peekAsk(): string {
  return askText
}

export function clearAsk(): void {
  askText = ''
}

// A notification's tap opens the chat its reply is in (#lane=B; one already
// open hears it from the service worker instead: openLane).
const LANE_HASH = /(?:^#|&)lane=([ABC])(?=&|$)/
let linkLane = readLinkLane()

function readLinkLane(): Lane | '' {
  const m = window.location.hash.match(LANE_HASH)
  if (!m) return ''
  const rest = window.location.hash.replace(LANE_HASH, '').replace(/^#&?/, '')
  history.replaceState(null, '', window.location.pathname + window.location.search + (rest ? `#${rest}` : ''))
  return m[1] as Lane
}

function readLinkCode(): string {
  const m = window.location.hash.match(/(?:^#|&)c=([^&]+)/)
  if (!m) return ''
  history.replaceState(null, '', window.location.pathname + window.location.search)
  try { return decodeURIComponent(m[1]) } catch { return m[1] }
}

/** Redeem a code. Returns true when the visitor is in. */
export async function enterCode(code: string, remember: boolean, fromLink = false): Promise<boolean> {
  try {
    adoptSession(await api.redeem(code, remember))
  } catch (e) {
    const err = e as api.ApiError
    if (err.code === 'paused' || err.code === 'gone' || err.code === 'off') {
      onRefused(err)
      return true // a screen of its own, not the code field's error
    }
    if (fromLink) {
      toGate(err.code === 'bad_code' ? 'The code in that link doesn’t work here.' : err.message)
      return false
    }
    throw err
  }
  afterSignIn(true)
  return true
}

/** A new visitor, no code: the page makes them one of their own (when its
 *  owner turned that on) and signs them in. The code is shown once, on the
 *  name step. A page that stopped making codes shows the code field. */
export async function startNew(remember: boolean): Promise<void> {
  let s: api.Started
  try {
    s = await api.start(remember)
  } catch (e) {
    const err = e as api.ApiError
    if (err.code === 'paused' || err.code === 'gone' || err.code === 'off') return onRefused(err)
    const page = get().page
    if (err.code === 'no_auto' && page) set({ page: { ...page, auto: false } })
    throw err
  }
  adoptSession(s)
  set({ newCode: s.code })
  afterSignIn(true)
}

/** The other agents the visitor's code opens. */
export function otherAgents(me: Me | null = get().me): AgentChoice[] {
  return (me?.agents || []).filter((a) => !a.current)
}

/** More of the owner's agents the visitor can add (anyone may open them). */
export function moreAgents(me: Me | null = get().me): JoinableAgent[] {
  return me?.more || []
}

/** Another agent to go to: the header's switcher is worth showing. */
export function canSwitch(me: Me | null = get().me): boolean {
  return otherAgents(me).length > 0 || moreAgents(me).length > 0
}

/** In: the name first (once per code), then — just after a code, when it
 *  opens more than one agent — a choice of agent, then a short welcome. A
 *  visitor coming back on a remembered device goes straight to the chat. */
function afterSignIn(fresh: boolean): void {
  const lanes = readLocal<Record<Lane, LaneInfo>>('lanes', get().lanes)
  const lane = linkLane || readLocal<Lane>('lane', 'A')
  if (linkLane) writeLocal('lane', linkLane)
  linkLane = ''
  set({ lanes, lane: LANES.includes(lane) ? lane : 'A', gateNotice: '' })
  if (!get().me?.name) {
    set({ phase: 'name' })
    return
  }
  if (!fresh) return startChat()
  if (otherAgents().length) return set({ phase: 'pick' })
  welcome(1100)
}

function welcome(ms: number): void {
  set({ phase: 'welcome' })
  setTimeout(() => { if (get().phase === 'welcome') startChat() }, ms)
}

export async function saveName(name: string): Promise<void> {
  const me = keepCode(await api.setName(token, name))
  set({ me, quota: me.quota ?? get().quota, newCode: '' })
  if (otherAgents(me).length) set({ phase: 'pick' })
  else welcome(1300)
}

/** The picker: this page's agent, another one the code opens, or one more of
 *  the owner's that anyone may open (added to the code first). Its page signs
 *  them in from the cookie Flight Deck sets for it. */
export async function chooseAgent(slug: string): Promise<void> {
  if (slug === api.SLUG) {
    if (get().phase === 'pick') welcome(1100)
    return
  }
  const mine = otherAgents().find((a) => a.slug === slug)
  const more = mine ? undefined : moreAgents().find((a) => a.slug === slug)
  set({ leaving: (mine || more)?.title || 'the agent' })
  try {
    const go = mine || !more ? api.switchAgent : api.joinAgent
    const { path } = await go(await freshToken(), slug)
    closeSocket()
    window.location.assign(api.inBubble(path))
  } catch (e) {
    set({ leaving: '' })
    flash((e as api.ApiError).message || 'Couldn’t open that one. Try again.')
  }
}

/** The visitor lets (or stops) the agent writing to them first. */
export async function setCheckins(on: boolean): Promise<void> {
  const got = await withToken((t) => api.setCheckins(t, on))
  const me = get().me
  if (me) set({ me: { ...me, checkins: got.on } })
  flash(got.on ? 'Check-ins are on.' : 'Check-ins are off. The agent won’t write to you first.')
}

export async function renameMe(name: string): Promise<void> {
  const me = keepCode(await api.setName(token, name))
  set({ me, quota: me.quota ?? get().quota })
  flash('Saved. New conversations use your new name.')
}

function startChat(): void {
  set({ phase: 'chat', blocked: null })
  loadPending()
  connect()
  syncNotify()
}

export async function forgetDevice(): Promise<void> {
  try { await notifyOff() } catch { /* this device stops anyway */ }
  try { await api.signOut() } catch { /* the cookie goes anyway */ }
  toGate('Signed out on this device.')
}

/** "Delete my data" (C7): everything of theirs on every agent their code
 *  opens, and the code; then the code screen (a page anyone may open offers
 *  a fresh start there). Throws when the deck refused, keeping them here. */
export async function deleteMyData(): Promise<void> {
  try { await notifyOff() } catch { /* the deck forgets this device's notifications anyway */ }
  let t = ''
  try { t = await freshToken() } catch { /* the page's cookie says who they are */ }
  await api.deleteMyData(t)
  toGate('Your data was deleted.')
}

/** "Enter another code" from a blocked screen. */
export async function startOver(): Promise<void> {
  try { await api.signOut() } catch { /* ignore */ }
  toGate()
}

/** "Try again" from a blocked screen: the page again, then the chat. */
export async function retry(): Promise<void> {
  set({ phase: 'boot', blocked: null })
  retries = 0
  await boot()
}

// ── Socket ──

let ws: WebSocket | null = null
let welcomed = false
let retries = 0
let retryTimer: ReturnType<typeof setTimeout> | null = null
let pingTimer: ReturnType<typeof setInterval> | null = null
let lastHeard = 0
let streamDraft = ''
let lastStatus = ''
/** Files a document tool said it made this turn, until the reply takes them. */
let pendingMade: SentFile[] = []
/** Commands (/new) typed while the socket was down: sent on the next welcome. */
let outbox: string[] = []
let localSeq = 0

/** The message the agent hasn't confirmed yet (it echoes each one it takes).
 *  Kept on this device, per page, visitor and lane, so a socket that died
 *  without saying so, a refresh, a sleeping agent or a deck restart doesn't
 *  lose it: after the next reconnect's replay it goes again, unless the
 *  replay shows the agent has it. ``after``: the agent's time of the newest
 *  message of theirs it had when this one was sent. */
interface Pending { content: string; text: string; files: SentFile[]; at: number; after: number }
let pending: Pending | null = null
/** The agent's time of the newest message of the visitor's it has (replay, echo). */
let lastUserStamp = 0
/** Whether the replay since the last welcome held the pending message. */
let replayHas = false
/** The welcome said a turn of this conversation is running: the pending
 *  message waits for its end. */
let turnRunning = false
let waitsForTurn = false
/** The reply being written when the socket went: kept in the chat while it
 *  reconnects. After the replay it stays, marked cut off, if the agent never
 *  finished it (a restart stopped it); a reply still on its way replaces it. */
let cutTurn: Pick<Msg, 'text' | 'steps' | 'made'> | null = null
/** After a deck update: a while in which the agent may still be on its way
 *  back, so a refused or dropped socket waits instead of giving up. */
let updateGraceUntil = 0
const UPDATE_GRACE_MS = 90_000
let ackTimer: ReturnType<typeof setTimeout> | null = null

/** Older than this, a message that never went isn't sent by itself: it goes
 *  back in the box. */
const PENDING_MAX_AGE_MS = 24 * 3600_000
/** Nothing at all back this long after a message: the socket is dead. */
const ACK_WAIT_MS = 10_000

function keepPending(p: Pending | null): void {
  pending = p
  if (!p && ackTimer) { clearTimeout(ackTimer); ackTimer = null }
  if (token) writeLocal(`pending.${get().lane}`, p)
}

function loadPending(): void {
  const p = token ? readLocal<Pending | null>(`pending.${get().lane}`, null) : null
  pending = p && typeof p.content === 'string' && p.content
    ? { ...p, files: Array.isArray(p.files) ? p.files : [], after: Number(p.after) || 0, at: Number(p.at) || Date.now() }
    : null
  cutTurn = null
  lastUserStamp = 0
  replayHas = false
  turnRunning = false
  waitsForTurn = false
}

/** The same message: its words and its files. */
function sameSent(m: Msg, want: { text: string; files: SentFile[] }): boolean {
  const rels = (fs: SentFile[] | undefined) => (fs || []).map((f) => f.rel).join('\n')
  return m.text === want.text && rels(m.files) === rels(want.files)
}

/** The replay has the pending message: a message of the visitor's, the
 *  same, newer than the newest the agent had when it was sent. */
function replayHolds(rows: Msg[], p: Pending): boolean {
  const want = splitSent(p.content)
  const users = rows.filter((r) => r.role === 'user')
  const last = users[users.length - 1]
  return users.some((r) => sameSent(r, want) && (r.ts ? r.ts > p.after : r === last))
}

const MAX_RETRIES = 7
const PING_EVERY_MS = 25_000
const DEAD_AFTER_MS = 60_000
const ANSWER_LABELS = new Set(['conversation', 'user_turn'])

function localId(prefix: string): string {
  localSeq += 1
  return `${prefix}${Date.now().toString(36)}${localSeq}`
}

function sendRaw(frame: Record<string, unknown>): boolean {
  if (!ws || ws.readyState !== WebSocket.OPEN || !welcomed) return false
  ws.send(JSON.stringify(frame))
  return true
}

/** A socket that stopped answering: treated as closed now (a close on a dead
 *  connection can take long to report itself), so the reconnect and the
 *  pending message don't wait for it. */
function dropDead(sock: WebSocket): void {
  if (ws !== sock) return
  ws = null
  welcomed = false
  if (pingTimer) { clearInterval(pingTimer); pingTimer = null }
  sock.onclose = null
  sock.onmessage = null
  try { sock.close() } catch { /* already gone */ }
  onClosed(1006, '')
}

/** A message just went: if nothing at all comes back (not even the deck's
 *  pong), the socket died without saying so. */
function watchAck(): void {
  if (ackTimer) clearTimeout(ackTimer)
  const sock = ws
  const sentAt = Date.now()
  sendRaw({ type: 'fd_ping' })
  ackTimer = setTimeout(() => {
    ackTimer = null
    if (pending && sock && ws === sock && lastHeard < sentAt) dropDead(sock)
  }, ACK_WAIT_MS)
}

function closeSocket(): void {
  if (retryTimer) { clearTimeout(retryTimer); retryTimer = null }
  if (pingTimer) { clearInterval(pingTimer); pingTimer = null }
  const sock = ws
  ws = null
  welcomed = false
  if (sock) {
    sock.onclose = null
    sock.onmessage = null
    try { sock.close(1000) } catch { /* already closed */ }
  }
  set({ conn: 'idle' })
}

function connect(): void {
  if (api.PREVIEW) return
  closeSocket()
  if (!token) return toGate()
  const { page } = get()
  set({
    conn: retries ? 'reconnecting' : 'connecting',
    waking: !retries && page?.status === 'asleep',
    replaying: !get().messages.length,
  })
  const sock = new WebSocket(api.socketUrl(token, get().lane))
  ws = sock
  lastHeard = Date.now()
  sock.onmessage = (ev) => {
    if (ws !== sock) return
    lastHeard = Date.now()
    let data: Record<string, unknown>
    try { data = JSON.parse(String(ev.data)) } catch { return }
    if (data && typeof data === 'object') onFrame(data)
  }
  sock.onclose = (ev) => {
    if (ws !== sock) return
    ws = null
    welcomed = false
    if (pingTimer) { clearInterval(pingTimer); pingTimer = null }
    onClosed(ev.code, ev.reason)
  }
  pingTimer = setInterval(() => {
    if (ws !== sock) return
    if (Date.now() - lastHeard > DEAD_AFTER_MS) {
      try { sock.close() } catch { /* ignore */ }
      return
    }
    if (welcomed) sock.send(JSON.stringify({ type: 'fd_ping' }))
  }, PING_EVERY_MS)
}

/** A deck update is under way, or just ended: the chat waits it out. */
function waitingOutUpdate(): boolean {
  return get().updating || Date.now() < updateGraceUntil
}

/** The deck's update notice says an update is (or isn't any more) under way
 *  (update.ts). When it ends, a socket waiting to reconnect goes now. */
export function setUpdating(on: boolean): void {
  if (get().updating === on) return
  set({ updating: on })
  if (on) return
  updateGraceUntil = Date.now() + UPDATE_GRACE_MS
  if (get().phase === 'chat' && !ws && retryTimer) {
    clearTimeout(retryTimer)
    retryTimer = null
    retries = 1
    connect()
  }
}

function scheduleReconnect(): void {
  const updating = waitingOutUpdate()
  if (retries >= MAX_RETRIES && !updating) return block('unreachable')
  const delay = updating ? 3000 : Math.min(15_000, 800 * 2 ** retries)
  retries += 1
  set({ conn: 'reconnecting' })
  if (retryTimer) clearTimeout(retryTimer)
  retryTimer = setTimeout(() => {
    retryTimer = null
    if (get().phase === 'chat') connect()
  }, delay)
}

function onClosed(code: number, reason: string): void {
  // In the line: the place is kept for a minute; the socket's return says.
  awayText = get().line ? queuedText : ''
  keepCutReply()
  turnOver()
  if (ackTimer) { clearTimeout(ackTimer); ackTimer = null }
  // Not taken yet: it goes once the agent is back (flushPending).
  if (pending) set({ busy: true, activity: 'Reconnecting… your message goes out then' })
  switch (code) {
    case 4001:
      // The token or the session: renew, else the code screen. Offline, the
      // socket keeps trying with backoff (each try renews again).
      void renew().then((ok) => {
        if (get().phase !== 'chat') return
        if (ok) connect()
        else if (token) scheduleReconnect()
      })
      return
    // The socket's reason is written for the deck's members: each screen
    // has its own words for a visitor.
    case 4403:
      closeSocket()
      token = ''
      return block(/expired/i.test(reason) ? 'expired' : 'revoked')
    case 4404: return block('gone')
    case 4423: return pausedNow()
    case 4503: return block('off')
    // Stopped for a deck update: it comes back by itself.
    case 4409: return waitingOutUpdate() ? scheduleReconnect() : block('stopped')
    case 4426: return block('restart')
    case 4429: return block('capacity')
    case 4400: return block('gone')
    default:
      scheduleReconnect()
  }
}

/** The visitor came back to the tab: a dead socket reconnects now, a token
 *  close to expiry is renewed. */
export function onVisible(): void {
  if (get().phase !== 'chat') return
  if (token && tokenExpAt - Date.now() < 240_000) void renew()
  if (!ws && !retryTimer) { retries = 0; connect() }
  else if (ws && Date.now() - lastHeard > DEAD_AFTER_MS) { try { ws.close() } catch { /* ignore */ } }
}

// ── Frames ──

type Data = Record<string, unknown>

function str(v: unknown): string {
  return typeof v === 'string' ? v : v == null ? '' : String(v)
}

function turnOver(): void {
  streamDraft = ''
  lastStatus = ''
  const steps = get().steps
  set({ busy: false, draft: '', activity: '', line: null, steps: [] })
  const made = pendingMade
  pendingMade = []
  attachMade(made)
  attachSteps(steps)
}

/** The socket went while a reply was being written: what came of it (the
 *  words so far, its steps and files) stays in the chat. */
function keepCutReply(): void {
  if (!get().busy || pending || get().line) return
  const text = get().draft
  const steps = get().steps
  const made = pendingMade
  cutTurn = { text, steps, made }
  if (!text && !steps.length && !made.length) return
  pendingMade = []
  set({ steps: [] })
  appendMsg({
    id: localId('c'), role: 'assistant', text, ts: Date.now(),
    ...(steps.length ? { steps } : {}), ...(made.length ? { made } : {}),
  })
}

/** After a replay: the visitor's last message has no reply and nothing is
 *  running (a restart stopped the agent, or the turn failed without one).
 *  Say so under it, with what was written of the reply before it stopped
 *  and "Ask again". A reply still on its way comes live instead. */
function markUnanswered(): void {
  const cut = cutTurn
  cutTurn = null
  if (turnRunning || pending || get().line) return
  const msgs = get().messages
  let at = msgs.length - 1
  // The turn's own rows (its steps, its files) carry no reply; the owner's
  // messages and the agent's check-ins aren't one either.
  const aside = (m: Msg) => m.role === 'owner' || !!m.checkin
  while (at >= 0 && ((msgs[at].role === 'assistant' && !msgs[at].text) || aside(msgs[at]))) at--
  if (at < 0 || msgs[at].role !== 'user') return
  const tail = msgs.slice(at + 1)
  const owners = tail.filter(aside)
  const steps = [...tail.flatMap((m) => m.steps || []), ...(cut?.steps || [])]
  const made = mergeFiles(tail.flatMap((m) => m.made || []), cut?.made || [])
  set({
    messages: [...msgs.slice(0, at + 1), {
      id: localId('c'), role: 'assistant', text: cut?.text || '', ts: Date.now(), cut: true,
      ...(steps.length ? { steps: dedupeSteps(steps) } : {}), ...(made.length ? { made } : {}),
    }, ...owners],
  })
}

function dedupeSteps(steps: string[]): string[] {
  const out: string[] = []
  for (const s of steps) if (!out.some((o) => sameStep(o, s))) out.push(s)
  return out.slice(-MAX_STEPS)
}

/** The turn's steps with no reply to carry them (stopped, or it failed):
 *  onto this turn's reply if it came, else on a row of their own, open. */
function attachSteps(steps: string[]): void {
  if (!steps.length) return
  const msgs = get().messages
  let at = msgs.length - 1
  while (at >= 0 && msgs[at].role !== 'assistant' && msgs[at].role !== 'user') at--
  if (at >= 0 && msgs[at].role === 'assistant') {
    const next = [...msgs]
    next[at] = { ...msgs[at], steps: [...(msgs[at].steps || []), ...steps].slice(-MAX_STEPS) }
    set({ messages: next })
  } else {
    appendMsg({ id: localId('a'), role: 'assistant', text: '', steps, ts: Date.now() })
  }
}

const MAX_STEPS = 40

function sameStep(a: string, b: string): boolean {
  return a.replace(/\s+/g, ' ').trim() === b.replace(/\s+/g, ' ').trim()
}

/** A step already in the reply's own words (an older conversation, from
 *  before the agent kept its steps out of the reply) isn't shown twice. */
function notInReply(steps: string[], reply: string): string[] {
  const flat = reply.replace(/\s+/g, ' ')
  return steps.filter((s) => !flat.includes(s.replace(/\s+/g, ' ').trim()))
}

/** A line the agent says between its steps (narration): part of the turn,
 *  shown above the reply as it's written and kept with it after. Jev's
 *  decisions (source jev) are the owner's machinery, not the visitor's. */
function onNarration(d: Data): void {
  if (d.replay || d.source === 'jev' || !get().busy) return
  const text = cleanReply(d.text)
  if (!text) return
  // What streamed just before was this line: a step now, not the reply.
  streamDraft = ''
  const steps = get().steps
  if (steps.length && sameStep(steps[steps.length - 1], text)) return
  set({ steps: [...steps, text].slice(-MAX_STEPS), draft: '' })
}

/** Files the agent made, under its reply to the visitor's last message — on
 *  a row of their own when that turn has no reply. */
function attachMade(files: SentFile[]): void {
  if (!files.length) return
  const msgs = get().messages
  let at = msgs.length - 1
  while (at >= 0 && msgs[at].role !== 'assistant' && msgs[at].role !== 'user') at--
  if (at >= 0 && msgs[at].role === 'assistant') {
    const next = [...msgs]
    next[at] = { ...msgs[at], made: mergeFiles(msgs[at].made || [], files) }
    set({ messages: next })
  } else {
    appendMsg({ id: localId('a'), role: 'assistant', text: '', made: files, ts: Date.now() })
  }
}

/** A file card the agent sent (role file / image / html_file): a path on
 *  the agent, shown as a chip when it is below saved/. */
function cardFile(d: Data): SentFile | null {
  const rel = savedRel(str(d.content))
  return rel ? { name: str(d.name) || uploadName(rel), rel } : null
}

// ── The line (fd_line) ──

/** What the waiting message said (its chat content), to show it again after
 *  a reconnect's replay: it isn't in the conversation until it starts. */
let queuedText = ''
/** The last message sent, for queuedText when the line answers it. */
let lastSent = ''
/** The socket closed while we were in the line: the message, until the
 *  socket's return says whether the place was kept. */
let awayText = ''

export function placeText(place: number): string {
  if (place <= 1) return 'You’re next in line'
  const tens = place % 100
  const suffix = tens >= 11 && tens <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' } as Record<number, string>)[place % 10] || 'th'
  return `You’re ${place}${suffix} in line`
}

function handBack(text: string, note: string): void {
  // The message never reached the agent: off the conversation, into the box.
  const sent = splitSent(text)
  const msgs = get().messages
  const last = msgs[msgs.length - 1]
  if (last && last.role === 'user' && last.text === sent.text) set({ messages: msgs.slice(0, -1) })
  if (sent.text) set({ returned: { text: sent.text, at: Date.now() } })
  if (note) flash(note)
}

/** The waiting message, shown as the last of the conversation (a replay
 *  doesn't have it). */
function showQueued(): void {
  if (!queuedText) return
  const sent = splitSent(queuedText)
  const msgs = get().messages
  const last = [...msgs].reverse().find((m) => m.role === 'user')
  if (last && last.text === sent.text && msgs[msgs.length - 1] === last) return
  appendMsg({ id: localId('u'), role: 'user', text: sent.text, files: sent.files, ts: Date.now() })
}

function onLine(d: Data): void {
  const state = str(d.state)
  if (state === 'waiting') {
    const place = Math.max(1, Math.floor(Number(d.place)) || 1)
    if (d.back === true) {
      awayText = ''
      if (str(d.text)) queuedText = str(d.text)
      showQueued()
    } else if (!get().line) {
      queuedText = lastSent
    }
    set({ line: { place }, busy: true, activity: placeText(place) })
    return
  }
  if (state === 'started') {
    queuedText = ''
    set({ line: null, busy: true, activity: 'Thinking…' })
    return
  }
  if (state === 'left') {
    const text = queuedText
    queuedText = ''
    set({ line: null })
    handBack(text, 'You left the line. Your message is back in the box.')
  }
}

function appendMsg(m: Msg): void {
  set({ messages: [...get().messages, m] })
}

function rememberLane(preview: string): void {
  const lane = get().lane
  const lanes = { ...get().lanes, [lane]: { preview: preview.slice(0, 90), at: Date.now() } }
  set({ lanes })
  writeLocal('lanes', lanes)
}

function replayRow(o: Data): Msg | null {
  const role = o.role
  const origin = str(o.origin)
  const ts = toMs(o.timestamp)
  const owner = ownerRow(o)
  if (owner) return owner
  const checkin = checkinRow(o)
  if (checkin) return checkin
  if (role === 'assistant') {
    if (origin === 'rejected' || o.step) return null
    const text = cleanReply(o.content)
    return text ? { id: localId('r'), role: 'assistant', text, ts } : null
  }
  if (role !== 'user') return null
  if (origin && origin !== 'human') return null // the agent's own machinery
  const sent = splitSent(o.content)
  if (!sent.text && !sent.files.length) return null
  const agent = agentOf(o)
  return { id: localId('r'), role: 'user', text: sent.text, files: sent.files, ts,
           ...(agent ? { agent } : {}), ...(sent.app ? { app: sent.app } : {}) }
}

/** The name of the visitor's AI agent that sent a user message ('' when they typed it). */
function agentOf(o: Data): string {
  const via = o.via_agent && typeof o.via_agent === 'object' ? (o.via_agent as Data) : null
  return via ? str(via.name).trim() || 'AI agent' : ''
}

/** The agent's owner wrote to this visitor (the console's Owner chat): a
 *  row of its own, marked as theirs — never the agent's reply. */
function ownerRow(o: Data): Msg | null {
  const note = o.owner_note && typeof o.owner_note === 'object' ? (o.owner_note as Data) : null
  if (o.type !== 'owner_message' && !note) return null
  const text = str(o.content).trim()
  if (!text) return null
  const id = str(o.id)
  return { id: id ? `o-${id}` : localId('o'), role: 'owner', text, ts: toMs(o.timestamp) || Date.now(), by: str(note ? note.name : o.name) }
}

/** The agent wrote to the visitor first (a check-in: Flight Deck's
 *  public_checkins): its own row, labelled — never the reply to a message. */
function checkinRow(o: Data): Msg | null {
  const mark = o.checkin && typeof o.checkin === 'object' ? (o.checkin as Data) : null
  if (!mark || o.role !== 'assistant') return null
  const text = cleanReply(o.content)
  if (!text) return null
  const id = str(o.id)
  return { id: id ? `k-${id}` : localId('k'), role: 'assistant', text, ts: toMs(o.timestamp) || Date.now(),
           checkin: str(mark.kind) === 'finding' ? 'finding' : 'question' }
}

function onCheckin(d: Data): void {
  const row = checkinRow(d)
  if (!row || get().messages.some((m) => m.id === row.id)) return
  // Kept between turns (the agent waits for a reply to end): it never
  // touches a turn's steps, files or busy state.
  appendMsg(row)
}

function onOwnerMessage(d: Data): void {
  const row = ownerRow(d)
  if (!row || get().messages.some((m) => m.id === row.id)) return
  // Never mid-turn: the agent waits for its reply to end before it keeps one.
  appendMsg(row)
}

function onFrame(d: Data): void {
  switch (d.type) {
    case 'welcome': return onWelcome(d)
    case 'replay_batch': return onReplay(d)
    case 'replay_done': {
      set({ replaying: false })
      markUnanswered()
      if (awayText) {
        // Away for longer than the line keeps a place: the message never went.
        const text = awayText
        awayText = ''
        queuedText = ''
        if (pending) flash('Your place in line ran out while you were away. Sending your message again.')
        else handBack(text, 'Your place in line ran out while you were away. Your message is back in the box.')
      }
      flushOutbox()
      flushPending()
      return
    }
    case 'chat_message': return onChatMessage(d)
    case 'owner_message': return onOwnerMessage(d)
    case 'status': return onStatus(d)
    case 'thinking': {
      const line = activityLine(str(d.text), str(d.tool))
      if (line && get().busy) set({ activity: line })
      return
    }
    case 'monitor': {
      if (d.replay) return
      pendingMade = mergeFiles(pendingMade, madeByTool(str(d.tool_name), str(d.output)))
      if (!get().busy) return
      const line = activityLine('', str(d.tool_name))
      if (line) set({ activity: line })
      return
    }
    case 'narration': return onNarration(d)
    case 'response_stream': {
      if (!ANSWER_LABELS.has(str(d.label) || 'conversation')) return
      streamDraft += str(d.text)
      set({ draft: cleanDraft(streamDraft), busy: true, activity: 'Writing…' })
      return
    }
    case 'next_steps': return onNextSteps(d)
    case 'command_result': return onCommandResult(d)
    case 'fd_line': return onLine(d)
    case 'fd_quota': {
      const q = d.quota as Quota | undefined
      if (q && typeof q === 'object') set({ quota: q })
      return
    }
    case 'fd_memory': return onMemory(d)
    case 'fd_account_needed': return onAccountNeeded(d)
    case 'fd_speech': return voice.play(Number(d.id) || 0, str(d.pcm), Number(d.rate) || 24000)
    case 'fd_speech_end': return
    case 'fd_speech_error': return onSpeechError(d)
    case 'error': return onError(d)
    case 'session_info': return onSessionInfo(d)
    default:
      return
  }
}

const sessionIds: Partial<Record<Lane, string>> = {}

/** Report this agent to the deck's admins (C6). ``withChat``: a copy of the
 *  conversation on screen goes with it (the server copies only theirs). */
export async function reportAgent(reason: string, withChat: boolean): Promise<{ conversation: boolean }> {
  const lane = get().lane
  return api.reportAgent(await freshToken(), {
    reason, conversation: withChat, session_id: withChat ? sessionIds[lane] || '' : '', lane: withChat ? lane : '',
  })
}

function onWelcome(d: Data): void {
  welcomed = true
  retries = 0
  presenceChanged()
  // Reading aloud is the socket's: asked for again on each one.
  voice.newSocket()
  if (voice.useVoice.getState().reading && get().page?.voice?.on) sendRaw({ type: 'fd_voice', read: true })
  const s = d.session && typeof d.session === 'object' ? (d.session as Data) : {}
  const id = str(s.id)
  const lane = get().lane
  if (id && sessionIds[lane] && sessionIds[lane] !== id) set({ messages: [] })
  if (id) sessionIds[lane] = id
  const empty = Number(s.message_count) === 0
  set({ conn: 'open', waking: false, replaying: !empty })
  if (empty) {
    set({ messages: [] })
    cutTurn = null
  }
  turnRunning = d.busy === true
  replayHas = false
  waitsForTurn = false // decided again after this replay
  if (turnRunning) set({ busy: true, activity: 'Working…' })
  else if (pending) set({ busy: true, activity: 'Sending…' })
}

function onReplay(d: Data): void {
  const items = Array.isArray(d.messages) ? (d.messages as unknown[]) : []
  const rows: Msg[] = []
  let made: SentFile[] = []
  // A turn's steps (narration the agent stored with its tool calls), for the
  // reply that ends the turn.
  let steps: string[] = []
  const stepsRow = (): void => {
    if (steps.length) rows.push({ id: localId('r'), role: 'assistant', text: '', steps, ts: rows[rows.length - 1]?.ts || 0 })
    steps = []
  }
  for (const it of items) {
    if (!it || typeof it !== 'object') continue
    const o = it as Data
    if (o.type === 'monitor') {
      made = mergeFiles(made, madeByTool(str(o.tool_name), str(o.output)))
      continue
    }
    if (o.type !== 'chat_message') continue
    if (o.role === 'assistant' && o.step && str(o.origin) !== 'rejected') {
      const text = cleanReply(o.content)
      if (text && !(steps.length && sameStep(steps[steps.length - 1], text))) steps = [...steps, text].slice(-MAX_STEPS)
      continue
    }
    const row = replayRow(o)
    if (!row) continue
    if (row.role === 'user') {
      stepsRow() // a turn that ended without a reply
      made = []
    } else if (row.role === 'assistant') {
      if (made.length) { row.made = made; made = [] }
      const own = notInReply(steps, row.text)
      if (own.length) row.steps = own
      steps = []
    }
    rows.push(row)
  }
  pendingMade = []
  if (made.length) {
    const last = rows.length - 1
    if (last >= 0 && rows[last].role === 'assistant') rows[last] = { ...rows[last], made: mergeFiles(rows[last].made || [], made) }
  }
  // Steps after the last reply: the turn running now (live from here), or
  // one that ended without a reply.
  const live = get().busy && steps.length ? steps : []
  if (!live.length) stepsRow()
  set({ messages: rows.slice(-400), replaying: false, steps: live })
  lastUserStamp = rows.reduce((n, r) => (r.role === 'user' && r.ts > n ? r.ts : n), 0)
  replayHas = !!pending && replayHolds(rows, pending)
  if (get().line) showQueued() // still waiting: not in the conversation yet
  const lastUser = [...rows].reverse().find((m) => m.role === 'user')
  if (lastUser && !get().lanes[get().lane].preview) rememberLane(lastUser.text)
}

function onChatMessage(d: Data): void {
  if (d.replay) {
    const row = replayRow(d)
    if (row) appendMsg(row)
    return
  }
  if (d.role === 'file' || d.role === 'image' || d.role === 'html_file') {
    // During a turn the file goes under its reply, as its tool's own line
    // does (a row of its own here, before the reply, showed it twice).
    const file = cardFile(d)
    if (file && get().busy) pendingMade = mergeFiles(pendingMade, [file])
    else if (file) attachMade([file])
    return
  }
  if (d.role === 'user') return onEcho(d) // our own message, taken: already shown
  if (d.role !== 'assistant') return
  if (d.checkin && typeof d.checkin === 'object') return onCheckin(d)
  const sideline = !!d.automation_lane || d.notification === true || d.proactive === true
  const text = cleanReply(d.content)
  streamDraft = ''
  set({ draft: '' })
  if (!sideline && get().busy) set({ activity: 'Finishing…' })
  if (!text) return
  const made = sideline ? [] : pendingMade
  if (!sideline) pendingMade = []
  const steps = sideline ? [] : get().steps
  if (steps.length) set({ steps: [] })
  appendMsg({
    id: localId('a'), role: 'assistant', text, ts: toMs(d.timestamp),
    ...(made.length ? { made } : {}), ...(steps.length ? { steps } : {}),
  })
}

/** The agent took the visitor's message (it echoes each one). */
function onEcho(d: Data): void {
  const ts = toMs(d.timestamp)
  if (ts > lastUserStamp) lastUserStamp = ts
  if (pending && str(d.content).trim() === pending.content.trim()) { keepPending(null); return }
  // Their AI agent sent it (over MCP), while this page is open on the chat:
  // its own row, and the agent's work on it follows here too.
  const agent = agentOf(d)
  if (agent) {
    const sent = splitSent(d.content)
    appendMsg({ id: localId('u'), role: 'user', text: sent.text, files: sent.files, ts: ts || Date.now(), agent })
    set({ busy: true, activity: 'Thinking…' })
    if (sent.text) rememberLane(sent.text)
    return
  }
  // A scheduled task of theirs, said by Flight Deck while they're here: it
  // shows as its own row, and the agent's work on it follows.
  const text = str(d.content)
  if (scheduledTask(text)) {
    appendMsg({ id: localId('u'), role: 'user', text, ts: ts || Date.now() })
    set({ busy: true, activity: 'Thinking…' })
    refreshTasks()
  }
}

/** After a reconnect's replay: the message the agent didn't take goes again,
 *  back in the conversation where it was; one it has is done. */
function flushPending(afterTurn = false): void {
  const p = pending
  const has = replayHas
  replayHas = false
  if (!p) return
  if (get().line) return // Flight Deck holds it in the line
  if (has) {
    // The agent took it before the socket went: its reply is in the replay,
    // or on its way when a turn is running.
    keepPending(null)
    if (!turnRunning) set({ busy: false, activity: '' })
    return
  }
  if (Date.now() - p.at > PENDING_MAX_AGE_MS) {
    keepPending(null)
    handBack(p.content, 'A message from earlier didn’t go. It’s back in the box.')
    turnOver()
    return
  }
  if (turnRunning && !afterTurn) { waitsForTurn = true; return } // after the reply being written
  waitsForTurn = false
  const msgs = get().messages
  const last = msgs[msgs.length - 1]
  const resent = splitSent(p.content)
  if (!(last && last.role === 'user' && sameSent(last, resent))) {
    appendMsg({ id: localId('u'), role: 'user', text: p.text, files: p.files, ts: p.at,
                ...(resent.app ? { app: resent.app } : {}) })
  }
  lastSent = p.content
  set({ busy: true, activity: 'Thinking…' })
  if (sendRaw({ type: 'chat', content: p.content })) watchAck()
}

function onStatus(d: Data): void {
  const raw = str(d.text || d.status).trim()
  if (d.turn_end || isIdleStatus(raw)) {
    if (d.turn_end) refreshTasks()
    if (isIdleStatus(raw) || d.turn_end) turnOver()
    turnRunning = false
    if (waitsForTurn) flushPending(true)
    return
  }
  if (!raw || isBackgroundStatus(raw)) return
  if (!get().busy && /^Calling LLM\b[^·]*·/i.test(raw)) return // background work
  // A new model call: what streamed before (a preamble to a tool) is done.
  if (/^Calling LLM/i.test(raw) && lastStatus && !/^⚡/.test(raw)) {
    streamDraft = ''
    set({ draft: '' })
  }
  lastStatus = raw
  set({ busy: true, activity: activityLine(raw) || get().activity || 'Thinking…' })
}

function onNextSteps(d: Data): void {
  const opts = Array.isArray(d.options) ? (d.options as unknown[]) : []
  const steps: Step[] = []
  for (const o of opts) {
    if (!o || typeof o !== 'object') continue
    const label = str((o as Data).label).trim()
    const action = str((o as Data).action).trim() || label
    if (label && action && steps.length < 4) steps.push({ label, action })
  }
  set({ nextSteps: steps })
}

function onCommandResult(d: Data): void {
  const command = str(d.command).trim()
  const content = str(d.content).trim()
  if (/^\/(?:new|clear)\b/i.test(command) || /New session created/i.test(content)) {
    set({ messages: [], nextSteps: [] })
    const lane = get().lane
    delete sessionIds[lane]
    rememberLane('')
  } else if (content && !/^\/(?:stop|cancel)\b/i.test(command)) {
    appendMsg({ id: localId('s'), role: 'system', text: content.slice(0, 2000), ts: Date.now() })
  }
  turnOver()
}

function onSessionInfo(d: Data): void {
  const id = str(d.id)
  const lane = get().lane
  if (!id) return
  const prev = sessionIds[lane]
  sessionIds[lane] = id
  if (prev && prev !== id) set({ messages: [], nextSteps: [] })
}

function onError(d: Data): void {
  const code = str(d.code)
  const message = str(d.message || d.text || d.error).trim()
  // Refused before the agent took it: never sent again by itself.
  const refused = pending
  if (refused) keepPending(null)
  if (code === 'quota_exceeded') {
    const q = d.quota as Quota | undefined
    if (q && typeof q === 'object') set({ quota: q })
    // The refused message comes back to the composer.
    const msgs = get().messages
    const last = msgs[msgs.length - 1]
    if (last && last.role === 'user') set({ messages: msgs.slice(0, -1) })
    pendingDraft = last && last.role === 'user' ? last.text : ''
    appendMsg({ id: localId('e'), role: 'error', kind: 'quota', text: message, ts: Date.now() })
    turnOver()
    return
  }
  if (code === 'busy') {
    if (refused) handBack(refused.content, 'One moment — the agent is still answering. Your message is back in the box.')
    else flash('One moment — the agent is still answering.')
    return
  }
  if (code === 'line_full') {
    const msgs = get().messages
    const last = msgs[msgs.length - 1]
    if (last && last.role === 'user') handBack(lastSent, '')
    appendMsg({ id: localId('e'), role: 'error', kind: 'line', text: message, ts: Date.now() })
    turnOver()
    return
  }
  if (code === 'not_allowed') {
    flash('That isn’t available here.')
    return
  }
  if (!welcomed) return
  appendMsg({ id: localId('e'), role: 'error', text: message || 'Something went wrong.', ts: Date.now() })
  turnOver()
}

/** The text of a message refused for the allowance, for the composer. */
let pendingDraft = ''

export function takePendingDraft(): string {
  const t = pendingDraft
  pendingDraft = ''
  return t
}

// ── Actions ──

export function send(text: string, files: SentFile[] = [], app = ''): boolean {
  if (api.PREVIEW) {
    flash(api.PREVIEW_MESSAGE)
    return false
  }
  const body = text.trim()
  if (!body && !files.length) return false
  if (get().busy) return false
  if (voice.useVoice.getState().reading) {
    // A tap: the sound may start; the last answer still playing stops.
    voice.unlock()
    voice.silence()
    sendRaw({ type: 'fd_voice', stop: true })
  }
  const content = [body, files.length ? attachmentLines(files) : '', app ? appLine(app) : '']
    .filter(Boolean).join('\n\n')
  lastSent = content
  if (get().accountNeeded?.connected) set({ accountNeeded: null })
  appendMsg({ id: localId('u'), role: 'user', text: body, files, ts: Date.now(), ...(app ? { app } : {}) })
  set({ busy: true, activity: 'Thinking…', nextSteps: [], draft: '' })
  pendingMade = []
  streamDraft = ''
  lastStatus = ''
  rememberLane(body || files.map((f) => f.name).join(', '))
  keepPending({ content, text: body, files, at: Date.now(), after: lastUserStamp })
  if (sendRaw({ type: 'chat', content })) {
    watchAck()
  } else {
    set({ activity: 'Sending…' })
    if (!ws) { retries = 0; connect() }
  }
  return true
}

function flushOutbox(): void {
  const waiting = outbox
  outbox = []
  for (const content of waiting) sendRaw({ type: 'chat', content })
}

/** "Ask again" under a reply that never came, or was cut off: the
 *  visitor's message before it goes again. */
export function askAgain(id: string): void {
  const msgs = get().messages
  const at = msgs.findIndex((m) => m.id === id)
  let u = at - 1
  while (u >= 0 && msgs[u].role !== 'user') u--
  if (at < 0 || u < 0) return
  if (get().busy) return flash('One moment — the agent is still answering.')
  const asked = msgs[u]
  set({ messages: msgs.filter((m) => m.id !== id) })
  if (!send(asked.text, asked.files || [])) set({ messages: msgs })
}

export function stop(): void {
  const p = pending
  keepPending(null)
  waitsForTurn = false
  if (voice.useVoice.getState().speaking) {
    voice.silence()
    sendRaw({ type: 'fd_voice', stop: true })
  }
  if (!sendRaw({ type: 'cancel' })) {
    // Not connected: nothing running to stop; a message that never went
    // goes back in the box.
    if (p) handBack(p.content, '')
    turnOver()
    return
  }
  set({ activity: 'Stopping…' })
}

export function newChat(): void {
  if (get().busy) stop()
  keepPending(null)
  lastUserStamp = 0
  set({ messages: [], nextSteps: [], draft: '', steps: [] })
  if (!sendRaw({ type: 'chat', content: '/new' })) outbox.push('/new')
  rememberLane('')
}

/** A notification's tap, on a page already open: its chat. */
export function openLane(lane: string): void {
  if (get().phase === 'chat' && LANES.includes(lane as Lane)) switchLane(lane as Lane)
}

export function switchLane(lane: Lane): void {
  if (lane === get().lane) return
  outbox = []
  // A message waiting in the line keeps its place on its own lane for a
  // minute (the socket's return there takes it back).
  queuedText = ''
  awayText = ''
  set({ lane, messages: [], nextSteps: [], draft: '', busy: false, activity: '', steps: [], line: null })
  writeLocal('lane', lane)
  loadPending() // that lane's own, kept while it was away
  retries = 0
  connect()
}

export async function loadFiles(): Promise<void> {
  try {
    set({ files: await api.listFiles(token) })
  } catch (e) {
    const err = e as api.ApiError
    if (err.status === 401) { await renew(); return }
    set({ files: { files: [], truncated: false, upload: { max_bytes: 0, extensions: [] } } })
  }
}

export async function loadTables(): Promise<void> {
  try {
    set({ tables: (await api.listTables(token)).tables })
  } catch (e) {
    const err = e as api.ApiError
    if (err.status === 401) { await renew(); return }
    set({ tables: [] })
  }
}

// ── The visitor's memory ──

let rememberedTimer: ReturnType<typeof setTimeout> | null = null

function cleanNotes(raw: unknown): VisitorNote[] {
  if (!Array.isArray(raw)) return []
  return raw.filter((n): n is VisitorNote => !!n && typeof n === 'object'
    && typeof (n as VisitorNote).id === 'string' && typeof (n as VisitorNote).text === 'string')
}

function adoptNotes(list: api.NoteList): void {
  set({ notes: cleanNotes(list.notes), notesMax: Number(list.max) || get().notesMax })
}

function onMemory(d: Data): void {
  set({ notes: cleanNotes(d.notes) })
  const c = d.change as Data | undefined
  if (!c || typeof c !== 'object') return
  const kind = str(c.kind)
  const text = str(c.text)
  const by = str(c.by) || 'The agent'
  if (kind === 'added' || kind === 'updated') {
    if (rememberedTimer) clearTimeout(rememberedTimer)
    set({ remembered: { id: str(c.id), text, by, kind } })
    rememberedTimer = setTimeout(() => set({ remembered: null }), 9000)
  } else if (kind === 'forgot') {
    flash(`${by} forgot “${text.length > 60 ? `${text.slice(0, 57)}…` : text}”`)
  }
}

export function dismissRemembered(): void {
  if (rememberedTimer) clearTimeout(rememberedTimer)
  set({ remembered: null })
}

async function withNotes(run: (t: string) => Promise<api.NoteList>): Promise<void> {
  try {
    adoptNotes(await run(await freshToken()))
  } catch (e) {
    const err = e as api.ApiError
    if (err.status === 401 && await renew()) {
      adoptNotes(await run(token))
      return
    }
    throw err
  }
}

// ── Scheduled tasks (public_schedules.py) ──

/** The first line of a scheduled task's message, as Flight Deck says it in
 *  the chat (public_schedules.MARK): the page shows it as the task. */
export const TASK_MARK = '⏰ Scheduled task: '

/** A scheduled task's message, split: its name and what it asks. */
export function scheduledTask(text: string): { name: string; prompt: string } | null {
  if (!text.startsWith(TASK_MARK)) return null
  const rest = text.slice(TASK_MARK.length)
  const cut = rest.indexOf('\n\n')
  return cut < 0 ? { name: rest.trim(), prompt: '' } : { name: rest.slice(0, cut).trim(), prompt: rest.slice(cut + 2).trim() }
}

function adoptTasks(list: api.TaskList): void {
  set({ tasks: list.tasks, tasksMax: list.max, tasksAllowed: list.allowed })
}

async function withTasks(run: (t: string) => Promise<api.TaskList>): Promise<void> {
  try {
    adoptTasks(await run(await freshToken()))
  } catch (e) {
    const err = e as api.ApiError
    if (err.status === 401 && await renew()) {
      adoptTasks(await run(token))
      return
    }
    throw err
  }
}

export async function loadTasks(): Promise<void> {
  try {
    await withTasks(api.listTasks)
  } catch {
    if (get().tasks === null) set({ tasks: [] })
  }
}

/** Once loaded, the list follows each turn (the agent may have set one up). */
function refreshTasks(): void {
  if (get().tasks !== null) void loadTasks()
}

export const pauseTask = (id: string) => withTasks((t) => api.taskAction(t, id, 'pause'))
export const resumeTask = (id: string) => withTasks((t) => api.taskAction(t, id, 'resume'))
export const runTask = (id: string) => withTasks((t) => api.taskAction(t, id, 'run'))
export const deleteTask = (id: string) => withTasks((t) => api.deleteTask(t, id))

export async function loadNotes(): Promise<void> {
  try {
    await withNotes(api.listNotes)
  } catch {
    if (get().notes === null) set({ notes: [] })
  }
}

export const rememberNote = (text: string) => withNotes((t) => api.addNote(t, text))
export const editNote = (id: string, text: string) => withNotes((t) => api.updateNote(t, id, text))
export const forgetNote = (id: string) => withNotes((t) => api.deleteNote(t, id))
export const forgetAllNotes = () => withNotes(api.clearNotes)

/** Undo what an agent just remembered: the note goes. */
export async function undoRemembered(): Promise<void> {
  const r = get().remembered
  dismissRemembered()
  if (!r?.id) return
  try {
    await forgetNote(r.id)
    flash('Forgotten.')
  } catch (e) {
    flash((e as api.ApiError).message || 'Couldn’t undo that.')
  }
}

// ── The visitor's own accounts (visitor_accounts.py, plan §5.15) ──

function adoptAccounts(list: api.AccountList): void {
  const accounts = Array.isArray(list.accounts) ? list.accounts : []
  const need = get().accountNeeded
  // Connected (here or on another tab): the chat's offer turns into "Ask again".
  const done = !!need && !need.connected && accounts.some((a) => a.server === need.server && a.connected)
  set({ accounts, accountsAvailable: list.available !== false,
    ...(done && need ? { accountNeeded: { ...need, connected: true } } : {}) })
}

async function withAccounts(run: (t: string) => Promise<api.AccountList>): Promise<void> {
  try {
    adoptAccounts(await run(await freshToken()))
  } catch (e) {
    const err = e as api.ApiError
    if (err.status === 401 && await renew()) {
      adoptAccounts(await run(token))
      return
    }
    throw err
  }
}

export async function loadAccounts(): Promise<void> {
  if (api.PREVIEW) { if (get().accounts === null) set({ accounts: [] }); return }
  try {
    await withAccounts(api.listAccounts)
  } catch {
    if (get().accounts === null) set({ accounts: [] })
  }
}

function onAccountNeeded(d: Data): void {
  const server = str(d.server)
  if (!server) return
  const mode = str(d.mode) === 'oauth' ? 'oauth' : 'key'
  set({ accountNeeded: { server, title: str(d.title) || server, mode } })
  void loadAccounts()
}

function connectedTo(server: string): boolean {
  return !!get().accounts?.some((a) => a.server === server && a.connected)
}

export function dismissAccountNeeded(): void {
  set({ accountNeeded: null })
}

/** After connecting from the chat's card: ask the last question again. */
export function askAgainWithAccount(): void {
  const msgs = get().messages
  let u = msgs.length - 1
  while (u >= 0 && msgs[u].role !== 'user') u--
  if (u < 0) { set({ accountNeeded: null }); return }
  if (get().busy) { flash('One moment — the agent is still answering.'); return }
  set({ accountNeeded: null })
  send(msgs[u].text, msgs[u].files || [])
}

export const saveAccountKey = (server: string, key: string, user = '') =>
  withAccounts((t) => api.saveAccountKey(t, server, key, user))

export const disconnectAccount = (server: string) => withAccounts((t) => api.disconnectAccount(t, server))

let signInWatch: ((e: MessageEvent) => void) | null = null
let signInPoll: ReturnType<typeof setInterval> | null = null

function stopWatchingSignIn(): void {
  if (signInWatch) window.removeEventListener('message', signInWatch)
  if (signInPoll) clearInterval(signInPoll)
  signInWatch = null
  signInPoll = null
}

/** Sign in to an account in a popup (the system's own sign-in page). The
 *  window opens at once, on the click, so no popup blocker stops it; it goes
 *  to Flight Deck's one-use address once that's made. Resolves when the
 *  popup ends: true when the account is connected. */
export async function signInAccount(server: string, title: string): Promise<boolean> {
  if (api.PREVIEW) { flash(api.PREVIEW_MESSAGE); return false }
  const popup = window.open('', 'captain-claw-visitor-account', 'popup,width=520,height=720')
  let url = ''
  try {
    const t = await freshToken()
    try {
      url = (await api.connectAccount(t, server)).url
    } catch (e) {
      if ((e as api.ApiError).status === 401 && await renew()) url = (await api.connectAccount(token, server)).url
      else throw e
    }
  } catch (e) {
    popup?.close()
    flash((e as Error).message || `Couldn’t start signing in to ${title}.`)
    return false
  }
  if (!popup || popup.closed) {
    if (api.EMBED) {
      // A sign-in page refuses to open inside a website's frame.
      flash('Your browser blocked the sign-in window. Allow pop-ups for this site and try again.')
      return false
    }
    // Blocked after all: this tab goes there, and the sign-in brings it back.
    window.location.assign(url)
    return false
  }
  popup.location.href = url
  stopWatchingSignIn()
  return await new Promise<boolean>((resolve) => {
    const finish = async (said: { ok: boolean; title: string } | null) => {
      stopWatchingSignIn()
      await loadAccounts()
      const connected = connectedTo(server)
      if (connected) flash(`Your ${title} account is connected.`)
      else if (said) flash(said.title || `Not connected to ${title}.`)
      // Closed without a word: some sign-in pages cut the popup off from this
      // tab, which then sees it as closed while the visitor still signs in.
      // Look again when they come back to this tab.
      else window.addEventListener('focus', () => void loadAccounts(), { once: true })
      resolve(connected)
    }
    signInWatch = (e: MessageEvent) => {
      if (e.origin !== window.location.origin) return
      const m = e.data as { type?: unknown; status?: unknown; title?: unknown } | null
      if (!m || typeof m !== 'object' || m.type !== api.ACCOUNT_MESSAGE) return
      void finish({ ok: m.status === 'success', title: typeof m.title === 'string' ? m.title : '' })
    }
    window.addEventListener('message', signInWatch)
    signInPoll = setInterval(() => { if (popup.closed) void finish(null) }, 800)
  })
}

let toastTimer: ReturnType<typeof setTimeout> | null = null

export function flash(text: string): void {
  if (toastTimer) clearTimeout(toastTimer)
  set({ toast: text })
  toastTimer = setTimeout(() => set({ toast: '' }), 3200)
}

/** A fresh token now (after a 401): false when the session is gone. */
export function renewSession(): Promise<boolean> {
  return renew()
}

/** A token good for a moment more (renewed first when it's about to lapse). */
// ── Notifications (notify.ts, the deck's visitor_push) ──

/** Whether this page shows its chat now (in front and focused): the deck
 *  sends a notification only when no page of the visitor's does. */
export function presenceChanged(): void {
  sendRaw({ type: 'fd_presence', seen: document.visibilityState === 'visible' && document.hasFocus() })
}

async function withToken<T>(run: (t: string) => Promise<T>): Promise<T> {
  try {
    return await run(await freshToken())
  } catch (e) {
    if ((e as api.ApiError).status === 401 && await renew()) return run(token)
    throw e
  }
}

export const notifyState = notify.notifyState

/** From the visitor's tap: this device gets this page's notifications. */
export async function notifyOn(): Promise<notify.NotifyState> {
  const got = await notify.subscribe(async () => (await withToken(api.pushKey)).key)
  if (typeof got === 'string') return got
  await withToken((t) => api.pushOn(t, got.toJSON(), window.location.origin))
  return 'on'
}

export async function notifyOff(): Promise<notify.NotifyState> {
  const endpoint = await notify.unsubscribe()
  if (endpoint && token) {
    try { await withToken((t) => api.pushOff(t, endpoint)) } catch { /* its push service forgets it */ }
  }
  return notify.notifyState()
}

/** A device with notifications on says so again as the chat opens: the deck
 *  may have let it go (a fresh code, its five-device list). */
function syncNotify(): void {
  void notify.subscription().then((sub) => {
    if (!sub || Notification.permission !== 'granted') return
    void withToken((t) => api.pushOn(t, sub.toJSON(), window.location.origin)).catch(() => { /* next time */ })
  })
}

export async function freshToken(): Promise<string> {
  if (token && tokenExpAt - Date.now() < 60_000) await renew()
  return token
}

// ── Voice (public_voice): answers read aloud, voice messages ──

/** The visitor's switch: answers read aloud from now on, or not. Runs in a
 *  tap, so the sound may start. */
export function setReadAloud(on: boolean): void {
  voice.saveReading(api.SLUG, on)
  voice.useVoice.setState({ reading: on })
  if (on) {
    voice.unlock()
    sendRaw({ type: 'fd_voice', read: true })
  } else {
    voice.silence()
    sendRaw({ type: 'fd_voice', read: false })
  }
}

/** Reading stopped on Flight Deck: its owner turned voice off (the switch
 *  and the mic go), or this answer couldn't be read. */
function onSpeechError(d: Data): void {
  const reading = voice.useVoice.getState().reading
  if (d.code === 'off') {
    const page = get().page
    if (page?.voice) set({ page: { ...page, voice: { ...page.voice, on: false } } })
    voice.silence()
    voice.useVoice.setState({ reading: false })
  }
  if (reading && str(d.message)) flash(str(d.message))
}

/** Start a voice message (in the mic's tap): what's being read aloud stops,
 *  since the visitor talks now. */
export async function startVoiceMessage(): Promise<void> {
  const v = voice.useVoice.getState()
  if (v.speaking) {
    voice.silence()
    sendRaw({ type: 'fd_voice', stop: true })
  }
  if (v.reading) voice.unlock()
  const why = await voice.startRecording()
  if (why) flash(why)
}

/** A recorded voice message: its text goes as the visitor's message. */
export async function sendVoice(audio: Blob): Promise<boolean> {
  if (api.PREVIEW) {
    flash(api.PREVIEW_MESSAGE)
    return false
  }
  voice.useVoice.setState({ transcribing: true })
  try {
    let text: string
    try {
      text = await api.transcribeVoice(token, audio)
    } catch (e) {
      if ((e as api.ApiError).status !== 401 || !await renew()) throw e
      text = await api.transcribeVoice(token, audio)
    }
    if (send(text)) return true
    // Couldn't go now (an answer still running): the words wait in the box.
    set({ returned: { text, at: Date.now() } })
    return false
  } catch (e) {
    flash((e as api.ApiError).message || 'Couldn’t turn that into text. Try again, or type it.')
    return false
  } finally {
    voice.useVoice.setState({ transcribing: false })
  }
}
