// REST client for public agents (/fd/public-agents): an admin's own agent's
// public page and its access codes, and the admin console's list of every
// public agent. See docs/public-agents-plan.md.

import { fdFetch } from './notifications'

const BASE = '/fd/public-agents'

export type PageTheme = 'auto' | 'light' | 'dark'
export type PageStatus = 'open' | 'asleep' | 'stopped' | 'paused' | 'gone'

/** The page's look, as the owner set it (an empty field shows a default). */
export interface PageSettings {
  title?: string
  tagline?: string
  welcome?: string
  starters?: string[]
  accent?: string
  theme?: PageTheme
  /** A chat bubble on the owner's own website (embed.js). */
  embed?: EmbedSetting
  /** The agent writes to a visitor first now and then (public_checkins). */
  checkins?: CheckinsSetting
  /** Search engines may find the page; it's in the deck's sitemap and llms.txt (public_search). */
  search?: boolean
  /** The page's Share button; absent means on. */
  share?: boolean
  /** What visitors are told while its owner pauses it; '' or absent: the standard words. */
  paused_message?: string
  /** Answers read aloud and voice messages (public_voice); absent means off. */
  voice?: VoiceSetting
}

/** Voice for visitors: the page's main language (an ISO code) and the voice reading answers. */
export interface VoiceSetting {
  on: boolean
  language: string
  voice: string
}

/** What the owner's Voice card offers (public_agent_routes._voice_view). */
export interface VoiceOptions {
  /** A Soniox key this owner's visitors may use (their own; the deck's for an admin). */
  ready: boolean
  /** The deck has a key, but a creator's visitors need the creator's own. */
  own_key_needed: boolean
  languages: { code: string; name: string }[]
  voices: string[]
  default_voice: string
  voice_groups?: { accent: string; voices: string[] }[]
}

/** The longest message for visitors while paused (public_agents.SETTINGS_LIMITS). */
export const PAUSED_MESSAGE_MAX = 300
/** What a paused page says when its owner wrote nothing (the visitor page's StateScreen). */
export const PAUSED_STANDARD = 'The owner has paused this agent for now. Please come back a little later.'

/** Check-ins: off until the owner turns them on; at most one per visitor
 *  every ``every_hours`` (the deck never allows fewer than 12). */
export interface CheckinsSetting {
  on: boolean
  every_hours: number
}

export const CHECKINS_DEFAULT_HOURS = 24
/** How often, as the owner picks it: hours between two check-ins to one visitor. */
export const CHECKINS_EVERY: { hours: number; label: string }[] = [
  { hours: 12, label: 'Twice a day at most' },
  { hours: 24, label: 'Once a day at most' },
  { hours: 48, label: 'Every 2 days at most' },
  { hours: 72, label: 'Every 3 days at most' },
  { hours: 168, label: 'Once a week at most' },
  { hours: 336, label: 'Every 2 weeks at most' },
  { hours: 720, label: 'Once a month at most' },
]

/** Other websites may show the page in a chat bubble: off until the owner
 *  turns it on; no sites = any website. */
export interface EmbedSetting {
  on: boolean
  /** Origins like https://example.com or https://*.example.com. */
  sites: string[]
}

/** The snippet a website pastes for the page's chat bubble. */
export const embedSnippet = (slug: string) =>
  `<script src="${window.location.origin}/a/${slug}/embed.js" async></script>`

/** The page's own Telegram bot (public_telegram_routes.py): each Telegram
 *  user who writes to it is a visitor, with the page's limits. */
export interface TelegramState {
  connected: boolean
  bot_username: string
  bot_name: string
  token_hint: string
  /** https://t.me/<bot>, or '' while none is connected. */
  link: string
  status: 'running' | 'stopped' | 'error'
  error: string
  /** Telegram users who have written to it. */
  visitors: number
}

/** New visitors get a code of their own from the page (no one makes it). */
export interface AutoCodes {
  on: boolean
  /** Each new visitor's daily limits (0: none). */
  messages_per_day: number
  tokens_per_day: number
  /** New visitors a day on this page (0: no cap). */
  per_day: number
  /** A new visitor's code stops working after this many days (0: never). */
  expires_days: number
}

/** Other AI agents over MCP (public_agent_mcp.py): a visitor's assistant
 *  with their code, or software with a code of its own. */
export interface AgentAccess {
  on: boolean
  /** Agent messages an hour, per code (0: no limit). */
  per_hour: number
  /** Daily limits of codes made for agents (0: none). */
  messages_per_day: number
  tokens_per_day: number
  /** This agent and the owner's other agents a visitor's code opens ask each
   *  other for that visitor (visitor_agents.py). On unless turned off. */
  peers?: boolean
}

export type CodeKind = 'person' | 'agent'

export interface PublicView {
  slug: string
  path: string
  paused: boolean
  settings: PageSettings
  daily_message_cap: number
  daily_token_cap: number
  auto_codes: AutoCodes
  agents: AgentAccess
  /** Where other agents connect (prefix the deck's address). */
  mcp_path: string
  a2a_card_path: string // the A2A Agent Card, /a/<slug>/.well-known/agent-card.json
  /** Shown on the deck's sign-in page. */
  listed: boolean
  /** Its visitors' replies at once in the visitor line; 0: the deck's limit for one agent. */
  line_limit: number
  /** The connected systems' tools its visitors may use: server → tools (plan §5.14). */
  connections: Connections
  /** Paused by the deck, not its owner (creators.py): why ('' when not), and what to tell them. */
  held?: string
  held_text?: string
  created_at: string
}

/** Connected systems' tools visitors may use: server name → tool names. */
export type Connections = Record<string, string[]>

/** One MCP server or HTTP API the agent can use, as the console's picker lists it. */
export interface ConnectedSystem {
  name: string
  /** '' when the agent can't use it any more (a pick to untick). */
  kind: 'mcp' | 'api' | ''
  deck_wide: boolean
  enabled: boolean
  tools: { name: string; description: string }[]
  /** Why its tools aren't listed ('' when they are). */
  error: string
  /** Whose account visitors use: '' yours; 'key' / 'oauth' their own (and how many connected). */
  visitor?: { mode: '' | 'key' | 'oauth'; title: string; connected: number }
}

export interface ConnectedSystems {
  /** Only an agent that runs as a process can give visitors connected tools. */
  process: boolean
  chosen: Connections
  servers: ConnectedSystem[]
  max_tools: number
}

/** The visitor line as the agent's settings see it (public_line.py). */
export interface AgentLine {
  /** The deck's limits: all public agents together, and one agent's (0 = none). */
  max_running: number
  per_agent: number
  /** The most an agent's own limit may be. */
  max_limit: number
  running: number
  waiting: number
  /** The owner's visitors' replies across all their agents, and their number
   *  (0 = none): from their plan (``plan``), else the deck's per_owner. */
  owner?: { running: number; waiting: number; cap: number; plan: boolean }
}

export interface CodeAgent { ref: string; slug: string; title: string }

export type CodeStatus = 'active' | 'revoked' | 'expired'

export interface PublicCode {
  id: string
  code: string
  link: string
  agents: CodeAgent[]
  label: string
  /** The name the visitor typed. */
  name: string
  status: CodeStatus
  expires_at: string
  created_at: string
  last_seen_at: string
  messages_per_day: number
  tokens_per_day: number
  messages_today: number
  tokens_today: number
  /** 'auto': a new visitor got it from the page. */
  origin: 'owner' | 'auto'
  /** 'agent': made for software. */
  kind: CodeKind
}

/** A code just made: its agents by ref only. */
export interface NewCode {
  id: string
  code: string
  link: string
  label: string
  status: CodeStatus
  expires_at: string
  created_at: string
  messages_per_day: number
  tokens_per_day: number
  agent_refs: string[]
  kind: CodeKind
}

export interface OtherPage { ref: string; slug: string; title: string; name: string; paused: boolean }

export interface PageInfo {
  defaults: { title: string; accent: string; theme: PageTheme }
  disclaimer: string
  files: boolean
  status: PageStatus | ''
  /** The agent's id among the owner's pictures (fd:agent-avatars; '' unknown). */
  avatar_key: string
  limits: { title: number; tagline: number; welcome: number; starter: number; starters: number }
  /** A creator's page names them and the deck at its foot (null for an admin's). */
  made_by?: MadeBy | null
  /** Its apps and HTML files may open windows outside their sandbox. */
  trusted?: boolean
}

export interface MadeBy { name: string; deck: string }

/** What the owner may publish (creators.py). ``cap`` null: no limit (admins). */
export interface Publishing {
  may: boolean; admin: boolean; trusted: boolean; cap: number | null; live: number
  /** An admin suspended them as a creator (creators.py), with the reason they gave. */
  suspended?: { reason: string; at: string } | null
  /** Their own page's handle (/u/<handle>), where their listed pages are shown; '' none. */
  handle?: string
  /** They may let search engines find their pages: an admin, or a creator when the deck lets them. */
  search?: boolean
  /** The deck's terms for creators (C7): the version now, the one they accepted, and
   *  whether publishing waits for them (never for an admin). */
  terms?: { version: number; accepted: { version: number; at: string } | null; needed: boolean }
}

/** An admin's suspension of a creator: their pages are held and they can't publish. */
export interface CreatorSuspension { reason: string; at: string; by: string }

/** A creator's visitor pot (usage_quota): all their public agents' visitors
 * together, apart from their own allowance. Limits: 0 = unlimited. */
export interface VisitorPot {
  messages: { used: number; limit: number }
  tokens: { used: number; limit: number }
  /** Spent: their visitors wait until midnight UTC. */
  blocked: 'messages' | 'tokens' | null
  /** An admin: no visitor pot. */
  exempt: boolean
  /** Their agents run on their own keys: the pot doesn't bind. */
  byok: boolean
  /** The deck's limit for creators' visitors is reached: their pages are busy today. */
  busy: boolean
  resets_at: string
}

export interface PublicState {
  agent_ref: string
  name: string
  runtime: string
  public: PublicView | null
  suggested_slug: string
  team: { members: number; everyone: boolean }
  codes: PublicCode[]
  others: OtherPage[]
  page: PageInfo
  today: { messages: number; tokens: number }
  /** What all the owner's agents' visitors spent today against their plan's visitor pot. */
  visitors?: VisitorPot
  /** Codes new visitors got from the page today. */
  new_visitors_today: number
  line: AgentLine
  /** Voice for visitors: whether there's a Soniox key for it, and what to pick from. */
  voice?: VoiceOptions
  publishing?: Publishing
  /** An admin took this agent's page down (C6): it can't go public again until an admin allows it. */
  taken_down?: { reason: string; at: string } | null
  limits: {
    max_codes: number
    max_per_request: number
    default_messages_per_day: number
    default_tokens_per_day: number
    max_auto_codes: number
    max_new_visitors_per_day: number
    max_expiry_days: number
    max_agent_messages_per_hour: number
  }
}

export interface PublicChange {
  on?: boolean
  slug?: string
  settings?: PageSettings
  paused?: boolean
  daily_message_cap?: number
  daily_token_cap?: number
  /** Keys not sent are kept. */
  auto_codes?: Partial<AutoCodes>
  agents?: Partial<AgentAccess>
  listed?: boolean
  line_limit?: number
  /** The whole pick of connected tools visitors may use. */
  connections?: { tools: Connections }
  /** With on: stop sharing it with people on this deck first. */
  take_from_team?: boolean
}

export interface NewCodes {
  count: number
  label?: string
  messages_per_day?: number
  tokens_per_day?: number
  /** ISO date-time, or '' for never. */
  expires_at?: string
  /** More of the owner's public agents the codes open. */
  also?: string[]
  /** 'agent': for software (the agent limits are its defaults). */
  kind?: CodeKind
}

export interface CodeChange {
  label?: string
  messages_per_day?: number
  tokens_per_day?: number
  expires_at?: string
  active?: boolean
  agents?: string[]
  /** The agent whose page the answer's link is for. */
  ref?: string
}

/** One row of the admin console. */
export interface ConsoleAgent {
  ref: string
  name: string
  runtime: string
  title: string
  accent: string
  slug: string
  path: string
  status: PageStatus
  paused: boolean
  /** Paused by the deck (creators.py): its owner may no longer publish. */
  held?: string
  /** On its owner's page (a creator's) or the sign-in page (an admin's). */
  listed?: boolean
  /** An admin put this creator's page on the deck's sign-in page (C5). */
  featured?: boolean
  owner: { id: string; name: string; email: string; admin?: boolean; trusted?: boolean; suspended?: CreatorSuspension | null }
  mine: boolean
  codes: { total: number; active: number }
  today: { messages: number; tokens: number }
  daily_message_cap: number
  daily_token_cap: number
  /** Its own limit on replies at once; 0: the deck's. */
  line_limit: number
  created_at: string
  /** Its visitors' replies running now, and how many wait for a place. */
  line: { running: number; waiting: number }
  /** Visitors' open reports of it (C6). */
  reports?: number
}

/** One line for the visitors of every public agent on the deck
 *  (public_line.py): how many replies run at once, and who waits. */
export interface LineSettings {
  /** Replies at once, all public agents together; 0 = no limit. */
  max_running: number
  /** At most this many for any one agent; 0 = no limit of its own. */
  per_agent: number
  /** At most this many for all of one admin's agents together; 0 = none.
   *  Creators get their plan's replies at once instead. */
  per_owner: number
  /** How many may wait before new messages are turned away. */
  max_waiting: number
}

export interface LineNow {
  settings: LineSettings
  running: number
  waiting: number
  longest_wait_s: number
  agents: Record<string, { running: number; waiting: number }>
  /** Each owner with visitors' replies running or waiting, busiest first. */
  owners?: LineOwner[]
}

export interface LineOwner { owner: string; name: string; admin: boolean; running: number; waiting: number; cap: number }

/** A page an admin took down (C6): private, and its owner can't make it
 *  public again until an admin allows it. */
export interface TakenDownPage {
  ref: string
  name: string
  title: string
  slug: string
  owner: { id: string; name: string; email: string; admin: boolean }
  mine: boolean
  taken_down: { reason: string; at: string; by: string; by_name: string }
}

/** A visitor's report of a public agent, for admins (C6). */
export interface PublicReport {
  id: string
  ref: string
  slug: string
  title: string
  /** The visitor as the console names them: the code's label, the name they gave, or "Visitor …". */
  visitor: string
  reason: string
  status: 'open' | 'closed'
  created_at: string
  closed_at: string
  /** They included their conversation (a copy, deleted when the report is closed). */
  conversation: boolean
  /** The visitor deleted their data since (C7): when. Their name and the copy went with it. */
  visitor_deleted?: string
  owner: { id: string; name: string; email: string; admin: boolean; suspended: CreatorSuspension | null }
  /** Where the page stands now. */
  page: 'live' | 'paused' | 'held' | 'private' | 'taken_down' | 'gone'
  /** The copy itself (one report read in full). */
  transcript?: (Transcript & { cut: number }) | null
}

export interface Console {
  agents: ConsoleAgent[]; day: string; line: LineNow; taken_down?: TakenDownPage[]
  /** Visitors' open reports, newest first (C6). */
  reports?: PublicReport[]
}

/** A refusal with a code of its own (``detail.code``): ``terms`` — the deck's
 *  terms for creators wait to be accepted before a page goes public (C7). */
export class PublicApiError extends Error {
  readonly code: string
  constructor(message: string, code: string) {
    super(message)
    this.code = code
  }
}

/** Publishing waits for the creator to accept the deck's terms. */
export const needsTerms = (e: unknown): boolean => e instanceof PublicApiError && e.code === 'terms'

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fdFetch(BASE + path, init)
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    const detail = body?.detail
    const message = typeof detail === 'string' ? detail
      : typeof detail?.message === 'string' ? detail.message
      : `Something went wrong (${r.status})`
    throw new PublicApiError(message, typeof detail?.code === 'string' ? detail.code : '')
  }
  return r.json() as Promise<T>
}

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) })

export const getPublicAgent = (ref: string) =>
  call<PublicState>(`?ref=${encodeURIComponent(ref)}`)

export const setPublicAgent = (ref: string, change: PublicChange) =>
  call<PublicState>('', json('PUT', { ref, ...change }))

const TELEGRAM = '/fd/public-telegram'

async function telegramCall(path: string, init?: RequestInit): Promise<TelegramState> {
  const r = await fdFetch(TELEGRAM + path, init)
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    const detail = body?.detail
    const message = typeof detail === 'string' ? detail
      : typeof detail?.message === 'string' ? detail.message
      : `Something went wrong (${r.status})`
    throw new PublicApiError(message, typeof detail?.code === 'string' ? detail.code : '')
  }
  return r.json() as Promise<TelegramState>
}

export const getTelegram = (ref: string) => telegramCall(`?ref=${encodeURIComponent(ref)}`)

export const connectTelegram = (ref: string, token: string) =>
  telegramCall('', json('PUT', { ref, token }))

export const disconnectTelegram = (ref: string) =>
  telegramCall(`?ref=${encodeURIComponent(ref)}`, { method: 'DELETE' })

export const getConnections = (ref: string) =>
  call<ConnectedSystems>(`/connections?ref=${encodeURIComponent(ref)}`)

export const createCodes = (ref: string, body: NewCodes) =>
  call<{ codes: NewCode[] }>('/codes', json('POST', { ref, ...body }))

export const updateCode = (id: string, change: CodeChange) =>
  call<PublicCode>(`/codes/${encodeURIComponent(id)}`, json('PATCH', change))

export const deleteCode = (id: string) =>
  call<{ ok: boolean }>(`/codes/${encodeURIComponent(id)}`, { method: 'DELETE' })

// ── What visitors do (the Public console's Overview and Conversations) ──

/** A visitor as the owner knows them: their code, and its label or the name they gave. */
export interface VisitorRef { code_id: string; name: string }

/** Days the overview spans; 1 is today. */
export type ActivityWindow = 1 | 7 | 30 | 90

export interface Activity {
  days: ActivityWindow
  tz: string
  since: string
  /** False when the agent's conversations can't be read from here. */
  available: boolean
  totals: {
    visitors: number
    active: number
    new: number
    returning: number
    conversations: number
    questions: number
    replies: number
    scheduled_runs: number
    files: number
    uploads: number
    signed_in: number
  }
  per_day: { day: string; questions: number; visitors: number }[]
  /** Questions by hour of day (0–23) and weekday (0 = Monday), in tz. */
  hours: number[]
  weekdays: number[]
  tools: { name: string; count: number; visitors: number }[]
  topics: { label: string; summary: string; asked: number; visitors: number; last: string }[]
  terms: { term: string; count: number }[]
  recent: { text: string; ts: string; session_id: string; visitor: VisitorRef }[]
  files: { name: string; ts: string; session_id: string; visitor: VisitorRef }[]
  visitors: (VisitorRef & {
    questions: number
    conversations: number
    files: number
    days: number
    last: string
    tools: string[]
  })[]
}

export interface ConversationRow {
  id: string
  visitor: VisitorRef
  lane: string
  /** Its first question. */
  title: string
  questions: number
  scheduled: number
  replies: number
  files: number
  /** Messages a visitor's AI agent sent in it. */
  agents: number
  started: string
  last: string
}

/** Only conversations a visitor's AI agent wrote in. */
export type ConversationWho = '' | 'agents'

/** The list's filters, in the owner's time zone ('' = any time). */
export type ConversationWhen = '' | 'started_today' | 'active_today' | 'active_week'

export interface ConversationList {
  available: boolean
  conversations: ConversationRow[]
  more: number
  /** How many each filter would show (the visitor and words picked). */
  counts: Partial<Record<'all' | 'agents' | Exclude<ConversationWhen, ''>, number>>
}

export interface TranscriptTool { name: string; summary: string; ok: boolean; files: string[] }

export type TranscriptItem =
  /** ``agent``: their AI agent sent it, by the name it gave. */
  | { kind: 'user'; ts: string; text: string; files: string[]; scheduled: boolean; agent?: string }
  | { kind: 'step'; ts: string; text: string; tools: TranscriptTool[] }
  /** ``checkin``: the agent wrote first (a check-in), not in answer to a message. */
  | { kind: 'reply'; ts: string; text: string; files: string[]; checkin?: 'question' | 'finding' }
  /** The owner wrote to them (Owner chat): shown in their chat as from the owner. */
  | { kind: 'owner'; ts: string; text: string; name: string }

export interface Transcript {
  id: string
  visitor: VisitorRef
  lane: string
  title: string
  started: string
  last: string
  items: TranscriptItem[]
}

export const getActivity = (ref: string, days: ActivityWindow, tz: string) =>
  call<Activity>(`/activity?ref=${encodeURIComponent(ref)}&days=${days}&tz=${encodeURIComponent(tz)}`)

export const listConversations = (ref: string, opts: { code?: string; q?: string; when?: ConversationWhen; who?: ConversationWho; tz?: string } = {}) => {
  const p = new URLSearchParams({ ref })
  if (opts.code) p.set('code', opts.code)
  if (opts.q) p.set('q', opts.q)
  if (opts.when) p.set('when', opts.when)
  if (opts.who) p.set('who', opts.who)
  if (opts.tz) p.set('tz', opts.tz)
  return call<ConversationList>(`/conversations?${p.toString()}`)
}

export const getConversation = (ref: string, id: string) =>
  call<Transcript>(`/conversations/${encodeURIComponent(id)}?ref=${encodeURIComponent(ref)}`)

// ── The owner's chat: writing to a visitor, asking about the visitors ──

/** A message the owner wrote to a visitor: in their chat, marked as from the owner. */
export interface OwnerMessage {
  id: string
  text: string
  ts: string
  /** The conversation it went into, and its title. */
  session_id: string
  title: string
  /** 'live': shown on a page the visitor had open; 'saved': they see it when they come back. */
  delivered: 'live' | 'saved'
}

export interface VisitorThread {
  visitor: VisitorRef
  messages: OwnerMessage[]
  /** Their latest questions, for what they've been asking. */
  recent: { text: string; ts: string; session_id: string }[]
  stats: { questions: number; conversations: number; files: number; last: string }
  /** The conversation a new message goes into ('' = a new one). */
  target: { session_id: string; title: string }
}

/** Messages written to each visitor so far: how many and the last, by code id. */
export interface ThreadSummary { [codeId: string]: { count: number; last_ts: string; last_text: string } }

export const listThreads = (ref: string) =>
  call<{ threads: ThreadSummary }>(`/messages?ref=${encodeURIComponent(ref)}`)

export const getThread = (ref: string, code: string) =>
  call<VisitorThread>(`/messages/${encodeURIComponent(code)}?ref=${encodeURIComponent(ref)}`)

export const sendToVisitor = (ref: string, code: string, text: string) =>
  call<OwnerMessage>(`/messages/${encodeURIComponent(code)}`, json('POST', { ref, text }))

export interface AskTurn { role: 'user' | 'assistant'; content: string }

export interface AskAnswer {
  answer: string
  /** What the agent read: the span and how much of it. */
  scope: { days: number; conversations: number; questions: number; visitors: number; left_out: number }
}

export const askAboutVisitors = (ref: string, question: string, history: AskTurn[], days: ActivityWindow, tz: string) =>
  call<AskAnswer>('/ask', json('POST', { ref, question, history, days, tz }))

/** The agent's active codes as a CSV file (label, code, link, expiry). */
export async function downloadCodesCsv(ref: string, slug: string): Promise<void> {
  const r = await fdFetch(`${BASE}/codes/export?ref=${encodeURIComponent(ref)}`)
  if (!r.ok) throw new Error('Couldn’t download the codes')
  saveBlob(await r.blob(), `${slug}-codes.csv`)
}

export function saveBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export const listAllPublicAgents = () => call<Console>('/all')

/** Pause, resume or make private any page; someone else's made private is
 *  taken down with ``reason``; ``allow`` lets a taken-down page go public again;
 *  ``featured`` puts a creator's page on the deck's sign-in page. */
export const adminPublicAgent = (ref: string, change: { paused?: boolean; on?: false; reason?: string; allow?: true; featured?: boolean }) =>
  call<Console>('/admin', json('PUT', { ref, ...change }))

export const getLine = () => call<LineNow>('/line')

export const getReport = (id: string) => call<PublicReport>(`/reports/${encodeURIComponent(id)}`)

/** An admin dealt with a report: closed, its conversation copy deleted. */
export const closeReport = (id: string) =>
  call<Console>(`/reports/${encodeURIComponent(id)}`, json('PUT', { closed: true }))

/** What suspending, lifting or trusting did: the creator's pages and how many are held now. */
export interface CreatorView {
  user_id: string; suspended: CreatorSuspension | null; trusted: boolean; pages: number; held: number
}

async function changeCreator(userId: string, change: { suspended?: boolean; reason?: string; trusted?: boolean }): Promise<CreatorView> {
  const r = await fdFetch(`/fd/public-creators/${encodeURIComponent(userId)}`, json('PUT', change))
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<CreatorView>
}

/** Suspend a creator (their pages pause, they can't publish) or lift it. Admins only. */
export const setCreatorSuspended = (userId: string, suspended: boolean, reason = '') =>
  changeCreator(userId, { suspended, reason })

/** Trust a creator (their pages may reach into a visitor's own things), or stop. Admins only. */
export const setCreatorTrusted = (userId: string, trusted: boolean) => changeCreator(userId, { trusted })

/** What a creator's agents spent: on the deck's keys (``usd``, ``tokens``),
 *  with models that have no price as tokens only, and on their own keys. */
export interface CreatorSpend { usd: number; tokens: number; unpriced_tokens: number; own_usd: number; own_tokens: number }

/** What a page's (or a creator's pages') visitors' turns cost (C8): today, and the
 *  last seven days with today. */
export interface VisitorsCost { today: CreatorSpend; week: CreatorSpend }

/** One creator on the Creators page (C6). */
export interface CreatorRow {
  id: string
  name: string
  email: string
  plan: string
  /** May make agents public now (the deck's mode, their mark, not suspended). */
  creator: boolean
  /** An admin marked them a creator (the mode "selected" reads it). */
  marked: boolean
  trusted: boolean
  suspended: CreatorSuspension | null
  pages: {
    /** Public and open to visitors now. */
    live: number
    public: number
    paused: number
    held: number
    taken_down: number
    /** Their plan's number of public pages; null: no limit. */
    cap: number | null
  }
  visitors: {
    /** Visitors who wrote today. */
    people: number
    messages: number
    tokens: number
    byok_tokens: number
    /** Their visitor pot a day (0 = unlimited); null: no pot. */
    caps: { messages: number; tokens: number } | null
  }
  replies: { running: number; waiting: number; cap: number }
  /** The last seven days, today included: their agents', visitors' turns included. */
  spend: CreatorSpend
  /** Their visitors' part of it (C8). */
  visitors_cost?: VisitorsCost
  /** Visitors' open reports on their pages. */
  reports: number
  /** When anything about their pages last changed. */
  last_change: string
  /** The deck's terms (C7): the version they accepted and when, and whether it's the
   *  current one; null for an admin (admins set them). */
  terms?: { accepted: { version: number; at: string } | null; current: boolean } | null
}

export interface CreatorsPage {
  mode: 'off' | 'all' | 'selected'
  day: string
  spend_since: string
  breaker: { tokens_per_day: number; today: number }
  /** The deck's terms for creators now (C7). */
  terms_version?: number
  totals: {
    creators: number; may_publish: number; suspended: number; live: number; public: number
    visitors: number; messages: number; tokens: number; running: number; waiting: number
    usd: number; unpriced_tokens: number; reports: number
    /** Visitors' part of the 7 days' spend (C8). */
    visitors_usd?: number; visitors_unpriced_tokens?: number
  }
  creators: CreatorRow[]
}

export async function getCreators(): Promise<CreatorsPage> {
  const r = await fdFetch('/fd/public-creators/all')
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<CreatorsPage>
}

export const setLine = (change: Partial<LineSettings>) => call<LineNow>('/line', json('PUT', change))

// ── The creators' funnel (admin; creators mode C8) ───────────────────────

export type FunnelStep = 'signed_up' | 'opened_studio' | 'started_agent' | 'published'
  | 'first_visitor' | 'tenth_visitor' | 'came_back'

export interface CreatorsFunnel {
  /** The period: 7, 30 or 90 days, or 0 for all. */
  days: number
  since: string
  /** When the deck began counting ('' before anyone became a creator). */
  counting_since: string
  /** Of the people who became creators in the period, how many reached each step. */
  steps: { step: FunnelStep; label: string; count: number }[]
  /** From becoming a creator to their first page made public. */
  publish: { published: number; median_seconds: number | null; under_goal: number; goal_seconds: number }
}

export async function getCreatorsFunnel(days: number): Promise<CreatorsFunnel> {
  const r = await fdFetch(`/fd/public-creators/funnel?days=${days}`)
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<CreatorsFunnel>
}

// ── Audit log (admin; creators mode C6) ──────────────────────────────────

export type AuditKind = 'publishing' | 'page' | 'creators' | 'deck'
export type AuditAction =
  | 'publish' | 'unpublish' | 'pause' | 'resume' | 'edit' | 'take_down' | 'allow'
  | 'suspend' | 'lift' | 'trust' | 'untrust' | 'creator_on' | 'creator_off' | 'limits'
  | 'report_closed' | 'deck_settings' | 'line_settings' | 'feature' | 'unfeature' | 'handle'
  | 'telegram_on' | 'telegram_off'

/** Someone an entry names, as they are now. ``removed``: the account is gone
 *  (only its id was kept). ``admin``, for the one who acted: when they acted. */
export interface AuditPerson { id: string; name: string; email: string; admin: boolean; removed: boolean }

export interface AuditEntry {
  id: number
  at: string
  action: AuditAction
  kind: AuditKind | ''
  /** Who did it; null: the deck itself (new users are creators). */
  actor: AuditPerson | null
  ref: string
  slug: string
  /** Whose page it was, or the person it's about. */
  owner: AuditPerson | null
  /** Each field that changed: [before, after]; long text cut short. */
  changes: Record<string, [unknown, unknown]>
  /** The reason an admin gave, or how a new account came. */
  note: string
}

export interface AuditLog { entries: AuditEntry[]; next: number | null }

export function getAudit(q: { owner?: string; ref?: string; kind?: AuditKind | ''; before?: number; limit?: number } = {}): Promise<AuditLog> {
  const params = new URLSearchParams()
  for (const [k, v] of Object.entries(q)) if (v) params.set(k, String(v))
  const qs = params.toString()
  return call<AuditLog>(`/audit${qs ? `?${qs}` : ''}`)
}

/** The page's full address on this deck. */
export function pageUrl(path: string): string {
  return `${window.location.origin}${path}`
}
