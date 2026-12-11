// The Public console's Settings, as one form with one Save: who can come in
// (people with a code, or anyone with the link, and what each new visitor
// gets), what visitors are told while it's paused, voice (answers read aloud
// and voice messages, on the owner's Soniox key), showing the page on the
// sign-in page, its Share button, in search
// engines (public_search), a chat bubble on the owner's
// website (embed.js), its own Telegram bot (saved apart: TelegramCard),
// other AI agents (over MCP),
// connected systems' tools visitors may use (plan §5.14),
// daily limits for all visitors together (with today's use), replies at
// once, the address — and making the agent private, apart, at the bottom. An
// empty number box means no limit.

import { useState, type ReactNode } from 'react'
import {
  AudioLines, Bot, DoorOpen, Gauge, Globe, KeyRound, Link2, MessageCircleQuestion, PauseCircle, Plug, Search, Send, Share2, ShieldAlert, Sparkles, TriangleAlert, Users,
} from 'lucide-react'
import {
  CHECKINS_DEFAULT_HOURS, CHECKINS_EVERY, PAUSED_MESSAGE_MAX, PAUSED_STANDARD, embedSnippet, pageUrl, type AgentAccess, type AutoCodes, type Connections, type PublicChange, type PublicState, type VisitorPot,
} from '../../services/publicAgents'
import { ConnectionsList } from './ConnectionsCard'
import { MAX_CONNECTED_TOOLS, connectionsKey, countTools } from './connections'
import { Button, Switch } from '../console/parts'
import { slugProblem } from './address'
import { CopyButton } from './bits'
import { TelegramCard } from './TelegramCard'
import { compact } from './when'

export function AddressField({ value, onChange, id }: { value: string; onChange: (v: string) => void; id: string }) {
  return (
    <div className="flex items-stretch overflow-hidden rounded-xl border border-zinc-700 bg-zinc-950 focus-within:border-violet-500/60 focus-within:ring-2 focus-within:ring-violet-500/15">
      <span className="flex items-center whitespace-nowrap border-r border-zinc-800 bg-zinc-900/60 px-3 font-mono text-xs text-zinc-500">
        {window.location.host}/a/
      </span>
      <input id={id} value={value} maxLength={48} spellCheck={false} autoCapitalize="off"
        onChange={(e) => onChange(e.target.value.toLowerCase().replace(/\s+/g, '-'))}
        className="min-w-0 flex-1 bg-transparent px-3 py-2 font-mono text-sm text-zinc-100 focus:outline-none" />
    </div>
  )
}

// ── The form's draft: numbers as typed ('' = 0, no limit) ──

interface Draft {
  anyone: boolean
  msgs: string
  toks: string
  perDay: string
  days: string
  listed: boolean
  msgCap: string
  tokCap: string
  line: string
  slug: string
  agentsOn: boolean
  /** This agent and the visitor's other agents of yours ask each other for them. */
  peersOn: boolean
  agentHour: string
  agentMsgs: string
  agentToks: string
  conn: Connections
  embedOn: boolean
  /** Websites allowed to show the bubble, one per line ('' = any). */
  embedSites: string
  checkinsOn: boolean
  /** Hours between two check-ins to one visitor. */
  checkinsEvery: number
  /** Search engines may find the page (public_search). */
  searchOn: boolean
  /** The page's Share button (on unless turned off). */
  shareOn: boolean
  /** What visitors are told while it's paused ('' for the standard words). */
  pausedMsg: string
  /** Voice for visitors: on, the main language, the voice reading answers. */
  voiceOn: boolean
  voiceLang: string
  voiceName: string
}

const box = (n: number) => (n ? String(n) : '')
const num = (v: string) => Number(v || 0)
const digits = (v: string) => v.replace(/[^\d]/g, '').slice(0, 10)

function draftOf(st: PublicState): Draft {
  const pub = st.public!
  const a = pub.auto_codes
  return {
    anyone: a.on, msgs: box(a.messages_per_day), toks: box(a.tokens_per_day), perDay: box(a.per_day),
    days: box(a.expires_days), listed: pub.listed, msgCap: box(pub.daily_message_cap),
    tokCap: box(pub.daily_token_cap), line: box(pub.line_limit), slug: pub.slug,
    agentsOn: pub.agents.on, peersOn: pub.agents.peers !== false, agentHour: box(pub.agents.per_hour),
    agentMsgs: box(pub.agents.messages_per_day), agentToks: box(pub.agents.tokens_per_day),
    conn: pub.connections || {},
    embedOn: !!pub.settings.embed?.on,
    embedSites: (pub.settings.embed?.sites || []).join('\n'),
    checkinsOn: !!pub.settings.checkins?.on,
    checkinsEvery: pub.settings.checkins?.every_hours || CHECKINS_DEFAULT_HOURS,
    searchOn: !!pub.settings.search,
    shareOn: pub.settings.share !== false,
    pausedMsg: pub.settings.paused_message || '',
    voiceOn: !!pub.settings.voice?.on,
    voiceLang: pub.settings.voice?.language || 'en',
    voiceName: pub.settings.voice?.voice || st.voice?.default_voice || 'Adrian',
  }
}

/** The message as the server keeps it: trimmed, no spaces at line ends. */
const pausedText = (v: string) => v.trim().split('\n').map((l) => l.trimEnd()).join('\n')

const siteList = (text: string) => text.split(/[\s,]+/).map((x) => x.trim()).filter(Boolean)

// What the server keeps of a pasted website: its origin (public_agents.clean_embed_site).
const SITE_RE = /^(https:\/\/(\*\.)?[a-z0-9-]+(\.[a-z0-9-]+)+|http:\/\/(localhost|127\.0\.0\.1))(:\d{1,5})?$/
function siteProblem(text: string): string {
  for (const raw of siteList(text)) {
    const withScheme = raw.includes('://') ? raw : `https://${raw}`
    const origin = withScheme.toLowerCase().replace(/^([a-z]+:\/\/[^/?#]+).*$/, '$1')
    if (!SITE_RE.test(origin)) return `“${raw}” isn’t a website address like https://example.com`
  }
  return siteList(text).length > 20 ? 'Up to 20 websites' : ''
}

/** What the form changes, as one request (only what differs from what is saved). */
function changeOf(st: PublicState, d: Draft): PublicChange {
  const pub = st.public!
  const a = pub.auto_codes
  const out: PublicChange = {}
  const auto: Partial<AutoCodes> = {}
  if (d.anyone !== a.on) auto.on = d.anyone
  if (num(d.msgs) !== a.messages_per_day) auto.messages_per_day = num(d.msgs)
  if (num(d.toks) !== a.tokens_per_day) auto.tokens_per_day = num(d.toks)
  if (num(d.perDay) !== a.per_day) auto.per_day = num(d.perDay)
  if (num(d.days) !== a.expires_days) auto.expires_days = num(d.days)
  if (Object.keys(auto).length) out.auto_codes = auto
  const ag = pub.agents
  const agents: Partial<AgentAccess> = {}
  if (d.agentsOn !== ag.on) agents.on = d.agentsOn
  if (d.peersOn !== (ag.peers !== false)) agents.peers = d.peersOn
  if (num(d.agentHour) !== ag.per_hour) agents.per_hour = num(d.agentHour)
  if (num(d.agentMsgs) !== ag.messages_per_day) agents.messages_per_day = num(d.agentMsgs)
  if (num(d.agentToks) !== ag.tokens_per_day) agents.tokens_per_day = num(d.agentToks)
  if (Object.keys(agents).length) out.agents = agents
  if (d.listed !== pub.listed) out.listed = d.listed
  if (num(d.msgCap) !== pub.daily_message_cap) out.daily_message_cap = num(d.msgCap)
  if (num(d.tokCap) !== pub.daily_token_cap) out.daily_token_cap = num(d.tokCap)
  if (num(d.line) !== pub.line_limit) out.line_limit = num(d.line)
  if (d.slug !== pub.slug) out.slug = d.slug
  if (connectionsKey(d.conn) !== connectionsKey(pub.connections || {})) out.connections = { tools: d.conn }
  const sites = siteList(d.embedSites)
  const was = pub.settings.embed || { on: false, sites: [] }
  if (d.embedOn !== !!was.on || sites.join(' ') !== (was.sites || []).join(' ')) {
    out.settings = { embed: { on: d.embedOn, sites } }
  }
  const ci = pub.settings.checkins || { on: false, every_hours: CHECKINS_DEFAULT_HOURS }
  if (d.checkinsOn !== !!ci.on || d.checkinsEvery !== (ci.every_hours || CHECKINS_DEFAULT_HOURS)) {
    out.settings = { ...(out.settings || {}), checkins: { on: d.checkinsOn, every_hours: d.checkinsEvery } }
  }
  if (d.searchOn !== !!pub.settings.search) out.settings = { ...(out.settings || {}), search: d.searchOn }
  if (d.shareOn !== (pub.settings.share !== false)) out.settings = { ...(out.settings || {}), share: d.shareOn }
  if (pausedText(d.pausedMsg) !== (pub.settings.paused_message || '')) {
    out.settings = { ...(out.settings || {}), paused_message: pausedText(d.pausedMsg) }
  }
  const v = draftOf(st)
  if (d.voiceOn !== v.voiceOn || d.voiceLang !== v.voiceLang || d.voiceName !== v.voiceName) {
    out.settings = { ...(out.settings || {}), voice: { on: d.voiceOn, language: d.voiceLang, voice: d.voiceName } }
  }
  return out
}

// ── Pieces ──

function Card({ icon: Icon, title, hint, tone = 'plain', children }: {
  icon: typeof Gauge
  title: string
  hint: ReactNode
  tone?: 'plain' | 'danger'
  children: ReactNode
}) {
  const danger = tone === 'danger'
  return (
    <section className={`rounded-2xl border p-5 shadow-sm ${danger ? 'border-red-500/25 bg-red-500/[0.03]' : 'border-zinc-800 bg-zinc-950'}`}>
      <div className="flex items-start gap-3">
        <span className={`mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl ${danger
          ? 'bg-red-500/10 text-red-600 dark:text-red-400' : 'bg-violet-500/10 text-violet-600 dark:text-violet-400'}`}>
          <Icon className="h-4 w-4" />
        </span>
        <div className="min-w-0 flex-1">
          <h3 className="text-sm font-semibold text-zinc-100">{title}</h3>
          <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">{hint}</p>
        </div>
      </div>
      <div className="mt-4">{children}</div>
    </section>
  )
}

/** A setting: what it is on the left, its control on the right. */
function Row({ id, label, hint, children, note }: {
  id?: string
  label: string
  hint?: ReactNode
  children: ReactNode
  /** Under the control: today's use, a problem. */
  note?: ReactNode
}) {
  return (
    <div className="flex flex-col gap-2 py-3 sm:flex-row sm:items-start sm:justify-between sm:gap-6">
      <div className="min-w-0 sm:pt-2">
        {id ? <label htmlFor={id} className="text-sm font-medium text-zinc-200">{label}</label>
          : <span className="text-sm font-medium text-zinc-200">{label}</span>}
        {hint && <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">{hint}</p>}
      </div>
      <div className="w-full shrink-0 sm:w-56">
        {children}
        {note && <div className="mt-1.5">{note}</div>}
      </div>
    </div>
  )
}

function NumberBox({ id, value, onChange, unit, empty, bad }: {
  id: string
  value: string
  onChange: (v: string) => void
  unit: string
  /** What an empty box means. */
  empty: string
  bad?: boolean
}) {
  return (
    <div className={`flex items-stretch overflow-hidden rounded-xl border bg-zinc-950 focus-within:ring-2 ${bad
      ? 'border-amber-500/70 focus-within:ring-amber-500/15'
      : 'border-zinc-700 focus-within:border-violet-500/60 focus-within:ring-violet-500/15'}`}>
      <input id={id} inputMode="numeric" autoComplete="off" value={value} placeholder={empty}
        onChange={(e) => onChange(digits(e.target.value))}
        className="min-w-0 flex-1 bg-transparent px-3 py-2 text-sm tabular-nums text-zinc-100 placeholder-zinc-500 focus:outline-none" />
      {value && <span className="flex items-center pr-3 text-xs text-zinc-500">{unit}</span>}
    </div>
  )
}

function Problem({ children }: { children: ReactNode }) {
  return <p className="flex items-center gap-1 text-[11px] text-amber-600 dark:text-amber-400"><TriangleAlert className="h-3 w-3" />{children}</p>
}

function Note({ children }: { children: ReactNode }) {
  return <p className="text-[11px] tabular-nums text-zinc-500">{children}</p>
}

/** Today's use against a daily limit: a line that fills, amber near the end. */
// The owner's visitor pot: all their agents' visitors together, from their plan.
function VisitorPotNote({ pot }: { pot?: VisitorPot }) {
  if (!pot || pot.exempt) return null
  const part = (a: { used: number; limit: number }, what: string, show: (n: number) => string = String) =>
    `${show(a.used)}${a.limit ? ` of ${show(a.limit)}` : ''} ${what}`
  const warn = pot.blocked || pot.busy
  return (
    <p data-testid="visitor-pot"
      className={`mt-4 rounded-xl border px-3 py-2 text-[11px] leading-relaxed ${warn
        ? 'border-amber-500/30 bg-amber-500/5 text-amber-700 dark:text-amber-300' : 'border-zinc-800 text-zinc-500'}`}>
      {pot.byok
        ? 'Your agents run on your own keys, so your visitors have no daily allowance from your plan; the limits here still hold.'
        : <>Your plan gives all your public agents’ visitors together {pot.messages.limit ? `${pot.messages.limit.toLocaleString()} messages` : 'unlimited messages'} and {pot.tokens.limit ? `${compact(pot.tokens.limit)} AI tokens` : 'unlimited AI tokens'} a day, apart from your own allowance.
          {' '}Today: {part(pot.messages, 'messages')} · {part(pot.tokens, 'tokens', compact)}.</>}
      {pot.blocked && ' They’ve used it up: visitors can’t send more until midnight UTC.'}
      {pot.busy && ' The deck has reached its limit for creators’ visitors today: your pages tell visitors they’re busy until midnight UTC.'}
    </p>
  )
}

function Meter({ used, cap, show = String }: { used: number; cap: number; show?: (n: number) => string }) {
  if (!cap) return <Note>Today: {show(used)}</Note>
  const share = Math.min(1, used / cap)
  return (
    <div>
      <div className="flex justify-between text-[11px] tabular-nums text-zinc-500">
        <span>Today: {show(used)}</span><span>{Math.round(share * 100)}%</span>
      </div>
      <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-zinc-800" role="meter" aria-valuemin={0} aria-valuemax={cap}
        aria-valuenow={Math.min(used, cap)} aria-label={`Used today: ${used} of ${cap}`}>
        <div className={`h-full rounded-full ${share >= 0.9 ? 'bg-amber-500' : 'bg-violet-500'}`} style={{ width: `${share * 100}%` }} />
      </div>
    </div>
  )
}

function Choice({ on, icon: Icon, title, text, onPick }: {
  on: boolean
  icon: typeof Gauge
  title: string
  text: string
  onPick: () => void
}) {
  return (
    <button type="button" role="radio" aria-checked={on} onClick={onPick}
      className={`flex items-start gap-3 rounded-xl border p-3.5 text-left transition-colors ${on
        ? 'border-violet-500/70 bg-violet-500/5 ring-2 ring-violet-500/15' : 'border-zinc-800 hover:border-zinc-600'}`}>
      <span className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${on ? 'border-violet-600 bg-violet-600' : 'border-zinc-600'}`}
        aria-hidden="true">
        {on && <span className="h-1.5 w-1.5 rounded-full bg-white" />}
      </span>
      <span className="min-w-0">
        <span className={`flex items-center gap-1.5 text-sm font-medium ${on ? 'text-violet-700 dark:text-violet-200' : 'text-zinc-200'}`}>
          <Icon className="h-3.5 w-3.5" />{title}
        </span>
        <span className="mt-0.5 block text-xs leading-relaxed text-zinc-500">{text}</span>
      </span>
    </button>
  )
}

// ── The form ──

const selectCls = 'w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-violet-500/60 focus:outline-none focus:ring-2 focus:ring-violet-500/15'
const ACCENTS: Record<string, string> = {
  neutral: 'Neutral', british: 'British', spanish: 'Spanish accent', australian: 'Australian', indian: 'Indian',
}

/** Voice for visitors (public_voice): answers read aloud as they're written,
 *  voice messages turned into text — on the owner's Soniox key. */
function VoiceCard({ st, title, d, set }: {
  st: PublicState; title: string; d: Draft; set: (patch: Partial<Draft>) => void
}) {
  const opts = st.voice
  const ready = !!opts?.ready
  const saved = !!st.public!.settings.voice?.on
  const groups = opts?.voice_groups?.length ? opts.voice_groups : [{ accent: '', voices: opts?.voices || [] }]
  const keyNote = opts?.own_key_needed
    ? 'Your visitors’ voice runs on your own Soniox key: add it in Connections → Soniox.'
    : 'Connect Soniox in Connections to turn this on.'
  return (
    <Card icon={AudioLines} title="Voice"
      hint={`Visitors can hear ${title}’s answers read aloud while they’re still being written, and talk instead of typing: a voice message turns into text and goes as their message.`}>
      <div className="-my-3 divide-y divide-zinc-800">
        <Row label="Voice for visitors"
          hint={!ready ? keyNote
            : d.voiceOn ? 'A speaker switch and a mic in the chat box. Each visitor turns reading aloud on for themselves.'
              : 'Off: visitors type and read.'}
          note={!ready && saved ? <Note>It’s on, but stays off for visitors until there’s a key.</Note> : undefined}>
          <div className="flex sm:justify-end sm:pt-2">
            <Switch on={d.voiceOn} busy={!ready && !d.voiceOn} label="Voice for visitors"
              onChange={(voiceOn) => set({ voiceOn })} />
          </div>
        </Row>
        {d.voiceOn && opts && (
          <>
            <Row id="pub-voice-language" label="Main language"
              hint="What visitors mostly speak. Voice messages are heard in it first (others still work), and answers are read in it.">
              <select id="pub-voice-language" value={d.voiceLang} onChange={(e) => set({ voiceLang: e.target.value })} className={selectCls}>
                {opts.languages.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
              </select>
            </Row>
            <Row id="pub-voice-name" label="Voice" hint="Who reads the answers.">
              <select id="pub-voice-name" value={d.voiceName} onChange={(e) => set({ voiceName: e.target.value })} className={selectCls}>
                {groups.map((g) => g.accent
                  ? <optgroup key={g.accent} label={ACCENTS[g.accent] || g.accent}>{g.voices.map((v) => <option key={v} value={v}>{v}</option>)}</optgroup>
                  : g.voices.map((v) => <option key={v} value={v}>{v}</option>))}
              </select>
            </Row>
          </>
        )}
      </div>
    </Card>
  )
}

export function SettingsView({ st, busy, apply }: {
  st: PublicState
  busy: string
  apply: (change: PublicChange, what: string, confirm?: string) => Promise<void>
}) {
  const pub = st.public!
  const [saved] = useState(() => draftOf(st))
  const [d, setD] = useState<Draft>(saved)
  const set = (patch: Partial<Draft>) => setD((x) => ({ ...x, ...patch }))
  const change = changeOf(st, d)
  const dirty = Object.keys(change).length > 0

  const lim = st.limits
  const line = st.line
  const slugBad = slugProblem(d.slug)
  const daysBad = num(d.days) > lim.max_expiry_days
  const perDayBad = num(d.perDay) > lim.max_new_visitors_per_day
  // The owner's plan runs this many across all their agents: one agent can't have more.
  const ownCap = line.owner?.plan && line.owner.cap > 0 ? line.owner.cap : 0
  const lineMax = ownCap ? Math.min(line.max_limit, ownCap) : line.max_limit
  const lineBad = num(d.line) > lineMax
  const hourBad = num(d.agentHour) > lim.max_agent_messages_per_hour
  const sitesBad = d.embedOn ? siteProblem(d.embedSites) : ''
  const problem = slugBad ? `The address: ${slugBad.toLowerCase()}`
    : sitesBad ? sitesBad
    : d.anyone && daysBad ? `A new visitor’s code lasts at most ${lim.max_expiry_days} days`
      : d.anyone && perDayBad ? `At most ${lim.max_new_visitors_per_day.toLocaleString()} new visitors a day`
        : lineBad ? (ownCap ? `Your plan runs ${ownCap} replies at once across all your agents` : `At most ${line.max_limit} replies at once`)
          : d.agentsOn && hourBad ? `At most ${lim.max_agent_messages_per_hour.toLocaleString()} agent messages an hour`
            : countTools(d.conn) > MAX_CONNECTED_TOOLS ? `Visitors may use at most ${MAX_CONNECTED_TOOLS} connected tools` : ''
  const mcpUrl = pageUrl(pub.mcp_path)
  // An admin always; a creator when the deck lets creators (public_search).
  const mayFind = !!st.publishing?.search
  const a2aCardUrl = pageUrl(pub.a2a_card_path || `/a/${pub.slug}/.well-known/agent-card.json`)
  const noCaps = !num(d.msgCap) && !num(d.tokCap)
  const autoLeft = st.codes.filter((c) => c.origin === 'auto' && c.status === 'active').length
  const activeCodes = st.codes.filter((c) => c.status === 'active').length
  const title = pub.settings.title || st.page.defaults.title
  const lineZero = ownCap ? `Up to ${ownCap}` : line.max_running > 0 && line.per_agent > 0 ? `Deck’s: ${line.per_agent}` : 'No limit'
  const ownNote = line.owner && line.owner.cap > 0
    ? (line.owner.plan ? ` Your plan runs ${line.owner.cap} at once across all your agents.` : ` All your public agents together get at most ${line.owner.cap}.`)
    : ''

  const save = () => {
    const asks: string[] = []
    if (change.auto_codes?.on) {
      asks.push(`Anyone with the page’s link can come in: each new visitor gets a code of their own with ${num(d.msgs) ? `${num(d.msgs)} messages a day` : 'no daily message limit'}${num(d.perDay) ? `, up to ${num(d.perDay)} new visitors a day` : ''}. Their turns count against your own allowance.`)
    }
    if (change.agents?.on) {
      asks.push(`AI agents can connect at ${mcpUrl} with a visitor’s code${d.anyone ? ', or get a code of their own like any new visitor' : ''}. What they send counts against that code’s limits, and you see it in Conversations marked as an agent’s.`)
    }
    if (change.connections) {
      const before = pub.connections || {}
      const added = Object.entries(d.conn).flatMap(([s, ts]) => ts.filter((t) => !(before[s] || []).includes(t)).map((t) => `${s} → ${t}`))
      if (added.length) {
        asks.push(`Visitors can have the agent use ${added.length === 1 ? 'this tool' : 'these tools'} on your connection: ${added.join(', ')}. Anyone with a code can ask for it.`)
      }
    }
    if (change.settings?.embed?.on && !pub.settings.embed?.on) {
      asks.push(`${change.settings.embed.sites.length ? `These websites` : 'Any website'} can show ${title} in a chat bubble: their visitors chat with it as your page’s visitors, under the same limits.`)
    }
    if (change.settings?.checkins?.on && !pub.settings.checkins?.on) {
      asks.push(`${title} will now and then write first to visitors it can reach (an open page, notifications, or Telegram): a quick question or something it looked into from their own chats, never at night. Each check costs AI tokens from their allowance and your visitor pot; a check-in that goes out counts as one of their messages. Visitors can turn it off.`)
    }
    if (change.settings?.search && !pub.settings.search) {
      asks.push(`Search engines and AI assistants will be able to find ${title} and read what anyone sees on its page: its name, line, welcome and starter questions, never what visitors say. Showing up in results can take days, and leaving them can take a while after you turn this off. Visitors who come from search chat within the page’s limits and your allowance.`)
    }
    if (change.settings?.voice?.on && !pub.settings.voice?.on) {
      asks.push(`Visitors can hear ${title}’s answers read aloud and send voice messages. Both run on your Soniox account: reading costs by the character, voice messages by the minute.`)
    }
    if (change.slug) asks.push('The address changes: links you’ve sent stop working, and visitors sign in again with their code.')
    void apply(change, 'settings', asks.length ? `${asks.join('\n\n')}\n\nSave?` : undefined)
  }

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <Card icon={DoorOpen} title="Who can come in" hint="How a visitor gets in to chat. Pausing the page stops everyone, whichever you pick.">
        <div role="radiogroup" aria-label="Who can come in" className="grid gap-2.5 sm:grid-cols-2">
          <Choice on={!d.anyone} icon={KeyRound} title="People with a code" onPick={() => set({ anyone: false })}
            text="You make codes under Visitors and hand them out. No code, no chat." />
          <Choice on={d.anyone} icon={Sparkles} title="Anyone with the link" onPick={() => set({ anyone: true })}
            text="A new visitor presses Start and gets a code of their own — it shows up under Visitors." />
        </div>
        {!d.anyone && autoLeft > 0 && (
          <p className="mt-3 text-[11px] text-zinc-500">
            {autoLeft === 1 ? 'One code a new visitor got still works' : `${autoLeft} codes new visitors got still work`}. Revoke them under Visitors if you want them gone.
          </p>
        )}
        {d.anyone && (
          <div className="mt-4 rounded-xl bg-zinc-900/60 px-4 py-1 ring-1 ring-zinc-800">
            <div className="divide-y divide-zinc-800">
              <Row id="pub-auto-msgs" label="Messages a day" hint="Each new visitor’s own limit.">
                <NumberBox id="pub-auto-msgs" value={d.msgs} onChange={(msgs) => set({ msgs })} unit="a day" empty="No limit" />
              </Row>
              <Row id="pub-auto-toks" label="Tokens a day" hint="Each new visitor’s own limit."
                note={num(d.toks) >= 1000 ? <Note>{compact(num(d.toks))} tokens</Note> : undefined}>
                <NumberBox id="pub-auto-toks" value={d.toks} onChange={(toks) => set({ toks })} unit="tokens" empty="No limit" />
              </Row>
              <Row id="pub-auto-days" label="Their code lasts" hint="After that, it stops working."
                note={daysBad ? <Problem>At most {lim.max_expiry_days} days</Problem> : undefined}>
                <NumberBox id="pub-auto-days" value={d.days} onChange={(days) => set({ days })} unit="days" empty="Forever" bad={daysBad} />
              </Row>
              <Row id="pub-auto-perday" label="New visitors a day" hint="Past this, new visitors are asked to come back tomorrow. Codes they already have keep working."
                note={perDayBad ? <Problem>At most {lim.max_new_visitors_per_day.toLocaleString()}</Problem>
                  : <Note>Today: {st.new_visitors_today}</Note>}>
                <NumberBox id="pub-auto-perday" value={d.perDay} onChange={(perDay) => set({ perDay })} unit="a day" empty="No limit" bad={perDayBad} />
              </Row>
            </div>
            <p className="pb-3 pt-1 text-[11px] text-zinc-500">Changes apply to visitors who come in from now on.</p>
          </div>
        )}
        <div className="mt-4 border-t border-zinc-800 pt-1">
          {st.publishing && !st.publishing.admin ? (
            // A creator's listed pages are on their own page (C5); the deck's
            // sign-in page shows them only when an admin features one.
            <Row label="Show on your page"
              hint={`Visitors who open your page see ${title} there and can open it — ${d.anyone
                ? 'new visitors start chatting right away' : 'they still need a code to chat'}. Not while the page is paused. An admin may also feature it on the deck’s sign-in page.`}
              note={st.publishing.handle
                ? <Note>Your page: <a href={`/u/${st.publishing.handle}`} target="_blank" rel="noreferrer" className="font-mono underline-offset-2 hover:underline">/u/{st.publishing.handle}</a></Note>
                : <Note>You have no page yet: make one in Studio, over your agents.</Note>}>
              <div className="flex sm:justify-end sm:pt-2">
                <Switch on={d.listed} label="Show on your page" onChange={(listed) => set({ listed })} />
              </div>
            </Row>
          ) : (
            <Row label="Show on the sign-in page"
              hint={`People who open this deck’s sign-in page see ${title} there and can open its page — ${d.anyone
                ? 'new visitors start chatting right away' : 'they still need a code to chat'}. Not while the page is paused.`}>
              <div className="flex sm:justify-end sm:pt-2">
                <Switch on={d.listed} label="Show on the sign-in page" onChange={(listed) => set({ listed })} />
              </div>
            </Row>
          )}
        </div>
      </Card>

      <Card icon={PauseCircle} title="While it’s paused"
        hint={`What visitors are told while you pause ${title}: on its page, in its Telegram bot and by other AI agents asking it.`}>
        <div className="-my-3">
          <div className="py-3">
            <label htmlFor="pub-paused-message" className="text-sm font-medium text-zinc-200">Message for visitors</label>
            <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
              Say why, or when you’ll be back. Leave it empty for the standard message.
            </p>
            <textarea id="pub-paused-message" rows={3} maxLength={PAUSED_MESSAGE_MAX} value={d.pausedMsg}
              onChange={(e) => set({ pausedMsg: e.target.value })} placeholder={PAUSED_STANDARD}
              className="mt-2 w-full resize-y rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm leading-relaxed text-zinc-100 placeholder-zinc-500 focus:border-violet-500/60 focus:outline-none focus:ring-2 focus:ring-violet-500/15" />
            <div className="mt-1.5 flex items-start justify-between gap-3">
              <Note>{pub.held
                ? 'The deck paused the page: visitors see the deck’s message, not yours.'
                : pub.paused ? 'The page is paused now: visitors see this once you save.'
                  : 'Shown only while the page is paused.'}</Note>
              <Note>{d.pausedMsg.length}/{PAUSED_MESSAGE_MAX}</Note>
            </div>
          </div>
        </div>
      </Card>

      <VoiceCard st={st} title={title} d={d} set={set} />

      <Card icon={Share2} title="Sharing"
        hint={`Visitors pass ${title} on to others with its link.`}>
        <div className="-my-3 divide-y divide-zinc-800">
          <Row label="Share button"
            hint={d.shareOn
              ? `A Share button at the top of the page sends a link to ${title}: on a phone it opens the share sheet, on a computer it copies the link. Never the visitor’s code or conversations.`
              : 'Off: the page has no Share button. Visitors can still copy the address from their browser.'}
            note={d.shareOn && !d.anyone ? <Note>People who open the link still need a code from you.</Note> : undefined}>
            <div className="flex sm:justify-end sm:pt-2">
              <Switch on={d.shareOn} label="Share button" onChange={(shareOn) => set({ shareOn })} />
            </div>
          </Row>
        </div>
      </Card>

      <Card icon={Search} title="In search engines"
        hint={`Whether people can find ${title} by searching for it. Off, search engines are asked to leave the page out.`}>
        <div className="-my-3 divide-y divide-zinc-800">
          <Row label="Let search engines find it"
            hint={!mayFind
              ? (d.searchOn
                ? 'Your deck’s admin doesn’t let creators show pages in search engines now, so it stays out of search until they do.'
                : 'Your deck’s admin hasn’t let creators show their pages in search engines.')
              : d.searchOn
                ? 'Search engines and AI assistants can find it and read its name, line, welcome and starter questions, never what visitors say. It’s in the deck’s sitemap and llms.txt.'
                : 'Off: search engines are asked not to list it.'}
            note={d.searchOn && mayFind
              ? (pub.settings.search
                ? <Note>For AI assistants: <a href={pageUrl(`/a/${pub.slug}/llms.txt`)} target="_blank" rel="noreferrer" className="font-mono underline-offset-2 hover:underline">/a/{pub.slug}/llms.txt</a>{d.anyone ? '' : '. Visitors who find it still need a code from you.'}</Note>
                : (d.anyone ? undefined : <Note>Visitors who find it still need a code from you.</Note>))
              : undefined}>
            <div className="flex sm:justify-end sm:pt-2">
              <Switch on={d.searchOn} busy={!mayFind && !d.searchOn} label="Let search engines find it"
                onChange={(searchOn) => set({ searchOn })} />
            </div>
          </Row>
        </div>
      </Card>

      <Card icon={Globe} title="On your website"
        hint={`A chat bubble in the corner of your own website that opens ${title}. Visitors there chat as on the page: the same codes, limits and conversations.`}>
        <div className="-my-3 divide-y divide-zinc-800">
          <Row label="Show it on websites"
            hint={d.embedOn ? undefined : 'Off: browsers refuse to show the page inside other websites.'}>
            <div className="flex sm:justify-end sm:pt-2">
              <Switch on={d.embedOn} label="Show it on websites" onChange={(embedOn) => set({ embedOn })} />
            </div>
          </Row>
          {d.embedOn && (
            <>
              <div className="py-3">
                <label htmlFor="pub-embed-sites" className="text-sm font-medium text-zinc-200">Only on these websites</label>
                <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
                  One per line, like https://example.com or https://*.example.com. Leave it empty to let any website show it.
                </p>
                <textarea id="pub-embed-sites" rows={3} value={d.embedSites} spellCheck={false} autoCapitalize="off"
                  onChange={(e) => set({ embedSites: e.target.value })} placeholder="Any website"
                  className={`mt-2 w-full rounded-xl border bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder-zinc-500 focus:outline-none focus:ring-2 ${sitesBad
                    ? 'border-amber-500/70 focus:ring-amber-500/15' : 'border-zinc-700 focus:border-violet-500/60 focus:ring-violet-500/15'}`} />
                {sitesBad && <div className="mt-1.5"><Problem>{sitesBad}</Problem></div>}
              </div>
              <div className="py-3">
                <span className="text-sm font-medium text-zinc-200">Paste this into your website</span>
                <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
                  Before <code className="font-mono">&lt;/body&gt;</code>, on every page where the bubble should be. Optional on the same tag:
                  {' '}<code className="font-mono">data-greeting="Questions? Ask me"</code>, <code className="font-mono">data-position="left"</code>, <code className="font-mono">data-color="#0f766e"</code>.
                </p>
                <div className="mt-2 flex items-center gap-1 rounded-xl border border-zinc-700 bg-zinc-950 py-1 pl-3 pr-1">
                  <code className="min-w-0 flex-1 truncate font-mono text-xs text-zinc-200">{embedSnippet(pub.slug)}</code>
                  <CopyButton text={embedSnippet(pub.slug)} compact label="Copy the snippet" />
                </div>
                {!pub.settings.embed?.on && <p className="mt-1.5 text-[11px] text-zinc-500">It works once you save.</p>}
                {!d.anyone && <p className="mt-1.5 text-[11px] text-zinc-500">Visitors need a code to chat. Pick “Anyone with the link” above to let anyone start.</p>}
              </div>
            </>
          )}
        </div>
      </Card>

      <Card icon={Send} title="Telegram"
        hint={`${title} answers on Telegram through a bot of your own. Everyone who writes to it is a visitor of this page, with the same limits; you see their conversations here.`}>
        <TelegramCard agentRef={st.agent_ref} anyone={pub.auto_codes.on} title={title} />
      </Card>

      <Card icon={MessageCircleQuestion} title="Check-ins"
        hint={`Now and then ${title} writes to a visitor first: a quick question it still needs answered, or something it looked into, from that visitor’s own chats. Only when there’s something worth saying, never in the middle of a conversation or at night in their time zone, and never again before they answer.`}>
        <div className="-my-3 divide-y divide-zinc-800">
          <Row label="Write to visitors first"
            hint={d.checkinsOn ? 'Visitors it can reach: a page or chat bubble open, notifications on, or Telegram linked. Each can turn it off in the page’s menu or with /quiet.' : 'Off: it only answers.'}>
            <div className="flex sm:justify-end sm:pt-2">
              <Switch on={d.checkinsOn} label="Write to visitors first" onChange={(checkinsOn) => set({ checkinsOn })} />
            </div>
          </Row>
          {d.checkinsOn && (
            <Row id="pub-checkins-every" label="How often" hint="To one visitor. Most checks find nothing worth saying and send nothing.">
              <select id="pub-checkins-every" value={d.checkinsEvery}
                onChange={(e) => set({ checkinsEvery: Number(e.target.value) })}
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-violet-500/60 focus:outline-none focus:ring-2 focus:ring-violet-500/15">
                {CHECKINS_EVERY.some((o) => o.hours === d.checkinsEvery) ? null
                  : <option value={d.checkinsEvery}>Every {d.checkinsEvery} hours at most</option>}
                {CHECKINS_EVERY.map((o) => <option key={o.hours} value={o.hours}>{o.label}</option>)}
              </select>
            </Row>
          )}
        </div>
      </Card>

      <Card icon={Bot} title="Other AI agents"
        hint="Who besides a visitor may message this agent for them: your other public agents that the visitor also uses, and — when you let them connect — a visitor’s own AI assistant (Claude, ChatGPT, Cursor…), another company’s agent or your software, over MCP or A2A with a visitor’s code. Their messages count against that code’s limits and show as the agent’s.">
        <div className="-my-3 divide-y divide-zinc-800">
          <Row label="Your other agents can ask it"
            hint={d.peersOn
              ? 'When a visitor’s code opens more of your public agents, they ask each other for that visitor, in the visitor’s own chat, which they see. Each ask counts toward the visitor’s allowance.'
              : 'Off: this agent doesn’t ask the visitor’s other agents, and they don’t ask it.'}>
            <div className="flex sm:justify-end sm:pt-2">
              <Switch on={d.peersOn} label="Your other agents can ask it" onChange={(peersOn) => set({ peersOn })} />
            </div>
          </Row>
          <Row label="AI agents can connect"
            hint={d.agentsOn ? undefined : 'Off: the MCP address answers that this page doesn’t take agents.'}>
            <div className="flex sm:justify-end sm:pt-2">
              <Switch on={d.agentsOn} label="AI agents can connect" onChange={(agentsOn) => set({ agentsOn })} />
            </div>
          </Row>
          {d.agentsOn && (
            <>
              <div className="py-3">
                <span className="text-sm font-medium text-zinc-200">MCP address</span>
                <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
                  Add it as a custom connector or MCP server. It signs in with a visitor’s code{d.anyone ? ', or makes a new one' : ''}; scripts can send the code as a bearer key.
                </p>
                <div className="mt-2 flex items-center gap-1 rounded-xl border border-zinc-700 bg-zinc-950 py-1 pl-3 pr-1">
                  <code className="min-w-0 flex-1 truncate font-mono text-xs text-zinc-200">{mcpUrl}</code>
                  <CopyButton text={mcpUrl} compact label="Copy MCP address" />
                </div>
                {!pub.agents.on && <p className="mt-1.5 text-[11px] text-zinc-500">It works once you save.</p>}
              </div>
              <div className="py-3">
                <span className="text-sm font-medium text-zinc-200">A2A Agent Card</span>
                <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
                  For agents that speak A2A (Agent2Agent): the card says what {title} does and how to sign in — with a visitor’s code as a bearer key, or OAuth.
                </p>
                <div className="mt-2 flex items-center gap-1 rounded-xl border border-zinc-700 bg-zinc-950 py-1 pl-3 pr-1">
                  <code className="min-w-0 flex-1 truncate font-mono text-xs text-zinc-200">{a2aCardUrl}</code>
                  <CopyButton text={a2aCardUrl} compact label="Copy Agent Card address" />
                </div>
              </div>
              <Row id="pub-agent-hour" label="Agent messages an hour" hint="For each code: how often its agents may ask."
                note={hourBad ? <Problem>At most {lim.max_agent_messages_per_hour.toLocaleString()}</Problem> : undefined}>
                <NumberBox id="pub-agent-hour" value={d.agentHour} onChange={(agentHour) => set({ agentHour })} unit="an hour" empty="No limit" bad={hourBad} />
              </Row>
              <Row id="pub-agent-msgs" label="Agent codes: messages a day"
                hint={`Each code made for an agent${d.anyone ? ', by you or by an agent signing in' : ''}.`}>
                <NumberBox id="pub-agent-msgs" value={d.agentMsgs} onChange={(agentMsgs) => set({ agentMsgs })} unit="a day" empty="No limit" />
              </Row>
              <Row id="pub-agent-toks" label="Agent codes: tokens a day"
                note={num(d.agentToks) >= 1000 ? <Note>{compact(num(d.agentToks))} tokens</Note> : undefined}>
                <NumberBox id="pub-agent-toks" value={d.agentToks} onChange={(agentToks) => set({ agentToks })} unit="tokens" empty="No limit" />
              </Row>
            </>
          )}
        </div>
      </Card>

      <Card icon={Plug} title="Connected systems"
        hint="Tools from your MCP servers and APIs that visitors may have the agent use. Most run on your connection, so pick what’s safe for anyone with a code: a lookup, a booking request; not “send mail as me”. A server set to visitors’ own accounts (Connections → MCP servers) runs as each visitor, once they connect.">
        <ConnectionsList agentRef={st.agent_ref} value={d.conn} onChange={(conn) => set({ conn })} />
      </Card>

      <Card icon={Gauge} title="Daily limits for the whole page"
        hint="All visitors together, on top of each code’s own limits. Leave a box empty for no limit.">
        <div className="-my-3 divide-y divide-zinc-800">
          <Row id="pub-msgcap" label="Messages a day" note={<Meter used={st.today.messages} cap={num(d.msgCap)} />}>
            <NumberBox id="pub-msgcap" value={d.msgCap} onChange={(msgCap) => set({ msgCap })} unit="a day" empty="No limit" />
          </Row>
          <Row id="pub-tokcap" label="Tokens a day" note={<Meter used={st.today.tokens} cap={num(d.tokCap)} show={compact} />}>
            <NumberBox id="pub-tokcap" value={d.tokCap} onChange={(tokCap) => set({ tokCap })} unit="tokens" empty="No limit" />
          </Row>
        </div>
        {d.anyone && noCaps && (
          <p className="mt-4 rounded-xl border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-[11px] leading-relaxed text-amber-700 dark:text-amber-300">
            Anyone with the link can come in. Set a limit here so strangers can’t spend more than you mean to.
          </p>
        )}
        <VisitorPotNote pot={st.visitors} />
      </Card>

      <Card icon={Users} title="Replies at once"
        hint={<>How many visitors get a reply at the same time; the others wait their turn and see their place in line.{line.max_running > 0 && ` All public agents together get at most ${line.max_running}.`}{ownNote}</>}>
        <div className="-my-3">
          <Row id="pub-line-limit" label="At most"
            note={lineBad ? <Problem>At most {lineMax}</Problem>
              : <Note>Now: {line.running} running{line.waiting ? `, ${line.waiting} waiting` : ''}{line.owner && line.owner.cap > 0
                ? ` · all your agents: ${line.owner.running} of ${line.owner.cap}` : ''}</Note>}>
            <NumberBox id="pub-line-limit" value={d.line} onChange={(v) => set({ line: v.slice(0, 4) })} unit="at once" empty={lineZero} bad={lineBad} />
          </Row>
        </div>
      </Card>

      <Card icon={Link2} title="Address" hint="Where the page lives.">
        <AddressField id="pub-slug" value={d.slug} onChange={(slug) => set({ slug })} />
        {d.slug !== pub.slug && (
          <div className="mt-1.5">
            {slugBad ? <Problem>{slugBad}</Problem>
              : <Note>Links you’ve sent stop working; visitors sign in again with their code.</Note>}
          </div>
        )}
      </Card>

      <Card icon={ShieldAlert} tone="danger" title="Make private"
        hint="The page goes offline and its codes stop working here. A code that also opens another of your public agents keeps working there. You can make it public again later and restore the codes.">
        <div className="flex justify-end">
          <Button variant="danger" busy={busy === 'off'}
            onClick={() => apply({ on: false }, 'off',
              `Make ${st.name} private? The page goes offline${activeCodes ? ` and its ${activeCodes} active ${activeCodes === 1 ? 'code stops' : 'codes stop'} working` : ''}.`)}>
            Make private
          </Button>
        </div>
      </Card>

      <div className="sticky -bottom-4 z-10 -mb-4 flex items-center justify-end gap-2 border-t border-zinc-800 bg-zinc-900 py-3 sm:-bottom-6 sm:-mb-6">
        <span className="mr-auto min-w-0 truncate text-xs">
          {problem ? <span className="text-amber-600 dark:text-amber-400">{problem}</span>
            : dirty ? <span className="text-zinc-400">Unsaved changes</span>
              : <span className="text-zinc-500">All saved</span>}
        </span>
        <Button variant="ghost" disabled={!dirty} onClick={() => setD(saved)}>Discard</Button>
        <Button variant="primary" busy={busy === 'settings'} disabled={!dirty || !!problem} onClick={save}>Save changes</Button>
      </div>
    </div>
  )
}
