// The Public console's Conversations: every visitor's chats with the agent,
// last active first — one visitor's, those whose questions hold a word, those
// started today, active today or this week, those a visitor's AI agent wrote
// in — and one read whole, as the visitor's page showed it: their messages
// (and their agent's, marked), the agent's steps with the tools each used, its
// replies and the files it made. Visitors are told on their page that the
// agent's owner can see them.

import { useEffect, useMemo, useState, type ReactNode } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  ArrowLeft, BadgeCheck, Bot, CalendarClock, Check, ChevronRight, FileText, Loader2, MessageCircleQuestion, MessageSquareText, MessagesSquare, Paperclip, RotateCcw,
  Search, UserRound, Wrench, X,
} from 'lucide-react'
import {
  getConversation, listConversations, type ConversationList, type ConversationWhen, type ConversationWho, type PublicState,
  type Transcript, type TranscriptItem,
} from '../../services/publicAgents'
import { Button } from '../console/parts'
import { initials } from '../../utils/initials'
import { seen, zoneName } from './when'

function when(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const sameYear = d.getFullYear() === new Date().getFullYear()
  return d.toLocaleString(undefined, {
    day: 'numeric', month: 'short', ...(sameYear ? {} : { year: 'numeric' }), hour: '2-digit', minute: '2-digit',
  })
}

// The list's filters: when a conversation started or was last active, in
// the owner's time zone (the deck counts; "this week" is since Monday).
const SPANS: { value: ConversationWhen; label: string; hint: string }[] = [
  { value: '', label: 'All', hint: 'Every conversation' },
  { value: 'started_today', label: 'Started today', hint: 'Conversations that began today' },
  { value: 'active_today', label: 'Active today', hint: 'A message today, in any conversation' },
  { value: 'active_week', label: 'This week', hint: 'A message since Monday' },
]

const EMPTY: Record<Exclude<ConversationWhen, ''>, string> = {
  started_today: 'No conversation started today.',
  active_today: 'No conversation was active today.',
  active_week: 'No conversation was active this week.',
}

/** A visitor's name in the list: the code's label, or the name they gave. */
function codeName(c: PublicState['codes'][number]): string {
  return c.label || c.name || `Visitor ${c.id.slice(0, 6)}`
}

function FileChips({ files, icon: Icon = FileText, tone = 'plain' }: {
  files: string[]
  icon?: typeof FileText
  tone?: 'plain' | 'onAccent'
}) {
  if (!files.length) return null
  return (
    <ul className="mt-2 flex flex-wrap gap-1.5">
      {files.map((f) => (
        <li key={f} className={`inline-flex max-w-full items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs ${tone === 'onAccent'
          ? 'bg-white/15 text-white' : 'border border-zinc-800 bg-zinc-900/70 text-zinc-200'}`}>
          <Icon className={`h-3.5 w-3.5 shrink-0 ${tone === 'onAccent' ? 'text-white/80' : 'text-violet-600 dark:text-violet-400'}`} />
          <span className="truncate font-medium">{f}</span>
        </li>
      ))}
    </ul>
  )
}

/** Two letters for a visitor's round picture. */
function letters(name: string): string {
  return initials(name.replace(/^Visitor\s+/, '')) || '?'
}

function hhmm(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? '' : d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
}

type Step = Extract<TranscriptItem, { kind: 'step' }>
type Reply = Extract<TranscriptItem, { kind: 'reply' }>
type Asked = Extract<TranscriptItem, { kind: 'user' }>
type OwnerNote = Extract<TranscriptItem, { kind: 'owner' }>

/** One exchange: what the visitor said, then the agent's steps and replies,
 *  and what the owner wrote to them after it. */
interface Turn { ask: Asked | null; steps: Step[]; replies: Reply[]; owners: OwnerNote[]; day: string }

function turnsOf(items: TranscriptItem[]): Turn[] {
  const out: Turn[] = []
  for (const it of items) {
    if (it.kind === 'user' || !out.length) {
      out.push({ ask: it.kind === 'user' ? it : null, steps: [], replies: [], owners: [], day: '' })
      if (it.kind === 'user') continue
    }
    const t = out[out.length - 1]
    if (it.kind === 'step') t.steps.push(it)
    else if (it.kind === 'reply') t.replies.push(it)
    else if (it.kind === 'owner') t.owners.push(it)
  }
  // The day above a turn that is the first of its day.
  let last = ''
  for (const t of out) {
    const ts = t.ask?.ts || t.owners[0]?.ts || ''
    const d = ts ? new Date(ts).toDateString() : ''
    if (d && d !== last) { t.day = ts; last = d }
  }
  return out
}

/** The agent's steps in a turn, folded into one quiet line. */
function Steps({ steps }: { steps: Step[] }) {
  const tools = steps.flatMap((s) => s.tools)
  const names = [...new Set(tools.map((t) => t.name))]
  const failed = tools.filter((t) => !t.ok).length
  return (
    <details className="group mb-2">
      <summary className="inline-flex max-w-full cursor-pointer list-none items-center gap-1.5 rounded-lg py-0.5 pr-1.5 text-xs text-zinc-500 outline-none hover:text-zinc-300 focus-visible:ring-2 focus-visible:ring-violet-500/40 [&::-webkit-details-marker]:hidden">
        <ChevronRight className="h-3 w-3 shrink-0 transition-transform group-open:rotate-90" />
        <Wrench className="h-3 w-3 shrink-0" />
        <span className="shrink-0">{steps.length} {steps.length === 1 ? 'step' : 'steps'}</span>
        <span aria-hidden="true">·</span>
        <span className="min-w-0 truncate font-mono">{names.join(', ')}</span>
        {failed > 0 && (
          <span className="ml-1 shrink-0 rounded-full bg-amber-500/10 px-1.5 text-[10px] font-medium text-amber-700 dark:text-amber-300">
            {failed} failed
          </span>
        )}
      </summary>
      <ol className="mt-2 space-y-2.5 border-l-2 border-zinc-800 pl-4">
        {steps.map((s, i) => (
          <li key={i} className="text-xs">
            {s.text && <p className="mb-1 leading-relaxed text-zinc-400">{s.text}</p>}
            <ul className="space-y-1">
              {s.tools.map((t, j) => (
                <li key={j} className="flex items-start gap-2">
                  {t.ok
                    ? <Check className="mt-0.5 h-3 w-3 shrink-0 text-emerald-600 dark:text-emerald-400" aria-label="Worked" />
                    : <X className="mt-0.5 h-3 w-3 shrink-0 text-amber-600 dark:text-amber-400" aria-label="Failed" />}
                  <span className="min-w-0">
                    <span className="font-mono font-medium text-zinc-300">{t.name}</span>
                    {t.summary && <span className="block break-words font-mono text-[11px] text-zinc-500">{t.summary}</span>}
                  </span>
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
    </details>
  )
}

export interface AgentLook { name: string; picture: ReactNode }

/** One conversation's turns, as its visitor's page showed them: the owner's
 *  Conversations view, and an admin reading a visitor's report (C6). */
export function TranscriptTurns({ items, agent, ownerLabel = 'You wrote to them' }: {
  items: TranscriptItem[]
  agent: AgentLook
  ownerLabel?: string
}) {
  const turns = turnsOf(items)
  return (
    <div className="mx-auto max-w-3xl space-y-7 px-4 py-6 sm:px-8">
      {turns.length === 0 && <p className="py-10 text-center text-xs text-zinc-500">Nothing was said here yet.</p>}
      {turns.map((turn, i) => (
        <section key={i} className="space-y-4">
          {turn.day && (
            <div className="flex justify-center">
              <span className="rounded-full bg-zinc-900 px-3 py-1 text-[11px] font-medium text-zinc-500">
                {new Date(turn.day).toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long' })}
              </span>
            </div>
          )}
          {turn.ask && (
            <div className="flex flex-col items-end">
              <div className={`max-w-[85%] rounded-2xl rounded-br-md px-4 py-2.5 text-white shadow-sm ${turn.ask.agent
                ? 'bg-sky-700' : 'bg-violet-600'}`} data-testid={turn.ask.agent ? 'agent-ask' : undefined}>
                {turn.ask.agent && (
                  <div className="mb-1 inline-flex items-center gap-1 text-[11px] font-medium text-white/80">
                    <Bot className="h-3 w-3" />Sent by their AI agent · {turn.ask.agent}
                  </div>
                )}
                {turn.ask.scheduled && (
                  <div className="mb-1 inline-flex items-center gap-1 text-[11px] font-medium text-white/80">
                    <CalendarClock className="h-3 w-3" />Scheduled task
                  </div>
                )}
                {turn.ask.text && (
                  <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">
                    {turn.ask.scheduled ? turn.ask.text.replace(/^⏰ Scheduled task:\s*/, '') : turn.ask.text}
                  </p>
                )}
                <FileChips files={turn.ask.files} icon={Paperclip} tone="onAccent" />
              </div>
              {turn.ask.ts && <span className="mr-1 mt-1 text-[11px] text-zinc-500">{hhmm(turn.ask.ts)}</span>}
            </div>
          )}
          {(turn.steps.length > 0 || turn.replies.length > 0) && (
            <div className="flex gap-3">
              <span className="mt-0.5 shrink-0">{agent.picture}</span>
              <div className="min-w-0 flex-1">
                <div className="mb-1 flex items-baseline gap-2">
                  <span className="text-sm font-semibold text-zinc-100">{agent.name}</span>
                  {turn.replies[0]?.ts && <span className="text-[11px] text-zinc-500">{hhmm(turn.replies[0].ts)}</span>}
                </div>
                {turn.steps.length > 0 && <Steps steps={turn.steps} />}
                {turn.replies.map((r, j) => (
                  <div key={j} className={j ? 'mt-3' : ''}>
                    {r.checkin && (
                      <p className="mb-1 flex items-center gap-1 text-[11px] font-medium text-violet-600 dark:text-violet-300" data-testid="checkin-mark">
                        <MessageCircleQuestion className="h-3 w-3" />
                        {r.checkin === 'question' ? 'Check-in · a question' : 'Check-in · a finding'}
                      </p>
                    )}
                    {r.text && (
                      <div className="fd-markdown break-words text-[14.5px] leading-relaxed text-zinc-200 [&_ol]:list-decimal [&_ul]:list-disc">
                        <Markdown remarkPlugins={[remarkGfm]}>{r.text}</Markdown>
                      </div>
                    )}
                    <FileChips files={r.files} />
                  </div>
                ))}
                {turn.replies.length === 0 && <p className="text-xs italic text-zinc-500">No reply in this turn.</p>}
              </div>
            </div>
          )}
          {turn.owners.map((o, j) => (
            <div key={`o${j}`} className="rounded-2xl border border-violet-500/30 bg-violet-500/5 px-4 py-3" data-testid="owner-note">
              <div className="mb-1 flex items-center gap-1.5 text-xs">
                <BadgeCheck className="h-3.5 w-3.5 text-violet-600 dark:text-violet-400" />
                <span className="font-semibold text-violet-700 dark:text-violet-300">{ownerLabel}</span>
                {o.ts && <span className="text-zinc-500">· {hhmm(o.ts)}</span>}
              </div>
              <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-zinc-200">{o.text}</p>
            </div>
          ))}
        </section>
      ))}
    </div>
  )
}

function TranscriptPane({ agentRef, id, agent, tick, onBack, onVisitor }: {
  agentRef: string
  id: string
  agent: AgentLook
  /** Changes when the owner asks for fresh data. */
  tick: number
  onBack: () => void
  onVisitor: (codeId: string) => void
}) {
  const [again, setAgain] = useState(0)
  const key = `${agentRef}:${id}:${tick}:${again}`
  // A refresh keeps the conversation (and where the owner is in it) on
  // screen until the fresh one comes.
  const [got, setGot] = useState<{ id: string; t: Transcript } | null>(null)
  const [failed, setFailed] = useState<{ key: string; error: string } | null>(null)
  const t = got?.id === id ? got.t : null
  const error = failed?.key === key ? failed.error : ''

  useEffect(() => {
    let live = true
    getConversation(agentRef, id)
      .then((x) => { if (live) { setGot({ id, t: x }); setFailed(null) } })
      .catch((e) => { if (live) setFailed({ key, error: e instanceof Error ? e.message : 'Couldn’t open the conversation' }) })
    return () => { live = false }
  }, [agentRef, id, key])

  if (!t) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 bg-zinc-950 text-sm text-zinc-500">
        {error ? (
          <>
            <p className="text-red-600 dark:text-red-400">{error}</p>
            <Button icon={RotateCcw} onClick={() => setAgain((n) => n + 1)}>Try again</Button>
          </>
        ) : <Loader2 className="h-5 w-5 animate-spin" />}
      </div>
    )
  }

  const asked = t.items.filter((i) => i.kind === 'user' && !i.scheduled).length
  const made = new Set(t.items.flatMap((i) => (i.kind === 'reply' ? i.files : []))).size
  return (
    <div className="flex h-full min-h-0 flex-col bg-zinc-950">
      <div className="flex items-center gap-3 border-b border-zinc-800 px-4 py-3 sm:px-6">
        <button type="button" onClick={onBack} aria-label="Back to the list" title="Back to the list"
          className="-ml-1 rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 md:hidden">
          <ArrowLeft className="h-4 w-4" />
        </button>
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-violet-500/15 text-xs font-semibold text-violet-700 dark:text-violet-300" aria-hidden="true">
          {letters(t.visitor.name)}
        </span>
        <div className="min-w-0 flex-1">
          <div className="truncate text-[15px] font-semibold text-zinc-100">{t.visitor.name}</div>
          <div className="truncate text-xs text-zinc-500">
            {asked} {asked === 1 ? 'question' : 'questions'}{made ? ` · ${made} ${made === 1 ? 'file' : 'files'} made` : ''}
            {' · '}{when(t.started)}{t.last && t.last !== t.started ? ` – ${when(t.last)}` : ''}
          </div>
        </div>
        <button type="button" onClick={() => onVisitor(t.visitor.code_id)}
          className="hidden shrink-0 items-center gap-1.5 rounded-lg border border-zinc-800 px-2.5 py-1.5 text-xs font-medium text-zinc-300 hover:bg-zinc-900 hover:text-zinc-100 sm:inline-flex">
          <UserRound className="h-3.5 w-3.5" />All their chats
        </button>
      </div>
      {error && <p role="alert" className="border-b border-zinc-800 px-4 py-2 text-xs text-red-600 dark:text-red-400 sm:px-6">{error}</p>}
      <div className="min-h-0 flex-1 overflow-y-auto">
        <TranscriptTurns items={t.items} agent={agent} />
      </div>
    </div>
  )
}

export function ConversationsView({ st, agent, tick, code, openId, onCode, onOpen }: {
  st: PublicState
  /** The agent's name and small picture, beside its replies. */
  agent: AgentLook
  tick: number
  /** Only this code's visitor's conversations ('' = everyone's). */
  code: string
  /** The conversation being read ('' = none). */
  openId: string
  onCode: (codeId: string) => void
  onOpen: (sessionId: string) => void
}) {
  const [q, setQ] = useState('')
  const [query, setQuery] = useState('')
  const [span, setSpan] = useState<ConversationWhen>('')
  const [who, setWho] = useState<ConversationWho>('')
  const [list, setList] = useState<ConversationList | null>(null)
  const [error, setError] = useState('')
  const key = `${st.agent_ref}:${code}:${query}:${span}:${who}:${tick}`
  const [answered, setAnswered] = useState('')
  const loading = answered !== key

  useEffect(() => {
    const id = window.setTimeout(() => setQuery(q.trim()), 300)
    return () => window.clearTimeout(id)
  }, [q])

  useEffect(() => {
    let live = true
    listConversations(st.agent_ref, { code, q: query, when: span, who, tz: zoneName() })
      .then((l) => { if (live) { setList(l); setError('') } })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : 'Couldn’t load the conversations') })
      .finally(() => { if (live) setAnswered(key) })
    return () => { live = false }
  }, [st.agent_ref, code, query, span, who, key])

  const codes = useMemo(() => [...st.codes].sort((a, b) => codeName(a).localeCompare(codeName(b))), [st.codes])
  const rows = list?.conversations || []

  return (
    <div className="grid h-full min-h-0 grid-cols-[minmax(0,1fr)] md:grid-cols-[minmax(18rem,24rem)_minmax(0,1fr)]">
      <div className={`min-h-0 flex-col border-zinc-800 md:flex md:border-r ${openId ? 'hidden' : 'flex'}`}>
        <div className="space-y-2 border-b border-zinc-800 p-3">
          <select value={code} onChange={(e) => onCode(e.target.value)} aria-label="Whose conversations"
            className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200 focus:border-violet-500/60 focus:outline-none">
            <option value="">Every visitor</option>
            {codes.map((c) => <option key={c.id} value={c.id}>{codeName(c)}{c.status !== 'active' ? ` (${c.status})` : ''}</option>)}
          </select>
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-600" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Words they asked" aria-label="Search their questions"
              className="w-full rounded-xl border border-zinc-700 bg-zinc-950 py-1.5 pl-8 pr-2.5 text-xs text-zinc-200 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none" />
          </div>
          <div role="radiogroup" aria-label="When" className="flex flex-wrap gap-1">
            {SPANS.map((s) => {
              const on = span === s.value
              const n = list?.counts?.[s.value || 'all']
              return (
                <button key={s.value} type="button" role="radio" aria-checked={on} onClick={() => setSpan(s.value)} title={s.hint}
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium transition-colors ${on
                    ? 'bg-violet-600 text-white' : 'bg-zinc-950 text-zinc-400 ring-1 ring-zinc-800 hover:text-zinc-100 hover:ring-zinc-700'}`}>
                  {s.label}
                  {n !== undefined && (
                    <span className={`tabular-nums ${on ? 'text-white/75' : 'text-zinc-500'}`}>{n}</span>
                  )}
                </button>
              )
            })}
            {(who === 'agents' || !!list?.counts?.agents) && (
              <button type="button" aria-pressed={who === 'agents'} onClick={() => setWho(who === 'agents' ? '' : 'agents')}
                title="Conversations a visitor’s AI agent wrote in"
                className={`ml-auto inline-flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium transition-colors ${who === 'agents'
                  ? 'bg-sky-700 text-white' : 'bg-zinc-950 text-zinc-400 ring-1 ring-zinc-800 hover:text-zinc-100 hover:ring-zinc-700'}`}>
                <Bot className="h-3 w-3" />Agents
                {list?.counts?.agents !== undefined && (
                  <span className={`tabular-nums ${who === 'agents' ? 'text-white/75' : 'text-zinc-500'}`}>{list.counts.agents}</span>
                )}
              </button>
            )}
          </div>
        </div>
        {list?.available && rows.length > 0 && (
          <div className="px-4 pt-2.5 text-[11px] font-medium uppercase tracking-wide text-zinc-500">
            {rows.length + list.more} {rows.length + list.more === 1 ? 'conversation' : 'conversations'}
          </div>
        )}
        <div className={`min-h-0 flex-1 overflow-y-auto transition-opacity ${loading && list ? 'opacity-60' : ''}`}>
          {!list ? (
            <div className="flex justify-center py-12 text-zinc-500">
              {error ? <p className="px-4 text-center text-xs text-red-600 dark:text-red-400">{error}</p> : <Loader2 className="h-5 w-5 animate-spin" />}
            </div>
          ) : !list.available ? (
            <p className="px-4 py-10 text-center text-xs leading-relaxed text-zinc-500">
              Flight Deck can’t read this agent’s conversations from here.
            </p>
          ) : rows.length === 0 ? (
            <p className="px-4 py-10 text-center text-xs text-zinc-500">
              {who === 'agents' && list.counts?.all ? 'No AI agent wrote in these conversations.'
                : span && list.counts?.all ? EMPTY[span] : query ? 'No conversation has those words.' : code ? 'This visitor hasn’t chatted yet.' : 'No visitor has chatted yet.'}
            </p>
          ) : (
            <ul className="space-y-0.5 p-2">
              {rows.map((r) => {
                const on = r.id === openId
                return (
                  <li key={r.id}>
                    <button type="button" onClick={() => onOpen(r.id)} aria-current={on ? 'true' : undefined}
                      className={`flex w-full gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${on
                        ? 'bg-zinc-950 shadow-sm ring-1 ring-zinc-800' : 'hover:bg-zinc-800/40'}`}>
                      <span className={`mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${on
                        ? 'bg-violet-600 text-white' : 'bg-zinc-800 text-zinc-300'}`} aria-hidden="true">
                        {letters(r.visitor.name)}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="flex items-baseline justify-between gap-2">
                          <span className="min-w-0 truncate text-sm font-semibold text-zinc-100">{r.visitor.name}</span>
                          <span className="shrink-0 text-[11px] text-zinc-500">{seen(r.last)}</span>
                        </span>
                        <span className="mt-0.5 line-clamp-2 text-[13px] leading-snug text-zinc-400">{r.title || 'Untitled'}</span>
                        <span className="mt-1.5 flex flex-wrap items-center gap-x-3 text-[11px] text-zinc-500">
                          <span className="inline-flex items-center gap-1"><MessageSquareText className="h-3 w-3" />{r.questions}</span>
                          {r.files > 0 && <span className="inline-flex items-center gap-1"><FileText className="h-3 w-3" />{r.files}</span>}
                          {r.scheduled > 0 && <span className="inline-flex items-center gap-1"><CalendarClock className="h-3 w-3" />{r.scheduled}</span>}
                          {r.agents > 0 && (
                            <span className="inline-flex items-center gap-1 text-sky-700 dark:text-sky-300" title="Messages their AI agent sent">
                              <Bot className="h-3 w-3" />{r.agents}
                            </span>
                          )}
                        </span>
                      </span>
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
          {list && list.more > 0 && (
            <p className="px-4 py-3 text-center text-[11px] text-zinc-500">{list.more} older — pick a visitor or search to find them.</p>
          )}
        </div>
      </div>
      <div className={`min-h-0 ${openId ? 'block' : 'hidden md:block'}`}>
        {openId ? (
          <TranscriptPane key={openId} agentRef={st.agent_ref} id={openId} agent={agent} tick={tick} onBack={() => onOpen('')}
            onVisitor={(c) => { onCode(c); onOpen('') }} />
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-2 bg-zinc-950 px-6 text-center">
            <MessagesSquare className="h-6 w-6 text-zinc-600" />
            <p className="text-sm text-zinc-400">Pick a conversation to read it</p>
            <p className="max-w-xs text-xs text-zinc-500">You see what the visitor saw: their messages, the agent’s steps and replies, and the files it made.</p>
          </div>
        )}
      </div>
    </div>
  )
}
