// The Public console's Owner chat: the owner asks the agent about its
// visitors (it reads their conversations and answers, on its own model), or
// writes to one visitor. A message to a visitor lands in their chat marked
// as from the owner, and goes into that conversation's record, so the agent
// knows it was sent; the agent doesn't answer it on its own.

import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  ArrowLeft, ArrowUp, Check, Clock, Eraser, Loader2, MessagesSquare, Search, Sparkles, UserRound,
} from 'lucide-react'
import {
  askAboutVisitors, getThread, listThreads, sendToVisitor, type ActivityWindow, type AskTurn, type PublicState,
  type ThreadSummary, type VisitorThread,
} from '../../services/publicAgents'
import { initials } from '../../utils/initials'
import { seen, zoneName } from './when'
import type { AgentLook } from './ConversationsView'

type Picked = { kind: 'ask' } | { kind: 'visitor'; code: string }

const SPANS: { value: ActivityWindow; label: string }[] = [
  { value: 1, label: 'Today' }, { value: 7, label: '7 days' }, { value: 30, label: '30 days' }, { value: 90, label: '90 days' },
]

const SUGGESTIONS = [
  'What did visitors ask about most?',
  'Who seems stuck or unhappy, and why?',
  'Which questions did the agent answer poorly?',
  'What should I add to the welcome or the starter prompts?',
]

type Code = PublicState['codes'][number]

/** A chat's title (its first question) in a line of text: short, without its own full stop. */
const chatTitle = (title: string) => {
  const t = title.trim().replace(/[.\s]+$/, '')
  if (!t) return 'Untitled'
  if (t.length <= 48) return t
  const cut = t.slice(0, 47)
  const space = cut.lastIndexOf(' ')
  return `${(space > 30 ? cut.slice(0, space) : cut).trimEnd()}…`
}

const codeName = (c: Code) => c.label || c.name || `Visitor ${c.id.slice(0, 6)}`
const letters = (name: string) => initials(name.replace(/^Visitor\s+/, '')) || '?'

/** A message box that grows with its text; Enter sends, Shift+Enter breaks the line. */
function Composer({ value, onChange, onSend, busy, placeholder, label, children }: {
  value: string
  onChange: (v: string) => void
  onSend: () => void
  busy: boolean
  placeholder: string
  label: string
  children?: ReactNode
}) {
  const box = useRef<HTMLTextAreaElement | null>(null)
  useEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`
  }, [value])
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      if (value.trim() && !busy) onSend()
    }
  }
  return (
    <div className="border-t border-zinc-800 bg-zinc-950 px-4 py-3 sm:px-6">
      <div className="mx-auto max-w-3xl">
        <div className="flex items-end gap-2 rounded-2xl border border-zinc-700 bg-zinc-950 py-1.5 pl-4 pr-1.5 shadow-sm focus-within:border-violet-500/60 focus-within:ring-2 focus-within:ring-violet-500/15">
          <textarea ref={box} rows={1} value={value} onChange={(e) => onChange(e.target.value)} onKeyDown={onKey}
            placeholder={placeholder} aria-label={label} maxLength={4000}
            className="max-h-[200px] min-h-[36px] flex-1 resize-none bg-transparent py-2 text-sm leading-relaxed text-zinc-100 placeholder-zinc-500 focus:outline-none" />
          <button type="button" onClick={onSend} disabled={!value.trim() || busy} aria-label="Send" title="Send (Enter)"
            className="mb-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-600 text-white transition-colors hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-40">
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
          </button>
        </div>
        {children && <div className="mt-1.5 px-1 text-[11px] leading-relaxed text-zinc-500">{children}</div>}
      </div>
    </div>
  )
}

// ── Asking the agent about the visitors ──

interface Asked extends AskTurn { scope?: string; failed?: boolean }

function scopeLine(a: { days: number; conversations: number; questions: number; visitors: number; left_out: number }): string {
  const span = a.days === 1 ? 'today' : `the last ${a.days} days`
  if (!a.conversations) return `No visitor conversations ${span}.`
  const read = `Read ${a.conversations} ${a.conversations === 1 ? 'conversation' : 'conversations'} from ${a.visitors} ${a.visitors === 1 ? 'visitor' : 'visitors'}, ${span}`
  return a.left_out ? `${read} (${a.left_out} older left out)` : `${read}.`
}

function AskPane({ st, agent, turns, setTurns, days, setDays }: {
  st: PublicState
  agent: AgentLook
  turns: Asked[]
  setTurns: (fn: (t: Asked[]) => Asked[]) => void
  days: ActivityWindow
  setDays: (d: ActivityWindow) => void
}) {
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef<HTMLDivElement | null>(null)
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [turns.length, busy])

  const ask = async (question: string) => {
    const q = question.trim()
    if (!q || busy) return
    const history: AskTurn[] = turns.filter((t) => !t.failed).slice(-8).map(({ role, content }) => ({ role, content }))
    setTurns((t) => [...t, { role: 'user', content: q }])
    setDraft('')
    setBusy(true)
    try {
      const a = await askAboutVisitors(st.agent_ref, q, history, days, zoneName())
      setTurns((t) => [...t, { role: 'assistant', content: a.answer, scope: scopeLine(a.scope) }])
    } catch (e) {
      setTurns((t) => [...t, { role: 'assistant', content: e instanceof Error ? e.message : 'The agent couldn’t answer.', failed: true }])
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex h-full min-h-0 flex-col bg-zinc-950">
      <div className="flex flex-wrap items-center gap-3 border-b border-zinc-800 px-4 py-3 sm:px-6">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-violet-600 text-white"><Sparkles className="h-4 w-4" /></span>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold text-zinc-100">Ask about your visitors</div>
          <div className="truncate text-xs text-zinc-500">{agent.name} reads their conversations and answers. Only you see this chat.</div>
        </div>
        <div role="radiogroup" aria-label="What it reads" className="inline-flex rounded-xl border border-zinc-800 bg-zinc-900/60 p-0.5 text-xs">
          {SPANS.map((s) => (
            <button key={s.value} type="button" role="radio" aria-checked={days === s.value} onClick={() => setDays(s.value)}
              className={`rounded-lg px-2.5 py-1 font-medium transition-colors ${days === s.value ? 'bg-zinc-950 text-zinc-100 shadow-sm' : 'text-zinc-500 hover:text-zinc-200'}`}>
              {s.label}
            </button>
          ))}
        </div>
        {turns.length > 0 && (
          <button type="button" onClick={() => setTurns(() => [])} title="Start over" aria-label="Start over"
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <Eraser className="h-4 w-4" />
          </button>
        )}
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="mx-auto max-w-3xl space-y-6">
          {turns.length === 0 && (
            <div className="flex flex-col items-center pt-6 text-center">
              <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
                <Sparkles className="h-6 w-6" />
              </span>
              <h3 className="mt-3 text-base font-semibold text-zinc-100">What would you like to know?</h3>
              <p className="mt-1 max-w-md text-sm leading-relaxed text-zinc-500">
                {agent.name} reads what visitors asked and what it answered {days === 1 ? 'today' : `in the last ${days} days`}, on its own model.
              </p>
              <div className="mt-5 grid w-full max-w-xl gap-2 sm:grid-cols-2">
                {SUGGESTIONS.map((s) => (
                  <button key={s} type="button" onClick={() => void ask(s)}
                    className="rounded-xl border border-zinc-800 bg-zinc-900/40 px-3.5 py-2.5 text-left text-[13px] leading-snug text-zinc-300 transition-colors hover:border-violet-500/40 hover:bg-violet-500/5 hover:text-zinc-100">
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {turns.map((t, i) => t.role === 'user' ? (
            <div key={i} className="flex justify-end">
              <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-violet-600 px-4 py-2.5 text-[14.5px] leading-relaxed text-white">{t.content}</div>
            </div>
          ) : (
            <div key={i} className="flex gap-3">
              <span className="mt-0.5 shrink-0">{agent.picture}</span>
              <div className="min-w-0 flex-1">
                <div className="mb-1 text-sm font-semibold text-zinc-100">{agent.name}</div>
                {t.failed ? (
                  <p className="text-sm text-red-600 dark:text-red-400">{t.content}</p>
                ) : (
                  <div className="fd-markdown break-words text-[14.5px] leading-relaxed text-zinc-200 [&_ol]:list-decimal [&_ul]:list-disc">
                    <Markdown remarkPlugins={[remarkGfm]}>{t.content}</Markdown>
                  </div>
                )}
                {t.scope && <p className="mt-2 text-[11px] text-zinc-500">{t.scope}</p>}
              </div>
            </div>
          ))}
          {busy && (
            <div className="flex items-center gap-3 text-sm text-zinc-500">
              <span className="shrink-0">{agent.picture}</span>
              <Loader2 className="h-4 w-4 animate-spin" /> Reading their conversations…
            </div>
          )}
          <div ref={end} />
        </div>
      </div>
      <Composer value={draft} onChange={setDraft} onSend={() => void ask(draft)} busy={busy}
        placeholder="Ask anything about your visitors…" label="Ask about your visitors">
        It counts toward your daily allowance, like any of the agent’s turns.
      </Composer>
    </div>
  )
}

// ── Writing to one visitor ──

function VisitorPane({ st, agent, code, tick, onBack, onSent, onConversations, onOpen }: {
  st: PublicState
  agent: AgentLook
  code: Code
  tick: number
  onBack: () => void
  onSent: () => void
  onConversations: (codeId: string) => void
  onOpen: (sessionId: string) => void
}) {
  const name = codeName(code)
  const [thread, setThread] = useState<VisitorThread | null>(null)
  const [error, setError] = useState('')
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const [sent, setSent] = useState(0)
  const key = `${st.agent_ref}:${code.id}:${tick}:${sent}`
  const [answered, setAnswered] = useState('')
  const end = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    let live = true
    getThread(st.agent_ref, code.id)
      .then((t) => { if (live) { setThread(t); setError('') } })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : 'Couldn’t load this visitor') })
      .finally(() => { if (live) setAnswered(key) })
    return () => { live = false }
  }, [st.agent_ref, code.id, key])
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [thread?.messages.length])

  const send = async () => {
    const text = draft.trim()
    if (!text || busy) return
    setBusy(true)
    try {
      await sendToVisitor(st.agent_ref, code.id, text)
      setDraft('')
      setError('')
      setSent((n) => n + 1)
      onSent()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t send it')
    } finally {
      setBusy(false)
    }
  }

  const s = thread?.stats
  const active = code.status === 'active'
  return (
    <div className="flex h-full min-h-0 flex-col bg-zinc-950">
      <div className="flex items-center gap-3 border-b border-zinc-800 px-4 py-3 sm:px-6">
        <button type="button" onClick={onBack} aria-label="Back to the list"
          className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 md:hidden">
          <ArrowLeft className="h-4 w-4" />
        </button>
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-violet-600 text-xs font-semibold text-white" aria-hidden="true">
          {letters(name)}
        </span>
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-semibold text-zinc-100">{name}</div>
          <div className="truncate text-xs text-zinc-500">
            {code.last_seen_at ? `Last here ${seen(code.last_seen_at)}` : 'Hasn’t been here yet'}
            {s && ` · ${s.questions} ${s.questions === 1 ? 'question' : 'questions'} · ${s.conversations} ${s.conversations === 1 ? 'conversation' : 'conversations'}`}
            {s && s.files > 0 && ` · ${s.files} ${s.files === 1 ? 'file' : 'files'} made`}
          </div>
        </div>
        <button type="button" onClick={() => onConversations(code.id)}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-zinc-800 px-2.5 py-1.5 text-xs font-medium text-zinc-300 hover:bg-zinc-800 hover:text-zinc-100">
          <MessagesSquare className="h-3.5 w-3.5" /> Their chats
        </button>
      </div>

      <div className={`min-h-0 flex-1 overflow-y-auto px-4 py-6 transition-opacity sm:px-6 ${answered !== key && thread ? 'opacity-70' : ''}`}>
        <div className="mx-auto max-w-3xl space-y-6">
          {!thread ? (
            <div className="flex justify-center py-12 text-zinc-500">
              {error ? <p className="text-sm text-red-600 dark:text-red-400">{error}</p> : <Loader2 className="h-5 w-5 animate-spin" />}
            </div>
          ) : (
            <>
              {thread.recent.length > 0 && (
                <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-zinc-500">What they’ve been asking</h4>
                  <ul className="-mx-2 mt-2 space-y-0.5">
                    {thread.recent.map((q, i) => (
                      <li key={`${q.session_id}-${i}`}>
                        <button type="button" onClick={() => onOpen(q.session_id)}
                          className="flex w-full items-baseline gap-3 rounded-lg px-2 py-1.5 text-left hover:bg-zinc-800/50">
                          <span className="min-w-0 flex-1 line-clamp-2 text-[13px] text-zinc-200">{q.text}</span>
                          <span className="shrink-0 text-[11px] text-zinc-500">{seen(q.ts)}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              )}
              {thread.messages.length === 0 ? (
                <div className="flex flex-col items-center py-8 text-center">
                  <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
                    <UserRound className="h-5 w-5" />
                  </span>
                  <p className="mt-3 text-sm font-medium text-zinc-200">Write to {name}</p>
                  <p className="mt-1 max-w-sm text-xs leading-relaxed text-zinc-500">
                    Your message shows in their chat with {agent.name}, marked as from you. {agent.name} sees it too and takes it into account; it doesn’t reply on its own.
                  </p>
                </div>
              ) : (
                <div className="space-y-4">
                  {thread.messages.map((m) => (
                    <div key={m.id} className="flex flex-col items-end">
                      <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-violet-600 px-4 py-2.5 text-[14.5px] leading-relaxed text-white">{m.text}</div>
                      <div className="mt-1 flex max-w-full flex-wrap items-center justify-end gap-x-1.5 gap-y-0.5 text-[11px] text-zinc-500">
                        <span className="inline-flex items-center gap-1 whitespace-nowrap">
                          {m.delivered === 'live' ? <Check className="h-3 w-3" /> : <Clock className="h-3 w-3" />}
                          {m.delivered === 'live' ? 'Shown on their open page' : 'They’ll see it when they come back'}
                        </span>
                        <span aria-hidden="true">·</span>
                        <button type="button" onClick={() => onOpen(m.session_id)} className="min-w-0 max-w-[14rem] truncate hover:text-violet-600 hover:underline dark:hover:text-violet-300">
                          {m.title ? `in “${chatTitle(m.title)}”` : 'in a new chat'}
                        </button>
                        <span aria-hidden="true">·</span>
                        <span className="whitespace-nowrap">{seen(m.ts)}</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
              {error && <p role="alert" className="text-center text-xs text-red-600 dark:text-red-400">{error}</p>}
              <div ref={end} />
            </>
          )}
        </div>
      </div>

      {active ? (
        <Composer value={draft} onChange={setDraft} onSend={() => void send()} busy={busy}
          placeholder={`Write to ${name}…`} label={`Message to ${name}`}>
          Shows {thread ? (thread.target.session_id ? <>in their latest chat, “{chatTitle(thread.target.title)}”,</> : 'as a new chat,') : 'in their chat'}
          {' '}marked as from you. {agent.name} sees it too and doesn’t reply on its own.
        </Composer>
      ) : (
        <div className="border-t border-zinc-800 px-6 py-4 text-center text-xs text-zinc-500">
          This code is {code.status}: {name} can’t open the page, so there’s no one to write to.
        </div>
      )}
    </div>
  )
}

// ── The page ──

export function OwnerChatView({ st, agent, tick, onConversations, onOpen }: {
  st: PublicState
  agent: AgentLook
  tick: number
  /** Their conversations, in Conversations. */
  onConversations: (codeId: string) => void
  onOpen: (sessionId: string) => void
}) {
  const [picked, setPicked] = useState<Picked | null>(null)
  const [q, setQ] = useState('')
  const [threads, setThreads] = useState<ThreadSummary>({})
  const [sent, setSent] = useState(0)
  // The ask chat stays while the owner writes to visitors and back.
  const [turns, setTurns] = useState<Asked[]>([])
  const [days, setDays] = useState<ActivityWindow>(7)

  useEffect(() => {
    let live = true
    listThreads(st.agent_ref).then((t) => { if (live) setThreads(t.threads) }).catch(() => {})
    return () => { live = false }
  }, [st.agent_ref, tick, sent])

  // Visitors written to most lately first, then the ones here most lately.
  const codes = useMemo(() => {
    const needle = q.trim().toLowerCase()
    return st.codes
      .filter((c) => c.status === 'active' || threads[c.id])
      .filter((c) => !needle || codeName(c).toLowerCase().includes(needle))
      .sort((a, b) => (threads[b.id]?.last_ts || '').localeCompare(threads[a.id]?.last_ts || '')
        || (b.last_seen_at || '').localeCompare(a.last_seen_at || '') || codeName(a).localeCompare(codeName(b)))
  }, [st.codes, threads, q])

  const current = picked ?? { kind: 'ask' as const }
  const code = current.kind === 'visitor' ? st.codes.find((c) => c.id === current.code) : undefined
  const open = picked !== null   // on a phone: the list until something is picked

  return (
    <div className="grid h-full min-h-0 grid-cols-[minmax(0,1fr)] md:grid-cols-[minmax(18rem,22rem)_minmax(0,1fr)]">
      <div className={`min-h-0 flex-col border-zinc-800 md:flex md:border-r ${open ? 'hidden' : 'flex'}`}>
        <div className="border-b border-zinc-800 p-2">
          <button type="button" onClick={() => setPicked({ kind: 'ask' })} aria-current={current.kind === 'ask' ? 'true' : undefined}
            className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${current.kind === 'ask'
              ? 'bg-zinc-950 shadow-sm ring-1 ring-zinc-800' : 'hover:bg-zinc-800/40'}`}>
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-violet-600 text-white"><Sparkles className="h-4 w-4" /></span>
            <span className="min-w-0">
              <span className="block text-sm font-semibold text-zinc-100">Ask about your visitors</span>
              <span className="block truncate text-[12px] text-zinc-500">{agent.name} reads their conversations</span>
            </span>
          </button>
        </div>
        <div className="space-y-2 px-3 pb-1 pt-3">
          <div className="px-1 text-[11px] font-medium uppercase tracking-wide text-zinc-500">Write to a visitor</div>
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-600" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a visitor" aria-label="Find a visitor"
              className="w-full rounded-xl border border-zinc-700 bg-zinc-950 py-1.5 pl-8 pr-2.5 text-xs text-zinc-200 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none" />
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto">
          {codes.length === 0 ? (
            <p className="px-4 py-8 text-center text-xs text-zinc-500">{q ? 'No visitor by that name.' : 'No visitors yet — make codes under Visitors.'}</p>
          ) : (
            <ul className="space-y-0.5 p-2">
              {codes.map((c) => {
                const on = current.kind === 'visitor' && current.code === c.id
                const t = threads[c.id]
                const n = codeName(c)
                return (
                  <li key={c.id}>
                    <button type="button" onClick={() => setPicked({ kind: 'visitor', code: c.id })} aria-current={on ? 'true' : undefined}
                      className={`flex w-full gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${on ? 'bg-zinc-950 shadow-sm ring-1 ring-zinc-800' : 'hover:bg-zinc-800/40'}`}>
                      <span className={`mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${on ? 'bg-violet-600 text-white' : 'bg-zinc-800 text-zinc-300'}`} aria-hidden="true">
                        {letters(n)}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="flex items-baseline justify-between gap-2">
                          <span className="min-w-0 truncate text-sm font-semibold text-zinc-100">{n}</span>
                          <span className="shrink-0 text-[11px] text-zinc-500">{seen(t?.last_ts || c.last_seen_at)}</span>
                        </span>
                        <span className="mt-0.5 block truncate text-[13px] text-zinc-500">
                          {t ? <><span className="text-zinc-400">You:</span> {t.last_text}</> : c.last_seen_at ? 'No messages from you yet' : 'Hasn’t been here yet'}
                        </span>
                      </span>
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
        </div>
      </div>
      <div className={`min-h-0 ${open ? 'block' : 'hidden md:block'}`}>
        {current.kind === 'visitor' && code ? (
          <VisitorPane key={code.id} st={st} agent={agent} code={code} tick={tick} onBack={() => setPicked(null)}
            onSent={() => setSent((n) => n + 1)} onConversations={onConversations} onOpen={onOpen} />
        ) : (
          <div className="flex h-full min-h-0 flex-col">
            <button type="button" onClick={() => setPicked(null)}
              className="flex items-center gap-1.5 border-b border-zinc-800 px-4 py-2 text-xs text-zinc-400 md:hidden">
              <ArrowLeft className="h-3.5 w-3.5" /> Visitors
            </button>
            <div className="min-h-0 flex-1">
              <AskPane st={st} agent={agent} turns={turns} setTurns={setTurns} days={days} setDays={setDays} />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
