// The Public console's Conversations: every visitor's chats with the agent,
// last active first — one visitor's, or those whose questions hold a word —
// and one read whole, as the visitor's page showed it: their messages, the
// agent's steps with the tools each used, its replies and the files it made.
// Visitors are told on their page that the agent's owner can see them.

import { useEffect, useMemo, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  ArrowLeft, CalendarClock, Check, ChevronRight, FileText, Loader2, MessagesSquare, Paperclip, RotateCcw, Search,
  UserRound, Wrench, X,
} from 'lucide-react'
import {
  getConversation, listConversations, type ConversationList, type PublicState, type Transcript, type TranscriptItem,
} from '../../services/publicAgents'
import { Button } from '../console/parts'
import { seen } from './when'

function when(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const sameYear = d.getFullYear() === new Date().getFullYear()
  return d.toLocaleString(undefined, {
    day: 'numeric', month: 'short', ...(sameYear ? {} : { year: 'numeric' }), hour: '2-digit', minute: '2-digit',
  })
}

/** A visitor's name in the list: the code's label, or the name they gave. */
function codeName(c: PublicState['codes'][number]): string {
  return c.label || c.name || `Visitor ${c.id.slice(0, 6)}`
}

function FileChips({ files, icon: Icon = FileText }: { files: string[]; icon?: typeof FileText }) {
  if (!files.length) return null
  return (
    <ul className="mt-2 flex flex-wrap gap-1.5">
      {files.map((f) => (
        <li key={f} className="inline-flex max-w-full items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-950/60 px-2 py-1 text-[11px] text-zinc-300">
          <Icon className="h-3 w-3 shrink-0 text-zinc-500" /><span className="truncate">{f}</span>
        </li>
      ))}
    </ul>
  )
}

function Step({ item }: { item: Extract<TranscriptItem, { kind: 'step' }> }) {
  const names = [...new Set(item.tools.map((t) => t.name))]
  const failed = item.tools.some((t) => !t.ok)
  return (
    <details className="group max-w-[85%] rounded-xl border border-zinc-800 bg-zinc-950/40 text-xs">
      <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-1.5 text-zinc-400 hover:text-zinc-200 [&::-webkit-details-marker]:hidden">
        <ChevronRight className="h-3 w-3 shrink-0 transition-transform group-open:rotate-90" />
        <Wrench className="h-3 w-3 shrink-0 text-zinc-500" />
        <span className="min-w-0 truncate">
          {item.text ? <span className="text-zinc-300">{item.text}</span> : null}
          {item.text ? <span className="text-zinc-600"> · </span> : null}
          <span className="font-mono">{names.join(', ')}</span>
        </span>
        {failed && <span className="ml-auto shrink-0 rounded bg-amber-500/10 px-1.5 text-[10px] text-amber-700 dark:text-amber-300">a step failed</span>}
      </summary>
      <ul className="space-y-1 border-t border-zinc-800 px-3 py-2">
        {item.tools.map((t, i) => (
          <li key={i} className="flex items-start gap-2">
            {t.ok
              ? <Check className="mt-0.5 h-3 w-3 shrink-0 text-emerald-600 dark:text-emerald-400" aria-label="Worked" />
              : <X className="mt-0.5 h-3 w-3 shrink-0 text-amber-600 dark:text-amber-400" aria-label="Failed" />}
            <span className="min-w-0">
              <span className="font-mono text-zinc-300">{t.name}</span>
              {t.summary && <span className="block break-words font-mono text-[11px] text-zinc-500">{t.summary}</span>}
            </span>
          </li>
        ))}
      </ul>
    </details>
  )
}

function TranscriptPane({ agentRef, id, onBack, onVisitor }: {
  agentRef: string
  id: string
  onBack: () => void
  onVisitor: (codeId: string) => void
}) {
  const [again, setAgain] = useState(0)
  const key = `${agentRef}:${id}:${again}`
  const [got, setGot] = useState<{ key: string; t?: Transcript; error?: string } | null>(null)
  const t = got?.key === key ? got.t ?? null : null
  const error = got?.key === key ? got.error ?? '' : ''

  useEffect(() => {
    let live = true
    getConversation(agentRef, id)
      .then((x) => { if (live) setGot({ key, t: x }) })
      .catch((e) => { if (live) setGot({ key, error: e instanceof Error ? e.message : 'Couldn’t open the conversation' }) })
    return () => { live = false }
  }, [agentRef, id, key])

  if (!t) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 text-sm text-zinc-500">
        {error ? (
          <>
            <p className="text-red-600 dark:text-red-400">{error}</p>
            <Button icon={RotateCcw} onClick={() => setAgain((n) => n + 1)}>Try again</Button>
          </>
        ) : <Loader2 className="h-5 w-5 animate-spin" />}
      </div>
    )
  }

  // A line with the day above a visitor's first message of each day.
  const days = t.items.map((it) => (it.kind === 'user' && it.ts ? new Date(it.ts).toDateString() : ''))
  const divides = days.map((d, i) => !!d && !days.slice(0, i).some((p) => p === d))
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex items-center gap-2 border-b border-zinc-800 px-4 py-3">
        <button type="button" onClick={onBack} aria-label="Back to the list" title="Back to the list"
          className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 md:hidden">
          <ArrowLeft className="h-4 w-4" />
        </button>
        <div className="min-w-0 flex-1">
          <button type="button" onClick={() => onVisitor(t.visitor.code_id)} title="All their conversations"
            className="inline-flex max-w-full items-center gap-1.5 text-sm font-semibold text-zinc-100 hover:text-violet-600 dark:hover:text-violet-300">
            <UserRound className="h-3.5 w-3.5 shrink-0" /><span className="truncate">{t.visitor.name}</span>
          </button>
          <div className="truncate text-[11px] text-zinc-500">
            {when(t.started)}{t.last && t.last !== t.started ? ` – ${when(t.last)}` : ''}
          </div>
        </div>
      </div>
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-4 py-4">
        {t.items.length === 0 && <p className="py-10 text-center text-xs text-zinc-500">Nothing was said here yet.</p>}
        {t.items.map((it, i) => {
          const divider = divides[i]
          return (
            <div key={i}>
              {divider && (
                <div className="my-2 flex items-center gap-3 text-[10px] font-medium uppercase tracking-wide text-zinc-500">
                  <span className="h-px flex-1 bg-zinc-800" />
                  {new Date(it.ts).toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' })}
                  <span className="h-px flex-1 bg-zinc-800" />
                </div>
              )}
              {it.kind === 'user' ? (
                <div className="flex flex-col items-end">
                  <div className="max-w-[85%] rounded-2xl rounded-br-md border border-violet-500/20 bg-violet-500/10 px-3.5 py-2">
                    {it.scheduled && (
                      <div className="mb-1 inline-flex items-center gap-1 text-[10px] font-medium text-violet-700 dark:text-violet-300">
                        <CalendarClock className="h-3 w-3" />Scheduled task
                      </div>
                    )}
                    {it.text && <p className="whitespace-pre-wrap break-words text-sm text-zinc-100">{it.scheduled ? it.text.replace(/^⏰ Scheduled task:\s*/, '') : it.text}</p>}
                    <FileChips files={it.files} icon={Paperclip} />
                  </div>
                  {it.ts && <span className="mt-0.5 text-[10px] text-zinc-500">{new Date(it.ts).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}</span>}
                </div>
              ) : it.kind === 'step' ? (
                <Step item={it} />
              ) : (
                <div className="max-w-[92%] rounded-2xl rounded-bl-md border border-zinc-800 bg-zinc-900/60 px-3.5 py-2.5">
                  {it.text && (
                    <div className="fd-markdown break-words text-sm leading-relaxed text-zinc-200 [&_ol]:list-decimal [&_ul]:list-disc">
                      <Markdown remarkPlugins={[remarkGfm]}>{it.text}</Markdown>
                    </div>
                  )}
                  <FileChips files={it.files} />
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function ConversationsView({ st, tick, code, openId, onCode, onOpen }: {
  st: PublicState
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
  const [list, setList] = useState<ConversationList | null>(null)
  const [error, setError] = useState('')
  const key = `${st.agent_ref}:${code}:${query}:${tick}`
  const [answered, setAnswered] = useState('')
  const loading = answered !== key

  useEffect(() => {
    const id = window.setTimeout(() => setQuery(q.trim()), 300)
    return () => window.clearTimeout(id)
  }, [q])

  useEffect(() => {
    let live = true
    listConversations(st.agent_ref, { code, q: query })
      .then((l) => { if (live) { setList(l); setError('') } })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : 'Couldn’t load the conversations') })
      .finally(() => { if (live) setAnswered(key) })
    return () => { live = false }
  }, [st.agent_ref, code, query, key])

  const codes = useMemo(() => [...st.codes].sort((a, b) => codeName(a).localeCompare(codeName(b))), [st.codes])
  const rows = list?.conversations || []

  return (
    <div className="grid h-full min-h-0 md:grid-cols-[minmax(17rem,22rem)_minmax(0,1fr)]">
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
        </div>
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
              {query ? 'No conversation has those words.' : code ? 'This visitor hasn’t chatted yet.' : 'No visitor has chatted yet.'}
            </p>
          ) : (
            <ul className="divide-y divide-zinc-800/70">
              {rows.map((r) => {
                const on = r.id === openId
                return (
                  <li key={r.id}>
                    <button type="button" onClick={() => onOpen(r.id)} aria-current={on ? 'true' : undefined}
                      className={`block w-full px-4 py-2.5 text-left transition-colors ${on ? 'bg-violet-500/10' : 'hover:bg-zinc-800/40'}`}>
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="min-w-0 truncate text-xs font-medium text-zinc-300">{r.visitor.name}</span>
                        <span className="shrink-0 text-[10px] text-zinc-500">{seen(r.last)}</span>
                      </div>
                      <div className="mt-0.5 line-clamp-2 text-sm text-zinc-100">{r.title || 'Untitled'}</div>
                      <div className="mt-1 flex flex-wrap items-center gap-x-2.5 text-[11px] text-zinc-500">
                        <span>{r.questions} {r.questions === 1 ? 'question' : 'questions'}</span>
                        {r.scheduled > 0 && <span className="inline-flex items-center gap-1"><CalendarClock className="h-3 w-3" />{r.scheduled}</span>}
                        {r.files > 0 && <span className="inline-flex items-center gap-1"><FileText className="h-3 w-3" />{r.files}</span>}
                      </div>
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
          <TranscriptPane key={`${openId}:${tick}`} agentRef={st.agent_ref} id={openId} onBack={() => onOpen('')}
            onVisitor={(c) => { onCode(c); onOpen('') }} />
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center">
            <MessagesSquare className="h-6 w-6 text-zinc-600" />
            <p className="text-sm text-zinc-400">Pick a conversation to read it</p>
            <p className="max-w-xs text-xs text-zinc-500">You see what the visitor saw: their messages, the agent’s steps and replies, and the files it made.</p>
          </div>
        )}
      </div>
    </div>
  )
}
