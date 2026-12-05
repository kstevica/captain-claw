// The agent's question (or approval card) for the visitor, docked above the
// message box while its turn waits on the answer. A single pick-one or
// yes/no question answers with one tap; anything else has Send. "Skip" tells
// the agent the visitor chose not to answer.

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Check, MessageCircleQuestion, ShieldCheck } from 'lucide-react'
import type { AskQuestion, OpenAsk } from './api'
import {
  DENY, DENY_VALUE, isSuggested, oneTap, problemOf, replyAsk, sendable, startOf, suggestedText,
  suggestedValue, timeLeft, useAsks, type Answer,
} from './askActions'
import { useStore } from './store'
import { Spinner } from './ui'

const fieldCls = 'w-full rounded-2xl bg-pub-raised px-4 py-3 text-[15px] leading-relaxed text-pub-ink outline-none ring-1 ring-pub-line transition placeholder:text-pub-faint focus:ring-2 focus:ring-pub-accent'
const TEXT_INPUT: Record<string, string> = { email: 'email', uri: 'url', date: 'date', 'date-time': 'datetime-local' }

export function AskDock() {
  const ask = useAsks((s) => s.asks[0])
  const more = useAsks((s) => Math.max(0, s.asks.length - 1))
  if (!ask) return null
  return <AskCard key={ask.id} ask={ask} more={more} />
}

function useCountdown(start: number): number {
  const [left, setLeft] = useState(start)
  useEffect(() => {
    const t = window.setInterval(() => setLeft((s) => Math.max(0, s - 1)), 1000)
    return () => window.clearInterval(t)
  }, [])
  return left
}

function AskCard({ ask, more }: { ask: OpenAsk; more: number }) {
  const pageTitle = useStore((s) => s.page?.title || '')
  const who = ask.title || pageTitle || 'The agent'
  const left = useCountdown(ask.seconds_left)
  const approval = ask.source === 'approval' && ask.questions.length === 1
  const Icon = approval ? ShieldCheck : MessageCircleQuestion
  const box = useRef<HTMLElement | null>(null)
  // On a computer the first box takes the focus (on a phone that would put
  // the keyboard over the card).
  useEffect(() => {
    if (window.matchMedia('(pointer: fine)').matches) {
      box.current?.querySelector<HTMLElement>('input, textarea')?.focus({ preventScroll: true })
    }
  }, [])
  const header = (
    <div className="mb-3 flex items-center gap-2.5">
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-pub-accent-soft text-pub-accent-text">
        <Icon size={16} aria-hidden="true" />
      </span>
      <div className="min-w-0 flex-1 text-[13px] leading-tight">
        <div className="truncate font-semibold text-pub-ink">
          {approval ? `${who} asks before it goes on` : `${who} needs your answer`}
        </div>
        <div className="text-pub-faint" aria-live="off">
          {timeLeft(left, approval ? 'decide' : 'answer')}{more > 0 && ` · ${more} more after this`}
        </div>
      </div>
    </div>
  )
  return (
    <section ref={box} aria-label={approval ? `${who} asks before it goes on` : `${who} has a question`}
      className="pub-rise mb-2 flex max-h-[min(68vh,34rem)] flex-col overflow-hidden rounded-[24px] bg-pub-surface shadow-[var(--pub-shadow)] ring-1 ring-pub-accent/40">
      {approval ? <ApprovalBody ask={ask} header={header} /> : <QuestionsBody ask={ask} header={header} />}
    </section>
  )
}

const scrollCls = 'pub-scroll min-h-0 flex-1 overflow-y-auto px-4 pt-4 pb-3 sm:px-5'
const footCls = 'shrink-0 border-t border-pub-line px-4 py-3 sm:px-5'


function ErrorLine({ text }: { text: string }) {
  return text ? <p role="alert" className="mt-3 rounded-xl bg-pub-danger/10 px-3 py-2 text-[13px] text-pub-danger">{text}</p> : null
}

function ApprovalBody({ ask, header }: { ask: OpenAsk; header: ReactNode }) {
  const q = ask.questions[0]
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const pick = async (choice: string) => {
    setBusy(choice)
    setError('')
    try {
      await replyAsk(ask.id, { answers: { [q.id]: choice } })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t send that.')
      setBusy('')
    }
  }
  const choices = q.choices || []
  const allows = choices.filter((c) => c !== DENY_VALUE)
  const summary = ask.detail?.summary || q.help || ''
  return (
    <>
      <div className={scrollCls}>
        {header}
        <p className="text-[16px] font-semibold leading-snug text-pub-ink">{q.question}</p>
        {summary && (
          <div className="mt-3 whitespace-pre-wrap break-words rounded-2xl bg-pub-raised px-4 py-3 text-[14px] leading-relaxed text-pub-ink">
            {summary}
          </div>
        )}
        <ErrorLine text={error} />
        <p className="mt-3 text-xs leading-relaxed text-pub-faint">
          Not allowing it stops this step; the agent tells you what it was about to do.
        </p>
      </div>
      <div className={`${footCls} flex flex-col gap-2 sm:flex-row sm:flex-wrap`}>
        {allows.map((c, i) => (
          <button key={c} type="button" onClick={() => void pick(c)} disabled={!!busy}
            className={`inline-flex h-11 items-center justify-center gap-2 rounded-2xl px-5 text-[14px] font-semibold transition active:scale-[.98] disabled:opacity-50 ${i === 0
              ? 'bg-pub-accent text-pub-accent-ink hover:brightness-110' : 'text-pub-ink ring-1 ring-pub-line hover:bg-pub-hover'}`}>
            {busy === c ? <Spinner size={16} /> : i === 0 ? <Check size={16} aria-hidden="true" /> : null}{c}
          </button>
        ))}
        {choices.includes(DENY_VALUE) && (
          <button type="button" onClick={() => void pick(DENY_VALUE)} disabled={!!busy}
            className="inline-flex h-11 items-center justify-center gap-2 rounded-2xl px-5 text-[14px] font-medium text-pub-soft transition hover:bg-pub-hover hover:text-pub-ink disabled:opacity-50 sm:ml-auto">
            {busy === DENY_VALUE && <Spinner size={16} />}{DENY}
          </button>
        )}
      </div>
    </>
  )
}

function QuestionsBody({ ask, header }: { ask: OpenAsk; header: ReactNode }) {
  const [values, setValues] = useState<Record<string, Answer>>(() =>
    Object.fromEntries(ask.questions.map((q) => [q.id, startOf(q)])))
  const [busy, setBusy] = useState<'' | 'send' | 'skip' | string>('')
  const [error, setError] = useState('')
  const tap = useMemo(() => oneTap(ask.questions), [ask.questions])
  const blocked = ask.questions.some((q) => problemOf(q, values[q.id]))

  const send = async (now: Record<string, Answer>, mark = 'send') => {
    setBusy(mark)
    setError('')
    try {
      await replyAsk(ask.id, { answers: sendable(ask.questions, now) })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t send that.')
      setBusy('')
    }
  }
  const skip = async () => {
    setBusy('skip')
    setError('')
    try {
      await replyAsk(ask.id, { declined: true })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t send that.')
      setBusy('')
    }
  }
  const change = (q: AskQuestion) => (v: Answer) => {
    const now = { ...values, [q.id]: v }
    setValues(now)
    if (tap) void send(now, `pick:${String(v)}`)
  }

  return (
    <form className="flex min-h-0 flex-1 flex-col" onSubmit={(e) => { e.preventDefault(); if (!blocked && !busy) void send(values) }}>
      <div className={scrollCls}>
        {header}
        <div className="space-y-5">
          {ask.questions.map((q) => (
            <Field key={q.id} q={q} value={values[q.id]} onChange={change(q)} busy={busy} solo={ask.questions.length === 1} />
          ))}
        </div>
        <ErrorLine text={error} />
      </div>
      <div className={`${footCls} flex items-center justify-between gap-2`}>
        <button type="button" onClick={() => void skip()} disabled={!!busy}
          className="-ml-2 inline-flex h-10 items-center gap-2 rounded-2xl px-3 text-[14px] font-medium text-pub-soft transition hover:bg-pub-hover hover:text-pub-ink disabled:opacity-50">
          {busy === 'skip' && <Spinner size={15} />}Skip
        </button>
        <span className="hidden flex-1 text-xs text-pub-faint sm:block">Never type a password here.</span>
        {!tap && (
          <button type="submit" disabled={blocked || !!busy}
            className="inline-flex h-11 items-center justify-center gap-2 rounded-2xl bg-pub-accent px-6 text-[14px] font-semibold text-pub-accent-ink transition hover:brightness-110 active:scale-[.98] disabled:opacity-45">
            {busy === 'send' ? <Spinner size={16} /> : null}Send answer
          </button>
        )}
      </div>
    </form>
  )
}

function Field({ q, value, onChange, busy, solo }: {
  q: AskQuestion; value: Answer; onChange: (v: Answer) => void; busy: string; solo: boolean
}) {
  const problem = problemOf(q, value)
  const labelId = `ask-q-${q.id}`
  const suggestion = suggestedValue(q)
  const empty = value === null || value === '' || (Array.isArray(value) && !value.length)
  const offerSuggestion = suggestion !== null && empty && (q.kind === 'text' || q.kind === 'number' || q.kind === 'multiple')
  return (
    <div>
      <p id={labelId} className={`${solo ? 'text-[16px]' : 'text-[15px]'} font-semibold leading-snug text-pub-ink`}>
        {q.question}{q.optional && <span className="font-normal text-pub-faint"> (optional)</span>}
      </p>
      {q.help && <p className="mt-0.5 text-[13px] leading-relaxed text-pub-soft">{q.help}</p>}
      <div className="mt-2.5">
        {q.kind === 'choice' || q.kind === 'confirm' ? (
          <Pills q={q} value={value} onChange={onChange} busy={busy} labelId={labelId} />
        ) : q.kind === 'multiple' ? (
          <Pills q={q} value={value} onChange={onChange} busy={busy} labelId={labelId} multiple />
        ) : q.kind === 'number' ? (
          <input className={fieldCls} type="text" inputMode={q.integer ? 'numeric' : 'decimal'} autoComplete="off"
            aria-labelledby={labelId} value={String(value ?? '')} onChange={(e) => onChange(e.target.value)}
            placeholder={q.min_value !== undefined && q.max_value !== undefined ? `${q.min_value}–${q.max_value}` : 'A number'} />
        ) : (q.lines ?? 1) > 1 ? (
          <textarea className={`${fieldCls} resize-y`} rows={Math.min(8, Math.max(3, q.lines ?? 3))} maxLength={q.max_length ?? 4000}
            aria-labelledby={labelId} value={String(value ?? '')} onChange={(e) => onChange(e.target.value)} placeholder="Type your answer" />
        ) : (
          <input className={fieldCls} type={TEXT_INPUT[q.format ?? ''] ?? 'text'} maxLength={q.max_length ?? 4000} autoComplete="off"
            aria-labelledby={labelId} value={String(value ?? '')} onChange={(e) => onChange(e.target.value)} placeholder="Type your answer" />
        )}
      </div>
      {offerSuggestion && (
        <button type="button" onClick={() => onChange(suggestion)}
          className="mt-2 inline-flex max-w-full items-center gap-1.5 rounded-full bg-pub-accent-soft px-3 py-1 text-[13px] font-medium text-pub-accent-text hover:brightness-105">
          <span className="truncate">Use “{suggestedText(q)}”</span>
        </button>
      )}
      {offerSuggestion && q.suggested_from && <span className="ml-2 text-xs text-pub-faint">{q.suggested_from}</span>}
      {problem && problem !== 'required' && <p className="mt-1.5 text-[13px] text-pub-danger">{problem}</p>}
      {q.kind === 'multiple' && (
        <p className="mt-1.5 text-xs text-pub-faint">
          {q.min === q.max ? `Pick ${q.min}.` : `Pick ${q.min ?? 0}${q.max !== undefined ? `–${q.max}` : ' or more'}.`}
        </p>
      )}
    </div>
  )
}

function Pills({ q, value, onChange, busy, labelId, multiple = false }: {
  q: AskQuestion; value: Answer; onChange: (v: Answer) => void; busy: string; labelId: string; multiple?: boolean
}) {
  const options: { label: string; value: string | boolean }[] = q.kind === 'confirm'
    ? [{ label: 'Yes', value: true }, { label: 'No', value: false }]
    : (q.choices || []).map((c) => ({ label: c, value: c }))
  const chosen = (v: string | boolean) => multiple ? Array.isArray(value) && value.includes(v as string) : value === v
  return (
    <div role={multiple ? 'group' : 'radiogroup'} aria-labelledby={labelId} className="flex flex-wrap gap-2">
      {options.map((o) => {
        const on = chosen(o.value)
        const sending = busy === `pick:${String(o.value)}`
        return (
          <button key={String(o.value)} type="button" role={multiple ? 'checkbox' : 'radio'} aria-checked={on}
            disabled={!!busy}
            onClick={() => {
              if (!multiple) return onChange(o.value)
              const now = Array.isArray(value) ? value : []
              onChange(on ? now.filter((x) => x !== o.value) : [...now, o.value as string])
            }}
            className={`inline-flex min-h-11 max-w-full items-center gap-2 rounded-2xl px-4 py-2 text-left text-[14px] font-medium transition active:scale-[.98] disabled:cursor-default ${on
              ? 'bg-pub-accent-soft text-pub-accent-text ring-2 ring-pub-accent'
              : 'text-pub-ink ring-1 ring-pub-line hover:bg-pub-hover hover:ring-pub-accent/50'} ${busy && !sending && !on ? 'opacity-50' : ''}`}>
            {sending ? <Spinner size={15} /> : multiple && (
              <span className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-[5px] ring-1 ${on ? 'bg-pub-accent text-pub-accent-ink ring-pub-accent' : 'ring-pub-line'}`}>
                {on && <Check size={12} strokeWidth={3} aria-hidden="true" />}
              </span>
            )}
            <span className="min-w-0 break-words">{o.label}</span>
            {isSuggested(q, o.value) && !on && (
              <span className="shrink-0 rounded-full bg-pub-accent-soft px-2 text-[11px] font-semibold leading-5 text-pub-accent-text">suggested</span>
            )}
          </button>
        )
      })}
    </div>
  )
}
