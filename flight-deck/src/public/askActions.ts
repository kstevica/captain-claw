// The agent's questions and approval cards for the visitor (its ask_user
// tool; approvals.py): one long poll on /fd/public/a/<slug>/asks while the
// chat is open, which answers as soon as one opens or closes. The card
// (asks.tsx) shows the first; the agent's turn waits on the answer.

import { create } from 'zustand'
import { useEffect } from 'react'
import { answerAsk, listAsks, type ApiError, type AskQuestion, type OpenAsk } from './api'
import { freshToken, renewSession } from './store'

export type Answer = string | string[] | boolean | null

export const DENY = 'Don’t allow'
/** approvals.py's own spelling (a straight apostrophe), as the card sends it. */
export const DENY_VALUE = "Don't allow"

export const useAsks = create<{ asks: OpenAsk[] }>(() => ({ asks: [] }))

const POLL_WAIT_S = 25

/** Keep the visitor's open questions current while the chat is mounted. */
export function useAskPoll(enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return
    let alive = true
    const ctl = new AbortController()
    const pause = (ms: number) => new Promise((res) => setTimeout(res, ms))
    void (async () => {
      let fails = 0
      while (alive) {
        try {
          const known = useAsks.getState().asks.map((a) => a.id)
          const r = await listAsks(await freshToken(), known, POLL_WAIT_S, ctl.signal)
          if (!alive) return
          fails = 0
          useAsks.setState({ asks: r.asks })
        } catch (e) {
          if (!alive) return
          const err = e as ApiError
          if (err.status === 401 && !(await renewSession())) return
          fails += 1
          await pause(Math.min(30_000, 1500 * 2 ** Math.min(fails, 5)))
        }
      }
    })()
    return () => { alive = false; ctl.abort(); useAsks.setState({ asks: [] }) }
  }, [enabled])
}

/** Send the visitor's reply; the card goes at once (the poll agrees later). */
export async function replyAsk(id: string, reply: { answers: Record<string, unknown> } | { declined: true }): Promise<void> {
  try {
    await answerAsk(await freshToken(), id, reply)
  } catch (e) {
    const err = e as ApiError
    // Gone already (answered elsewhere, out of time): nothing left to answer.
    if (err.status !== 404) throw new Error(err.message || 'Couldn’t send that. Try again.')
  }
  useAsks.setState({ asks: useAsks.getState().asks.filter((a) => a.id !== id) })
}

export function startOf(q: AskQuestion): Answer {
  if (q.default !== undefined && q.default !== null) {
    return q.kind === 'number' ? String(q.default) : q.default as Answer
  }
  return q.kind === 'multiple' ? [] : q.kind === 'text' || q.kind === 'number' ? '' : null
}

function numberProblem(q: AskQuestion, raw: string): string {
  const n = Number(raw)
  if (!Number.isFinite(n)) return 'Type a number.'
  if (q.integer && !Number.isInteger(n)) return 'Type a whole number.'
  if (q.min_value !== undefined && n < q.min_value) return `At least ${q.min_value}.`
  if (q.max_value !== undefined && n > q.max_value) return `At most ${q.max_value}.`
  return ''
}

/** What still stops the answer going: '' when it's fine. A missing answer
 *  is "required" (not shown as a mistake); a wrong one says what's wrong. */
export function problemOf(q: AskQuestion, v: Answer): string {
  if (q.kind === 'number') {
    const raw = String(v ?? '').trim()
    if (!raw) return q.optional ? '' : 'required'
    return numberProblem(q, raw)
  }
  if (q.kind === 'text') {
    const text = String(v ?? '')
    if (!text.trim()) return q.optional ? '' : 'required'
    if (q.min_length !== undefined && text.length < q.min_length) return `At least ${q.min_length} characters.`
    return ''
  }
  if (q.kind === 'multiple') {
    const n = Array.isArray(v) ? v.length : 0
    const low = q.min ?? (q.optional ? 0 : 1)
    if (n < low) return n ? `Pick at least ${low}.` : 'required'
    if (q.max !== undefined && n > q.max) return `Pick at most ${q.max}.`
    return ''
  }
  return !q.optional && (v === null || v === undefined) ? 'required' : ''
}

/** Answers as Flight Deck takes them: a number as a number, an empty
 *  optional one left out. */
export function sendable(questions: AskQuestion[], values: Record<string, Answer>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const q of questions) {
    const v = values[q.id]
    if (q.kind === 'number') {
      const raw = String(v ?? '').trim()
      if (raw) out[q.id] = Number(raw)
    } else {
      out[q.id] = v
    }
  }
  return out
}

/** One tap answers it: a single yes/no or pick-one question. */
export function oneTap(questions: AskQuestion[]): boolean {
  return questions.length === 1 && (questions[0].kind === 'choice' || questions[0].kind === 'confirm')
}

/** The asker's suggested answer, as the field holds it. */
export function suggestedValue(q: AskQuestion): Answer {
  const s = q.suggested
  if (s === undefined || s === null) return null
  return q.kind === 'number' ? String(s) : s as Answer
}

export function suggestedText(q: AskQuestion): string {
  const s = q.suggested
  if (s === true) return 'Yes'
  if (s === false) return 'No'
  return Array.isArray(s) ? s.join(', ') : String(s ?? '')
}

export function isSuggested(q: AskQuestion, choice: string | boolean): boolean {
  return Array.isArray(q.suggested) ? q.suggested.includes(choice) : q.suggested === choice
}

export function timeLeft(seconds: number, verb = 'answer'): string {
  if (seconds <= 0) return 'Time’s up'
  const mins = Math.floor(seconds / 60)
  return mins >= 1 ? `${mins} min to ${verb}` : `${seconds} s to ${verb}`
}
