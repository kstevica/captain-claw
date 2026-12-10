import { useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { Check, Search, Sparkles, Square } from 'lucide-react'
import type { ReadJob } from '../../services/agentPreset'
import { fileLook, kTokens, plural } from './agentSetup'

// ── The read under way ───────────────────────────────────────────────
//
// One card for the read — which part of how many, the time, the tokens, who
// reads — and then the documents, one tile each and a compact list: read,
// reading now, still to read, or kept for search only. The read takes them
// in order, and a step's label names the documents it reads (agent_preset
// _pack: "a.md; b.md, Chapter 2"), so the ones before it are read.

type DocState = 'done' | 'now' | 'next' | 'search'

const clock = (ms: number) => {
  const s = Math.max(0, Math.floor(ms / 1000))
  return s >= 3600 ? `${Math.floor(s / 3600)}:${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
    : `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

/** Where each document is in the read. */
function docStates(docs: { key: string; name: string; read: boolean }[], job: ReadJob | null): Map<string, DocState> {
  const out = new Map<string, DocState>()
  const reading = docs.filter((d) => d.read)
  docs.filter((d) => !d.read).forEach((d) => out.set(d.key, 'search'))
  if (job?.phase === 'merging' || job?.state === 'done') {
    reading.forEach((d) => out.set(d.key, 'done'))
    return out
  }
  const parts = (job?.current || '').split('; ').map((p) => p.trim()).filter(Boolean)
  const now = (name: string) => parts.some((p) => p === name || p.startsWith(`${name}, `))
  const first = reading.findIndex((d) => now(d.name))
  reading.forEach((d, i) => out.set(d.key, now(d.name) ? 'now' : first >= 0 && i < first ? 'done' : 'next'))
  return out
}

const TILE: Record<DocState, string> = {
  done: 'bg-emerald-500',
  now: 'bg-violet-500 animate-pulse ring-2 ring-violet-500/30',
  next: 'bg-zinc-700',
  search: 'bg-sky-500/40',
}
const WORD: Record<DocState, string> = { done: 'Read', now: 'Reading now', next: 'To read', search: 'Search only' }

export function ReadingView({ job, docs, name, now, elapsed, onStop }: {
  job: ReadJob | null
  /** The documents, read or kept as knowledge only. */
  docs: { key: string; name: string; read: boolean }[]
  /** The agent being set up. */
  name: string
  now: number
  elapsed: number
  onStop: () => void
}) {
  const [show, setShow] = useState<DocState | 'all'>('all')
  const wait = job?.waiting
  const left = wait && 'until' in wait ? Math.max(0, Math.ceil(wait.until - now / 1000)) : 0
  const waitLine = !wait || (wait.why === 'pacing' && left < 3) ? ''
    : wait.why === 'waking' ? `Waking ${wait.name}…`
      : wait.why === 'pacing' ? `Taking it slowly so the provider's limits aren't hit — next part in ${left} s`
        : `${wait.model} is busy (a rate limit, or overloaded) — trying again in ${left} s`
  const merging = job?.phase === 'merging'
  const steps = job?.steps || 0
  const pct = merging ? 100 : steps ? Math.round((Math.max(0, (job?.step || 1) - 1) / steps) * 100) : 0
  const states = useMemo(() => docStates(docs, job), [docs, job])
  const count = (s: DocState) => docs.filter((d) => states.get(d.key) === s).length
  const tally: { id: DocState; n: number }[] = (['now', 'done', 'next', 'search'] as DocState[])
    .map((id) => ({ id, n: count(id) })).filter((t) => t.n > 0)
  const listed = show === 'all' ? docs : docs.filter((d) => states.get(d.key) === show)
  const nowReading = !merging && job?.current && job.current !== 'your instructions' ? job.current : ''

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto flex w-full max-w-3xl flex-col gap-4 px-4 py-6 wide:px-6 wide:py-8">
        {/* The read */}
        <section className="relative overflow-hidden rounded-2xl border border-violet-500/25 bg-gradient-to-br from-violet-500/[0.09] via-zinc-900 to-zinc-900 p-5">
          <span className="pointer-events-none absolute -right-16 -top-16 h-48 w-48 rounded-full bg-violet-500/10 blur-3xl" aria-hidden />
          <div className="relative flex items-start gap-4">
            <span className="relative hidden h-12 w-12 shrink-0 items-center justify-center sm:flex">
              <span className="absolute inset-0 animate-ping rounded-2xl bg-violet-500/15 [animation-duration:2s]" />
              <span className="relative flex h-12 w-12 items-center justify-center rounded-2xl bg-violet-600 text-white shadow-lg shadow-violet-600/30">
                <Sparkles className="h-5 w-5" />
              </span>
            </span>
            <div className="min-w-0 flex-1">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-violet-700 dark:text-violet-300">
                {merging ? 'Last step' : steps > 1 && job ? `Part ${job.step} of ${steps}` : 'Reading'}
              </p>
              <h4 className="mt-0.5 text-lg font-semibold tracking-tight text-zinc-100">
                {merging ? 'Putting the parts together' : `Reading ${name}'s material`}
              </h4>
              <p className="mt-0.5 text-sm text-zinc-500">
                {!job ? 'Starting…'
                  : merging ? 'Merging what each part found into one setup — duplicates out, conflicts flagged.'
                    : 'Pulling out rules, procedures, facts and terms.'}
              </p>
            </div>
            <button onClick={onStop}
              className="flex shrink-0 items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900/60 px-3 py-1.5 text-xs font-medium text-zinc-300 hover:bg-zinc-800">
              <Square className="h-3 w-3" /> Stop
            </button>
          </div>

          <div className="relative mt-5">
            <div className="h-2 overflow-hidden rounded-full bg-zinc-800" role="progressbar" aria-label="How far the read is"
              aria-valuemin={0} aria-valuemax={100} aria-valuenow={steps > 1 || merging ? pct : undefined}>
              {steps > 1 || merging
                ? <span className="block h-full rounded-full bg-gradient-to-r from-violet-600 to-fuchsia-500 transition-[width] duration-700"
                  style={{ width: `${Math.max(3, pct)}%` }} />
                : <span className="block h-full w-1/3 animate-pulse rounded-full bg-violet-500/70" />}
            </div>
            <div className="mt-3 grid grid-cols-3 gap-2 text-center">
              <Figure label="Time" value={clock(elapsed)} />
              <Figure label="Tokens so far" value={job && job.tokens > 0 ? kTokens(job.tokens) : '—'} />
              <Figure label="Done" value={steps > 1 || merging ? `${pct}%` : '—'} />
            </div>
          </div>

          {(nowReading || waitLine) && (
            <div className="relative mt-4 space-y-1.5">
              {nowReading && (
                <p className="flex items-start gap-2 rounded-xl bg-zinc-950/50 px-3 py-2 text-xs text-zinc-300 ring-1 ring-zinc-800">
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-violet-500" />
                  <span className="min-w-0"><span className="text-zinc-500">Now reading </span><span className="line-clamp-2 break-words">{nowReading}</span></span>
                </p>
              )}
              {waitLine && (
                <p className={`text-[11px] ${wait?.why === 'busy' ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`} role="status">{waitLine}</p>
              )}
            </div>
          )}
          <p className="relative mt-4 text-[11px] text-zinc-500">
            {job?.model ? `By ${job.model}${job.via === 'agent' ? `, ${name}'s own model` : ''}. ` : ''}
            You can close this: it keeps reading, and the bell tells you when it’s ready to review.
          </p>
        </section>

        {/* The documents */}
        {docs.length > 0 && (
          <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h5 className="text-sm font-semibold text-zinc-100">{plural(docs.length, 'document')}</h5>
              <div className="flex flex-wrap gap-1" role="radiogroup" aria-label="Show">
                {tally.length > 1 && (
                  <Chip on={show === 'all'} onClick={() => setShow('all')}>All</Chip>
                )}
                {tally.map((t) => (
                  <Chip key={t.id} on={show === t.id} onClick={() => setShow(show === t.id ? 'all' : t.id)}>
                    <span className={`h-2 w-2 rounded-sm ${TILE[t.id].split(' ')[0]}`} />{WORD[t.id]} <span className="tabular-nums opacity-60">{t.n}</span>
                  </Chip>
                ))}
              </div>
            </div>

            {/* One tile a document, in reading order: the whole read at a glance. */}
            {docs.length > 1 && (
              <div className="mt-3 flex flex-wrap gap-1" aria-hidden>
                {docs.map((d) => {
                  const s = states.get(d.key) ?? 'next'
                  return <span key={d.key} title={`${d.name} — ${WORD[s].toLowerCase()}`}
                    className={`h-2.5 w-2.5 rounded-[3px] transition-colors duration-500 ${TILE[s]}`} />
                })}
              </div>
            )}

            <ul className="mt-3 grid max-h-[22rem] grid-cols-1 gap-1 overflow-y-auto pr-1 sm:grid-cols-2">
              {listed.map((d) => {
                const s = states.get(d.key) ?? 'next'
                const look = fileLook(d.name)
                const Icon = look.icon
                return (
                  <li key={d.key} className={`flex items-center gap-2 rounded-lg px-2 py-1.5 ${s === 'now' ? 'bg-violet-500/10 ring-1 ring-violet-500/30' : ''}`}>
                    <span className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-md ${look.tone}`}><Icon className="h-3 w-3" /></span>
                    <span className={`min-w-0 flex-1 truncate text-xs ${s === 'next' ? 'text-zinc-500' : 'text-zinc-300'}`} title={d.name}>{d.name}</span>
                    {s === 'done' ? <Check className="h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-label="Read" />
                      : s === 'now' ? <span className="flex shrink-0 items-center gap-1 text-[10px] font-medium text-violet-700 dark:text-violet-300"><span className="h-1.5 w-1.5 animate-pulse rounded-full bg-violet-500" />now</span>
                        : s === 'search' ? <Search className="h-3 w-3 shrink-0 text-sky-600 dark:text-sky-400" aria-label="Search only" />
                          : <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-zinc-700" aria-label="To read" />}
                  </li>
                )
              })}
            </ul>
          </section>
        )}
      </div>
    </div>
  )
}

function Figure({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-zinc-950/40 px-2 py-2 ring-1 ring-zinc-800">
      <p className="font-mono text-sm font-semibold tabular-nums text-zinc-100">{value}</p>
      <p className="text-[10px] uppercase tracking-wider text-zinc-500">{label}</p>
    </div>
  )
}

function Chip({ on, onClick, children }: { on: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button role="radio" aria-checked={on} onClick={onClick}
      className={`flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 transition-colors ${on
        ? 'bg-zinc-800 text-zinc-100 ring-zinc-600' : 'text-zinc-500 ring-zinc-800 hover:text-zinc-300'}`}>
      {children}
    </button>
  )
}
