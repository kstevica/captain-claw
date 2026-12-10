import { useMemo, useState } from 'react'
import {
  AlertTriangle, BookOpen, Check, CheckCircle2, CircleDashed, Clock, Cpu, GraduationCap, Layers, LineChart as LineChartIcon,
  Loader2, Play, RotateCcw, Square, Target, Zap,
} from 'lucide-react'
import type { ExamLoop, ExamOverview, LoopOverview, LoopRound, Retest } from '../../services/agentExam'
import { Legend, LineChart } from './examCharts'
import { VIZ, duration, kTokens, plural, scoreBar, scoreTone, when, withinLimits } from './examFormat'
import { Meta, ScoreRing } from './examParts'

// ── Exam loops: exams one after another, taught between them ──────────
//
// The form (LoopForm) picks how many rounds, how many questions in each,
// whether every answer that isn't right is taught (as "Teach it this" does),
// whether the taught ones — or all — are asked again to see if the teaching
// stuck, and a score to stop at. The loop's panel (LoopPanel) follows it round
// by round and opens any round's exams.

const ROUND_CHOICES = [2, 5, 10, 20, 50]
const COUNT_CHOICES = [5, 10, 20, 30, 60]
const TARGETS = [0, 80, 90, 95, 100]
/** Rounds listed before "Show all". */
const ROUNDS_SHOWN = 10

export interface LoopSettings {
  rounds: number
  count: number
  teach: boolean
  retest: Retest
  target: number
}

/** About what a loop takes: its questions, tokens and time — asking again the taught ones as many as its last exam got wrong. */
function estimate(s: LoopSettings, loops: LoopOverview | null, perQuestion: number) {
  const fresh = s.rounds * s.count
  const wrong = loops?.last_pct != null ? Math.max(0.1, 1 - loops.last_pct / 100) : 0.5
  const again = s.retest === 'all' ? fresh : s.retest === 'taught' && s.teach ? Math.round(fresh * wrong) : 0
  const questions = fresh + again
  const tokens = questions * (loops?.per_question || perQuestion)
  const seconds = loops?.seconds_per_question ? questions * loops.seconds_per_question : 0
  return { fresh, again, questions, tokens, seconds }
}

export function LoopForm({ settings, setSettings, sections, overview, loops }: {
  settings: LoopSettings
  setSettings: (s: LoopSettings) => void
  /** Sections the picked documents have to ask about: the most questions a round can have. */
  sections: number
  overview: ExamOverview
  loops: LoopOverview | null
}) {
  const set = (patch: Partial<LoopSettings>) => setSettings({ ...settings, ...patch })
  const lim = loops?.limits
  const roundChoices = ROUND_CHOICES.filter((n) => !lim || n <= lim.rounds)
  const countChoices = COUNT_CHOICES.filter((n) => !lim || n <= lim.count)
  const most = Math.min(overview.max_count ?? 120, sections, lim?.count ?? Infinity)
  const est = estimate(withinLimits(settings, lim, most), loops, overview.per_question)
  const left = loops?.training?.tokens.remaining ?? null
  const chip = (on: boolean, disabled = false) => `rounded-xl border px-3 py-2 text-sm font-semibold tabular-nums transition-colors ${disabled
    ? 'cursor-not-allowed border-zinc-800 text-zinc-600' : on ? 'border-violet-500 bg-violet-500/10 text-zinc-100 ring-1 ring-violet-500/40'
      : 'border-zinc-800 text-zinc-300 hover:border-zinc-700 hover:bg-zinc-800/50'}`
  return (
    <div className="flex flex-col gap-5">
      <div>
        <h4 className="mb-2 text-sm font-semibold text-zinc-200">How many exams</h4>
        <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="How many exams">
          {roundChoices.map((n) => (
            <button key={n} role="radio" aria-checked={settings.rounds === n} onClick={() => set({ rounds: n })} className={`${chip(settings.rounds === n)} min-w-14`}>{n}</button>
          ))}
        </div>
        <p className="mt-1.5 text-xs text-zinc-500">One after another. Each has new questions, leaning to parts no exam has asked about yet.</p>
        {lim?.studio && (
          <p className="mt-1 text-xs text-zinc-500">In Studio a loop runs up to {lim.rounds} exams of {lim.count} questions each.</p>
        )}
      </div>

      <div>
        <div className="mb-2 flex items-baseline justify-between gap-2">
          <h4 className="text-sm font-semibold text-zinc-200">Questions in each</h4>
          <span className="text-xs text-zinc-500">at most {most}</span>
        </div>
        <div className="flex flex-wrap items-center gap-2" role="radiogroup" aria-label="Questions in each exam">
          {countChoices.map((n) => (
            <button key={n} role="radio" aria-checked={settings.count === n} disabled={n > most} onClick={() => set({ count: n })}
              className={`${chip(settings.count === n, n > most)} min-w-14`}>{n}</button>
          ))}
          <label className="flex items-center gap-1.5 text-xs text-zinc-500">
            or
            <input type="number" min={1} max={most || 1} value={settings.count} aria-label="Questions in each exam"
              onChange={(e) => set({ count: Math.max(1, Math.min(most || 1, Math.round(Number(e.target.value) || 1))) })}
              className="w-16 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-sm tabular-nums text-zinc-100 focus:border-violet-500 focus:outline-none" />
          </label>
        </div>
      </div>

      <div className="flex flex-col gap-3 rounded-xl border border-zinc-800 p-3.5">
        <Toggle on={settings.teach} onChange={(teach) => set({ teach, retest: !teach && settings.retest === 'taught' ? 'off' : settings.retest })}
          label="Teach it what it gets wrong"
          hint='After each exam, every answer that isn’t right becomes a lesson — as pressing “Teach it this” on each would.' />
        <div>
          <p className="text-sm font-medium text-zinc-200">Then ask again</p>
          <p className="mb-2 text-xs text-zinc-500">The same questions after teaching, to see whether the corrections are baked in.</p>
          <div className="inline-flex flex-wrap gap-0.5 rounded-xl bg-zinc-800/60 p-1" role="radiogroup" aria-label="Then ask again">
            {([['off', 'Don’t'], ['taught', 'What it was taught'], ['all', 'Every question']] as [Retest, string][]).map(([id, label]) => {
              const off = id === 'taught' && !settings.teach
              return (
                <button key={id} role="radio" aria-checked={settings.retest === id} disabled={off} onClick={() => set({ retest: id })}
                  className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${settings.retest === id
                    ? 'bg-zinc-900 text-zinc-100 shadow-sm ring-1 ring-zinc-700' : off ? 'cursor-not-allowed text-zinc-600' : 'text-zinc-400 hover:text-zinc-200'}`}>
                  {label}
                </button>
              )
            })}
          </div>
          {settings.retest === 'all' && (
            <p className="mt-1.5 text-xs text-zinc-500">Also shows answers a lesson broke, and how many wrong ones come right by chance.</p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <p className="text-sm font-medium text-zinc-200">Stop early</p>
          <select value={settings.target} onChange={(e) => set({ target: Number(e.target.value) })} aria-label="Stop early"
            className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-violet-500 focus:outline-none">
            {TARGETS.map((t) => <option key={t} value={t}>{t ? `when an exam scores ${t}%` : 'never: run every exam'}</option>)}
          </select>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-xl bg-zinc-800/40 px-3.5 py-2.5 text-xs text-zinc-400">
        <span className="flex items-center gap-1.5"><Layers className="h-3.5 w-3.5 text-zinc-500" />
          {plural(est.questions, 'question')}{est.again ? ` (${est.fresh} new, about ${est.again} asked again)` : ''}
        </span>
        <span className="flex items-center gap-1.5"><Zap className="h-3.5 w-3.5 text-zinc-500" />about {kTokens(est.tokens)} tokens</span>
        {est.seconds > 0 && <span className="flex items-center gap-1.5"><Clock className="h-3.5 w-3.5 text-zinc-500" />about {duration(est.seconds)}</span>}
        {left !== null && est.tokens > left && (
          <span className="flex w-full items-start gap-1.5 text-amber-700 dark:text-amber-400">
            <AlertTriangle className="mt-px h-3.5 w-3.5 shrink-0" />
            More than the {kTokens(left)} tokens of training left today: the loop stops when they run out, and goes on tomorrow when you continue it.
          </span>
        )}
      </div>
    </div>
  )
}

function Toggle({ on, onChange, label, hint }: { on: boolean; onChange: (v: boolean) => void; label: string; hint: string }) {
  return (
    <button role="switch" aria-checked={on} onClick={() => onChange(!on)} className="flex items-start gap-3 text-left">
      <span className={`mt-0.5 flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 transition-colors ${on ? 'bg-violet-600' : 'bg-zinc-700'}`}>
        <span className={`h-4 w-4 rounded-full bg-white shadow transition-transform ${on ? 'translate-x-4' : ''}`} />
      </span>
      <span>
        <span className="block text-sm font-medium text-zinc-200">{label}</span>
        <span className="block text-xs text-zinc-500">{hint}</span>
      </span>
    </button>
  )
}

// ── A loop, round by round ────────────────────────────────────────────

/** How long a loop has run: to its end, or to now. */
const elapsedOf = (loop: ExamLoop) => (loop.finished ?? Date.now() / 1000) - loop.started

const RETEST_WORDS: Record<Retest, string> = { off: 'not asked again', taught: 'taught ones asked again', all: 'all asked again' }

function stageLine(loop: ExamLoop): string {
  const e = loop.current
  const of = e ? ` — ${e.phase === 'writing' ? 'writing the questions' : e.phase === 'asking'
    ? `question ${Math.min(e.step + 1, e.steps)} of ${e.steps}` : `grading ${Math.min(e.step + 1, e.steps)} of ${e.steps}`}` : ''
  if (loop.stage === 'teaching') return 'Teaching it the answers it got wrong'
  if (loop.stage === 'retest') return `Asking again what it was taught${of}`
  return `New questions${of}`
}

export function LoopPanel({ loop, busy, err, onStop, onResume, onNew, onOpenExam, onProgress }: {
  loop: ExamLoop
  busy: boolean
  err: string
  onStop: () => void
  onResume: () => void
  onNew: () => void
  onOpenExam: (id: string) => void
  onProgress: () => void
}) {
  const [allRounds, setAllRounds] = useState(false)
  const running = loop.state === 'running'
  const rounds = useMemo(() => [...loop.log].sort((a, b) => a.round - b.round), [loop.log])
  const done = rounds.filter((x) => x.exam_m?.n)
  const first = done[0]?.exam_m?.pct ?? null
  const last = done[done.length - 1]?.exam_m?.pct ?? null
  const baked = rounds.reduce((t, x) => ({ n: t.n + (x.baked?.n ?? 0), right: t.right + (x.baked?.right ?? 0) }), { n: 0, right: 0 })
  const taught = rounds.reduce((t, x) => t + (x.taught ?? 0), 0)
  const elapsed = elapsedOf(loop)
  const per = done.length ? elapsed / done.length : 0
  const xs = Array.from({ length: Math.max(done.length, 1) }, (_, i) => i)
  const chart = [
    { key: 'exam', label: 'New questions', color: VIZ[0],
      points: done.map((x, i) => ({ x: i, y: x.exam_m?.pct ?? 0 })) },
    { key: 'retest', label: 'Asked again after teaching', color: VIZ[1],
      points: done.flatMap((x, i) => (x.retest_m?.n ? [{ x: i, y: x.retest_m.pct ?? 0 }] : [])) },
  ].filter((s) => s.points.length > 0)

  return (
    <div className="fd-viz mx-auto flex max-w-4xl flex-col gap-5 p-4 wide:p-6">
      <section className={`relative overflow-hidden rounded-2xl border p-5 ${running ? 'border-violet-500/20 bg-gradient-to-br from-violet-500/[0.12] via-transparent to-sky-500/[0.06]'
        : loop.state === 'done' ? 'border-emerald-500/20 bg-gradient-to-br from-emerald-500/[0.08] to-transparent' : 'border-amber-500/30 bg-amber-500/5'}`}>
        <div className="flex items-start gap-4">
          <div className="min-w-0 flex-1">
            <p className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              {running ? (
                <span className="relative flex h-2 w-2">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-violet-400 opacity-60" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-violet-500" />
                </span>
              ) : loop.state === 'done' ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" /> : <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />}
              {running ? 'Exam loop under way' : loop.state === 'done' ? (loop.ended === 'target' ? 'Reached its score' : 'Exam loop done')
                : loop.state === 'error' ? 'Exam loop stopped' : 'Exam loop stopped'}
            </p>
            <h4 className="mt-2 text-xl font-semibold tracking-tight text-zinc-100 wide:text-2xl">
              {running ? `Round ${loop.round} of ${loop.rounds}` : `${plural(done.length, 'round')} of ${loop.rounds}`}
            </h4>
            <p className="mt-1 text-sm text-zinc-400">
              {running ? stageLine(loop) : first !== null && last !== null && done.length > 1
                ? `New questions went from ${first}% to ${last}%.` : last !== null ? `Its exam scored ${last}%.` : ''}
            </p>
          </div>
          <div className="flex shrink-0 flex-col items-end gap-2">
            {running ? (
              <button onClick={onStop} disabled={busy}
                className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900/60 px-3 py-1.5 text-xs font-medium text-zinc-300 hover:bg-zinc-800 disabled:opacity-60">
                <Square className="h-3 w-3" /> Stop
              </button>
            ) : loop.state !== 'done' && (
              <button onClick={onResume} disabled={busy}
                className="flex items-center gap-1.5 rounded-lg bg-violet-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-60">
                {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />} Continue
              </button>
            )}
          </div>
        </div>

        <ol className="mt-5 flex gap-0.5" aria-label="Rounds">
          {Array.from({ length: loop.rounds }, (_, i) => {
            const r = rounds.find((x) => x.round === i + 1)
            const pct = r?.exam_m?.pct ?? null
            const now = running && loop.round === i + 1
            return (
              <li key={i} title={`Round ${i + 1}${pct !== null ? `: ${pct}%` : ''}`}
                className={`h-2 min-w-0 flex-1 rounded-full ${now ? 'animate-pulse bg-violet-500' : pct !== null ? scoreBar(pct) : 'bg-zinc-800'}`} />
            )
          })}
        </ol>

        <div className="mt-4 flex flex-wrap gap-1.5">
          <Meta icon={Layers}>{loop.count} questions each · {loop.teach ? 'taught' : 'not taught'} · {RETEST_WORDS[loop.retest]}</Meta>
          {loop.target > 0 && <Meta icon={Target}>stops at {loop.target}%</Meta>}
          {loop.focus && <Meta icon={Target}>{loop.focus}</Meta>}
          {loop.docs.length > 0 && <Meta icon={BookOpen}>{plural(loop.docs.length, 'document')}</Meta>}
          {loop.model && <Meta icon={Cpu}>{loop.model}</Meta>}
          <Meta icon={Clock}>{duration(elapsed)}{running && per && loop.rounds > done.length ? ` · about ${duration(per * (loop.rounds - done.length))} left` : ''}</Meta>
          <Meta icon={Zap}>{kTokens(loop.tokens + (loop.current?.tokens ?? 0))} tokens</Meta>
        </div>
        {(loop.error || err) && (
          <p className="mt-3 flex items-start gap-1.5 text-sm text-amber-700 dark:text-amber-400">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />{err || loop.error}
          </p>
        )}
        {loop.notes.length > 0 && <p className="mt-3 text-xs text-zinc-400">{loop.notes.join(' ')}</p>}
        {running && <p className="mt-3 text-xs text-zinc-500">You can close this — the loop goes on, and the bell tells you when it ends.</p>}

        <div className="mt-4 flex flex-wrap gap-2">
          <button onClick={onProgress}
            className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900/60 px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800">
            <LineChartIcon className="h-3.5 w-3.5" /> Progress over all exams
          </button>
          {!running && (
            <button onClick={onNew}
              className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900/60 px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800">
              <RotateCcw className="h-3.5 w-3.5" /> Another loop
            </button>
          )}
        </div>
      </section>

      {done.length > 0 && (
        <div className="grid min-w-0 grid-cols-2 gap-3 wide:grid-cols-4">
          <Figure label="First exam" value={first} />
          <Figure label="Latest exam" value={last} />
          <div className="min-w-0 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
            <p className="truncate text-xs text-zinc-500">Taught</p>
            <p className="mt-1 text-2xl font-semibold tracking-tight text-zinc-100">{taught}</p>
            <p className="mt-1 truncate text-[11px] text-zinc-500">{taught === 1 ? 'answer, as a lesson' : 'answers, as lessons'}</p>
          </div>
          <Figure label="Taught, then right" value={baked.n ? Math.round((100 * baked.right) / baked.n) : null}
            sub={baked.n ? `${baked.right} of ${baked.n} asked again` : 'none asked again yet'} />
        </div>
      )}

      {done.length > 1 && (
        <section className="min-w-0 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
          <h4 className="text-sm font-semibold text-zinc-100">This loop, round by round</h4>
          <p className="mb-3 mt-0.5 text-xs text-zinc-500">New questions show what it knows; asked again, what the teaching left.</p>
          <Legend items={chart.map((s) => ({ key: s.key, label: s.label, color: s.color }))} hidden={new Set()} />
          <div className="mt-3">
            <LineChart series={chart} xCount={xs.length} yMax={100} yFormat={(v) => `${Math.round(v)}%`} endLabels height={190}
              ariaLabel="Scores by round" xTick={(x) => `${done[x].round}`} xLabel={(x) => `Round ${done[x].round}`} />
          </div>
        </section>
      )}

      {rounds.length > 0 && (
        <section>
          <h4 className="mb-2.5 text-sm font-semibold text-zinc-200">Rounds</h4>
          <ul className="flex flex-col gap-2">
            {[...rounds].reverse().slice(0, allRounds ? undefined : ROUNDS_SHOWN).map((r) => (
              <RoundRow key={r.round} r={r} now={running && r.round === loop.round} stage={loop.stage} retest={loop.retest}
                teach={loop.teach} onOpenExam={onOpenExam} />
            ))}
          </ul>
          {rounds.length > ROUNDS_SHOWN && (
            <button onClick={() => setAllRounds((v) => !v)}
              className="mt-2 text-xs font-medium text-violet-600 hover:underline dark:text-violet-400">
              {allRounds ? 'Show the latest only' : `Show all ${rounds.length} rounds`}
            </button>
          )}
        </section>
      )}
    </div>
  )
}

function Figure({ label, value, sub }: { label: string; value: number | null; sub?: string }) {
  return (
    <div className="min-w-0 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
      <p className="truncate text-xs text-zinc-500">{label}</p>
      <p className={`mt-1 text-2xl font-semibold tracking-tight ${scoreTone(value)}`}>{value === null ? '—' : `${value}%`}</p>
      {sub && <p className="mt-1 truncate text-[11px] text-zinc-500">{sub}</p>}
    </div>
  )
}

function Step({ state, children }: { state: 'done' | 'now' | 'todo' | 'skip'; children: React.ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1 text-xs ${state === 'todo' || state === 'skip' ? 'text-zinc-600' : 'text-zinc-300'}`}>
      {state === 'done' ? <Check className="h-3 w-3 text-emerald-500" /> : state === 'now' ? <Loader2 className="h-3 w-3 animate-spin text-violet-500" />
        : <CircleDashed className="h-3 w-3" />}
      {children}
    </span>
  )
}

function RoundRow({ r, now, stage, retest, teach, onOpenExam }: {
  r: LoopRound; now: boolean; stage: ExamLoop['stage']; retest: Retest; teach: boolean; onOpenExam: (id: string) => void
}) {
  const examState = r.exam_m?.n ? 'done' : now && stage === 'exam' ? 'now' : 'todo'
  const teachState = !teach ? 'skip' : r.teach_done ? 'done' : now && stage === 'teaching' ? 'now' : 'todo'
  const retestState = retest === 'off' || r.retest_skipped ? 'skip' : r.retest_done ? 'done' : now && stage === 'retest' ? 'now' : 'todo'
  const baked = r.baked?.n ? Math.round((100 * r.baked.right) / r.baked.n) : null
  const link = 'font-medium text-violet-600 hover:underline dark:text-violet-400'
  return (
    <li className={`flex flex-col gap-2 rounded-2xl border p-3.5 sm:flex-row sm:items-center ${now ? 'border-violet-500/30 bg-violet-500/[0.04]' : 'border-zinc-800'}`}>
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <ScoreRing pct={r.exam_m?.pct ?? null} size={44} />
        <div className="min-w-0">
          <p className="text-sm font-medium text-zinc-100">Round {r.round}</p>
          <p className="mt-1 flex flex-wrap gap-x-3 gap-y-1">
            <Step state={examState}>{r.exam_m?.n ? `${r.exam_m.n} new questions` : 'New questions'}</Step>
            {teach && <Step state={teachState}>{r.teach_done ? `taught ${r.taught ?? 0}` : 'teach'}</Step>}
            {retest !== 'off' && (
              <Step state={retestState}>
                {r.retest_skipped ? 'nothing to ask again' : r.retest_m?.n ? `asked again: ${r.retest_m.pct}%` : 'ask again'}
              </Step>
            )}
          </p>
        </div>
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-3 text-xs text-zinc-500 sm:justify-end">
        {baked !== null && (
          <span className="inline-flex items-center gap-1" title="Of the answers taught, right when asked again">
            <GraduationCap className="h-3.5 w-3.5" /><span className={`font-semibold tabular-nums ${scoreTone(baked)}`}>{r.baked!.right}/{r.baked!.n}</span> stuck
          </span>
        )}
        {r.exam_m?.loss != null && <span className="tabular-nums" title="The exam's loss (lower is better)">loss {r.exam_m.loss.toFixed(2)}</span>}
        {r.exam && <button onClick={() => onOpenExam(r.exam!)} className={link}>Exam</button>}
        {r.retest && <button onClick={() => onOpenExam(r.retest!)} className={link}>Asked again</button>}
      </div>
    </li>
  )
}

/** A loop in the list of earlier ones. */
export function LoopRow({ loop, onOpen }: { loop: ExamLoop; onOpen: () => void }) {
  const done = loop.log.filter((x) => x.exam_m?.n).sort((a, b) => a.round - b.round)
  const first = done[0]?.exam_m?.pct
  const last = done[done.length - 1]?.exam_m?.pct ?? null
  return (
    <button onClick={onOpen} className="flex w-full min-w-0 items-center gap-3 px-3 py-2.5 text-left hover:bg-zinc-800/40">
      <ScoreRing pct={last} size={44} />
      <span className="min-w-0">
        <span className="block truncate text-sm text-zinc-200">
          Loop · {done.length} of {plural(loop.rounds, 'round')} · {loop.count} questions each
          {first !== undefined && last !== null && done.length > 1 ? ` · ${first}% → ${last}%` : ''}
        </span>
        <span className="block truncate text-xs text-zinc-500">
          {[when(loop.started), loop.model, loop.state === 'done' ? '' : loop.state === 'running' ? 'under way' : 'stopped'].filter(Boolean).join(' · ')}
        </span>
      </span>
    </button>
  )
}
