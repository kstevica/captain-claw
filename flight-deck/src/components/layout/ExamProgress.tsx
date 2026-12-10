import { useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  AlertTriangle, ArrowRight, BookOpen, ChevronDown, Info, Layers, Loader2, RotateCcw, Table2, TrendingDown, TrendingUp,
} from 'lucide-react'
import { examLoopApi, type Cause, type Progress, type ProgressPoint, type Topic } from '../../services/agentExam'
import { ChartTable, Legend, LineChart, Sparkline, StackedBars, type Series } from './examCharts'
import { VIZ, kTokens, message, plural, scoreTone, smooth, when } from './examFormat'
import { Centered } from './examParts'

// ── How an agent does over its exams ──────────────────────────────────
//
// Read like a model's training curves (agent_exam_progress): accuracy is the
// exam's score; loss is each answer's -ln p, p being how close it came to
// what its documents say; perplexity is e^loss. New questions are its
// held-out set; questions asked again after teaching are its training set —
// teaching that only fixes what was taught shows as the two pulling apart.

type Which = 'fresh' | 'again' | 'all'

const KIND_LABEL: Record<ProgressPoint['kind'], string> = {
  fresh: 'New questions', retest: 'Asked again after teaching', again: 'Asked again',
}
const CAUSES: { id: Cause; label: string }[] = [
  { id: 'didnt_look', label: "Didn't look" },
  { id: 'wrong_place', label: 'Looked elsewhere' },
  { id: 'got_wrong', label: 'Found it, got it wrong' },
  { id: 'made_up', label: 'Made things up' },
]
const ACCURACY: { key: string; label: string; of: (p: ProgressPoint) => number | null }[] = [
  { key: 'overall', label: 'Overall', of: (p) => p.pct },
  { key: 'ask', label: 'Questions', of: (p) => p.kinds?.ask?.pct ?? null },
  { key: 'situation', label: 'Situations', of: (p) => p.kinds?.situation?.pct ?? null },
  { key: 'read', label: 'Parts it read', of: (p) => p.read?.read?.pct ?? null },
  { key: 'unread', label: 'Parts never read', of: (p) => p.read?.unread?.pct ?? null },
]
const pct = (v: number) => `${Math.round(v)}%`
const share = (a: number, b: number) => (b ? Math.round((100 * a) / b) : null)

/** Series from a list of exams: each value at its x, smoothed when asked (the raw values kept to draw faint). */
function series(key: string, label: string, color: string, pts: { x: number; y: number | null }[], weight: number): Series {
  const raw = pts.filter((p): p is { x: number; y: number } => p.y !== null && p.y !== undefined)
  if (weight <= 0 || raw.length < 3) return { key, label, color, points: raw }
  const ys = smooth(raw.map((p) => p.y), weight)
  return { key, label, color, points: raw.map((p, n) => ({ x: p.x, y: ys[n] })), raw }
}

export function ExamProgress({ slug, onOpenExam }: { slug: string; onOpenExam?: (id: string) => void }) {
  const [data, setData] = useState<Progress | null>(null)
  const [err, setErr] = useState('')
  const [tick, setTick] = useState(0)
  const [which, setWhich] = useState<Which>('fresh')
  const [weight, setWeight] = useState(0)
  const [hidden, setHidden] = useState<Set<string>>(new Set(['read', 'unread']))
  const [metric, setMetric] = useState<'loss' | 'ppl'>('loss')
  const [tables, setTables] = useState<Set<string>>(new Set())
  const [clearing, setClearing] = useState<'' | 'ask' | 'busy'>('')

  useEffect(() => {
    let live = true
    examLoopApi.progress(slug).then((d) => { if (live) { setData(d); setErr('') } }).catch((e) => { if (live) setErr(message(e)) })
    return () => { live = false }
  }, [slug, tick])

  const exams = useMemo(() => data?.exams ?? [], [data])
  const shown = useMemo(() => exams.filter((p) => p.n && (which === 'all' || (which === 'fresh') === (p.kind === 'fresh'))), [exams, which])
  const table = (id: string) => tables.has(id)
  const flip = (id: string) => setTables((t) => { const n = new Set(t); if (n.has(id)) n.delete(id); else n.add(id); return n })
  const examName = (p: ProgressPoint) => `Exam ${p.i + 1}`
  const heading = (p: ProgressPoint) => (
    <span>
      <span className="font-medium text-zinc-200">{examName(p)}</span> · {when(p.at)}<br />
      {KIND_LABEL[p.kind]}{p.loop ? ` · loop round ${p.round}` : ''} · {plural(p.n, 'question')}
    </span>
  )

  if (err) {
    return (
      <Centered>
        <AlertTriangle className="h-6 w-6 text-amber-500" />
        <p className="max-w-sm text-sm text-zinc-400">{err}</p>
        <button onClick={() => setTick((n) => n + 1)} className="rounded-lg border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800">Try again</button>
      </Centered>
    )
  }
  if (!data) return <Centered><Loader2 className="h-6 w-6 animate-spin text-zinc-500" /></Centered>
  if (!exams.length) {
    return (
      <Centered>
        <Layers className="h-6 w-6 text-zinc-500" />
        <p className="max-w-sm text-sm text-zinc-400">No finished exam yet. Each exam, and each round of a loop, adds a point here.</p>
      </Centered>
    )
  }

  const s = data.summary
  const fresh = exams.filter((p) => p.kind === 'fresh' && p.n)
  const topics = which === 'fresh' ? data.topics.fresh : data.topics.all

  // Accuracy, over the exams shown.
  const accSeries = ACCURACY.map((a, n) => series(a.key, a.label, VIZ[n], shown.map((p, x) => ({ x, y: a.of(p) })), weight))
    .filter((x) => x.points.length > 0)
  const accVisible = accSeries.filter((x) => !hidden.has(x.key))
  // Loss: new questions and asked again, over every exam.
  const lossOf = (p: ProgressPoint) => (metric === 'loss' ? p.loss : p.ppl)
  const lossSeries = [
    series('fresh', 'New questions (held out)', VIZ[0], exams.map((p, x) => ({ x, y: p.kind === 'fresh' && p.n ? lossOf(p) : null })), weight),
    series('again', 'Asked again (taught)', VIZ[1], exams.map((p, x) => ({ x, y: p.kind !== 'fresh' && p.n ? lossOf(p) : null })), weight),
  ].filter((x) => x.points.length > 0)
  const lossFmt = (v: number) => (metric === 'loss' ? v.toFixed(2) : v.toFixed(1))
  // What went wrong, as a share of each exam's questions.
  const causeCols = shown.map((p, x) => ({
    x, parts: CAUSES.map((c, n) => ({ key: c.id, label: `${c.label} · ${p.causes?.[c.id] ?? 0}`, color: VIZ[n],
      value: p.n ? (100 * (p.causes?.[c.id] ?? 0)) / p.n : 0 })),
  }))
  const causeTop = Math.max(10, ...causeCols.map((c) => c.parts.reduce((t, x) => t + x.value, 0)))
  const causeMax = Math.min(100, Math.ceil(causeTop / 10) * 10)
  // What the teaching left: taught and right, against wrong ones that came right untaught.
  const retests = exams.filter((p) => p.kind !== 'fresh' && (p.baked?.n || p.control?.n))
  const bakedSeries = [
    series('baked', 'Taught, then right', VIZ[0], retests.map((p, x) => ({ x, y: share(p.baked.right, p.baked.n) })), 0),
    series('control', 'Not taught, came right anyway', VIZ[1], retests.map((p, x) => ({ x, y: share(p.control.right, p.control.n) })), 0),
  ].filter((x) => x.points.length > 0)

  const firstPct = s.first?.pct ?? null
  const latestPct = s.latest?.pct ?? null
  const pctDelta = fresh.length > 1 && firstPct !== null && latestPct !== null ? latestPct - firstPct : null
  const lossDelta = fresh.length > 1 && s.first?.loss != null && s.latest?.loss != null ? s.latest.loss - s.first.loss : null
  const baked = share(s.baked.right, s.baked.n)
  const control = share(s.control.right, s.control.n)
  const coverage = s.coverage.sections ? share(s.coverage.asked, s.coverage.sections) : null

  return (
    <div className="fd-viz mx-auto flex max-w-5xl flex-col gap-5 p-4 wide:p-6">
      {/* One row of controls, scoping everything below it. */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="inline-flex gap-0.5 rounded-xl bg-zinc-800/60 p-1" role="radiogroup" aria-label="Which exams">
          {([['fresh', 'New questions'], ['again', 'Asked again'], ['all', 'All exams']] as [Which, string][]).map(([id, label]) => (
            <button key={id} role="radio" aria-checked={which === id} onClick={() => setWhich(id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${which === id
                ? 'bg-zinc-900 text-zinc-100 shadow-sm ring-1 ring-zinc-700' : 'text-zinc-400 hover:text-zinc-200'}`}>{label}</button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-xs text-zinc-400" title="Like a training dashboard: each point leans on the ones before it, so the trend shows through the noise">
          Smoothing
          <input type="range" min={0} max={0.9} step={0.1} value={weight} onChange={(e) => setWeight(Number(e.target.value))}
            className="w-24 accent-violet-500" aria-label="Smoothing" />
          <span className="w-6 tabular-nums text-zinc-500">{weight.toFixed(1)}</span>
        </label>
        <span className="ml-auto flex items-center gap-2 text-xs text-zinc-500">
          {plural(s.exams, 'exam')} · {plural(s.questions, 'answer')} · {kTokens(s.tokens)} tokens
          {clearing === 'ask' ? (
            <span className="flex items-center gap-1.5">
              <span className="text-zinc-400">Start the curves over?</span>
              <button onClick={async () => {
                setClearing('busy')
                try { await examLoopApi.clearProgress(slug); setTick((n) => n + 1) } catch (e) { setErr(message(e)) } finally { setClearing('') }
              }} className="font-medium text-red-600 hover:underline dark:text-red-400">Yes</button>
              <button onClick={() => setClearing('')} className="font-medium text-zinc-400 hover:underline">No</button>
            </span>
          ) : (
            <button onClick={() => setClearing('ask')} disabled={clearing === 'busy'} title="Empties these curves; the exams themselves stay"
              className="flex items-center gap-1 rounded-md px-1.5 py-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300">
              <RotateCcw className="h-3 w-3" /> Start over
            </button>
          )}
        </span>
      </div>

      <div className="grid min-w-0 grid-cols-2 gap-3 wide:grid-cols-4">
        <StatTile label="New questions, latest" value={latestPct === null ? '—' : `${latestPct}%`} tone={scoreTone(latestPct)}
          delta={pctDelta === null ? null : { value: pctDelta, text: `${pctDelta > 0 ? '+' : ''}${pctDelta} pts since the first`, good: pctDelta > 0, up: pctDelta > 0 }}
          sub={s.best !== null ? `best ${s.best}% · ${plural(s.fresh, 'exam')}` : ''}
          trend={fresh.map((p) => p.pct ?? 0)} />
        <StatTile label="Loss, latest" value={s.latest?.loss != null ? s.latest.loss.toFixed(2) : '—'}
          delta={lossDelta === null ? null : { value: lossDelta, text: `${lossDelta > 0 ? '+' : ''}${lossDelta.toFixed(2)} since the first`, good: lossDelta < 0, up: lossDelta > 0 }}
          sub={s.latest?.ppl != null ? `perplexity ${s.latest.ppl.toFixed(2)}` : ''} />
        <StatTile label="Taught, then right" value={baked === null ? '—' : `${baked}%`} tone={scoreTone(baked)}
          sub={s.baked.n ? `${s.baked.right} of ${s.baked.n} asked again${control !== null ? ` · untaught ${control}%` : ''}` : 'nothing taught and asked again yet'} />
        <StatTile label="Covered" value={coverage === null ? '—' : `${coverage}%`}
          sub={s.coverage.sections ? `${s.coverage.asked} of ${plural(s.coverage.sections, 'section')} asked about` : ''} />
      </div>

      <Card title="Accuracy" sub={`${which === 'fresh' ? 'New questions' : which === 'again' ? 'Questions asked again' : 'Every exam'} — the share of answers right (partly right counts half)`}
        table={table('acc')} onTable={() => flip('acc')}>
        {shown.length === 0 ? <Empty>No exam of this kind yet.</Empty> : table('acc') ? (
          <ChartTable head={['Exam', 'When', ...accSeries.map((x) => x.label)]}
            rows={shown.map((p) => [examName(p), when(p.at), ...ACCURACY.filter((a) => accSeries.some((x) => x.key === a.key)).map((a) => {
              const v = a.of(p)
              return v === null ? '—' : `${v}%`
            })])} />
        ) : (
          <>
            <Legend items={accSeries.map((x) => ({ key: x.key, label: x.label, color: x.color }))} hidden={hidden}
              onToggle={(k) => setHidden((h) => {
                const n = new Set(h)
                if (n.has(k)) n.delete(k)
                else if (accSeries.filter((x) => !n.has(x.key)).length > 1) n.add(k)
                return n
              })} />
            <div className="mt-3">
              <LineChart series={accVisible} xCount={shown.length} yMax={100} yFormat={pct} ariaLabel="Accuracy by exam"
                xLabel={(x) => heading(shown[x])} xTick={(x) => `${shown[x].i + 1}`} height={220} />
            </div>
          </>
        )}
      </Card>

      <div className="grid min-w-0 gap-5 lg:grid-cols-2">
        <Card title={metric === 'loss' ? 'Loss' : 'Perplexity'}
          sub="New questions show what it knows; questions asked again show what the teaching left. Lower is better."
          table={table('loss')} onTable={() => flip('loss')}
          aside={(
            <div className="inline-flex gap-0.5 rounded-lg bg-zinc-800/60 p-0.5" role="radiogroup" aria-label="Measure">
              {(['loss', 'ppl'] as const).map((m) => (
                <button key={m} role="radio" aria-checked={metric === m} onClick={() => setMetric(m)}
                  className={`rounded-md px-2 py-0.5 text-[11px] font-medium ${metric === m ? 'bg-zinc-900 text-zinc-100 ring-1 ring-zinc-700' : 'text-zinc-400 hover:text-zinc-200'}`}>
                  {m === 'loss' ? 'Loss' : 'Perplexity'}
                </button>
              ))}
            </div>
          )}>
          {table('loss') ? (
            <ChartTable head={['Exam', 'Kind', 'Loss', 'Perplexity', 'Accuracy']}
              rows={exams.filter((p) => p.n).map((p) => [examName(p), KIND_LABEL[p.kind], p.loss?.toFixed(3) ?? '—', p.ppl?.toFixed(2) ?? '—', p.pct === null ? '—' : `${p.pct}%`])} />
          ) : (
            <>
              <Legend items={lossSeries.map((x) => ({ key: x.key, label: x.label, color: x.color }))} hidden={new Set()} />
              <div className="mt-3">
                <LineChart series={lossSeries} xCount={exams.length} yMin={metric === 'loss' ? 0 : 1} yFormat={lossFmt} endLabels
                  ariaLabel={metric === 'loss' ? 'Loss by exam' : 'Perplexity by exam'} xLabel={(x) => heading(exams[x])}
                  xTick={(x) => `${x + 1}`} height={200} />
              </div>
            </>
          )}
        </Card>

        <Card title="Why answers went wrong" sub="Share of each exam's questions, by what the agent did" table={table('causes')} onTable={() => flip('causes')}>
          {shown.length === 0 ? <Empty>No exam of this kind yet.</Empty> : table('causes') ? (
            <ChartTable head={['Exam', ...CAUSES.map((c) => c.label), 'Made up anything']}
              rows={shown.map((p) => [examName(p), ...CAUSES.map((c) => p.causes?.[c.id] ?? 0), p.made_up ?? 0])} />
          ) : (
            <>
              <Legend mark="box" items={CAUSES.map((c, n) => ({ key: c.id, label: c.label, color: VIZ[n] }))} hidden={new Set()} />
              <div className="mt-3">
                <StackedBars columns={causeCols} xCount={shown.length} yMax={causeMax} yFormat={pct} ariaLabel="Why answers went wrong, by exam"
                  xLabel={(x) => heading(shown[x])} xTick={(x) => `${shown[x].i + 1}`} unit={(v) => `${Math.round(v)}%`} height={200} />
              </div>
            </>
          )}
        </Card>
      </div>

      {bakedSeries.length > 0 && (
        <Card title="Did the teaching stick?" table={table('baked')} onTable={() => flip('baked')}
          sub="Asked again after teaching: of the answers taught, how many came out right — and, for comparison, of the wrong ones not taught, how many came right by chance.">
          {table('baked') ? (
            <ChartTable head={['Exam', 'Taught', 'Taught, then right', 'Wrong, not taught', 'Came right anyway', 'Right before, still right']}
              rows={retests.map((p) => [examName(p), p.baked.n, p.baked.n ? `${p.baked.right} (${share(p.baked.right, p.baked.n)}%)` : '—',
                p.control.n, p.control.n ? `${p.control.right} (${share(p.control.right, p.control.n)}%)` : '—',
                p.held.n ? `${p.held.right} of ${p.held.n}` : '—'])} />
          ) : (
            <>
              <Legend items={bakedSeries.map((x) => ({ key: x.key, label: x.label, color: x.color }))} hidden={new Set()} />
              <div className="mt-3">
                <LineChart series={bakedSeries} xCount={retests.length} yMax={100} yFormat={pct} endLabels ariaLabel="Taught answers right when asked again"
                  xLabel={(x) => heading(retests[x])} xTick={(x) => `${retests[x].i + 1}`} height={180} />
              </div>
            </>
          )}
        </Card>
      )}

      <section className="grid min-w-0 gap-5 lg:grid-cols-2">
        <TopicList title="Getting better" icon={TrendingUp} good topics={topics.better} />
        <TopicList title="Getting worse" icon={TrendingDown} good={false} topics={topics.worse} />
      </section>

      <AllTopics topics={topics.all} docs={topics.docs} count={topics.count} />

      <HowToRead />
      {onOpenExam && fresh.length > 0 && (
        <button onClick={() => onOpenExam(fresh[fresh.length - 1].id)}
          className="flex items-center gap-1.5 self-start text-xs font-medium text-violet-600 hover:underline dark:text-violet-400">
          Open the latest exam <ArrowRight className="h-3.5 w-3.5" />
        </button>
      )}
    </div>
  )
}

function Empty({ children }: { children: ReactNode }) {
  return <p className="rounded-xl border border-dashed border-zinc-800 p-6 text-center text-sm text-zinc-500">{children}</p>
}

function Card({ title, sub, aside, table, onTable, children }: {
  title: string; sub?: string; aside?: ReactNode; table?: boolean; onTable?: () => void; children: ReactNode
}) {
  return (
    <section className="min-w-0 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <h4 className="text-sm font-semibold text-zinc-100">{title}</h4>
          {sub && <p className="mt-0.5 text-xs text-zinc-500">{sub}</p>}
        </div>
        {aside}
        {onTable && (
          <button onClick={onTable} aria-pressed={!!table} title={table ? 'Show the chart' : 'Show the numbers as a table'}
            className={`shrink-0 rounded-lg p-1.5 ${table ? 'bg-zinc-800 text-zinc-200' : 'text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300'}`}>
            <Table2 className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
      {children}
    </section>
  )
}

function StatTile({ label, value, tone = 'text-zinc-100', sub, delta, trend }: {
  label: string
  value: string
  tone?: string
  sub?: string
  /** A change: its arrow follows the number (*up*), its colour whether that's good. */
  delta?: { value: number; text: string; good: boolean; up: boolean } | null
  trend?: number[]
}) {
  return (
    <div className="min-w-0 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
      <p className="truncate text-xs text-zinc-500">{label}</p>
      <div className="mt-1 flex items-end justify-between gap-2">
        <p className={`text-2xl font-semibold tracking-tight ${tone}`}>{value}</p>
        {trend && trend.length > 1 && <Sparkline values={trend} />}
      </div>
      {delta && delta.value !== 0 && (
        <p className={`mt-1 flex items-center gap-1 text-xs ${delta.good ? 'text-emerald-700 dark:text-emerald-400' : 'text-red-700 dark:text-red-400'}`}>
          {delta.up ? <TrendingUp className="h-3 w-3" /> : <TrendingDown className="h-3 w-3" />}{delta.text}
        </p>
      )}
      {sub && <p className="mt-1 truncate text-[11px] text-zinc-500" title={sub}>{sub}</p>}
    </div>
  )
}

function Change({ t }: { t: Topic }) {
  if (t.delta === null) return <span className="text-[11px] text-zinc-600">too few</span>
  const up = t.delta > 0
  return (
    <span className={`inline-flex items-center gap-0.5 text-xs font-medium tabular-nums ${t.delta === 0 ? 'text-zinc-500'
      : up ? 'text-emerald-700 dark:text-emerald-400' : 'text-red-700 dark:text-red-400'}`}>
      {t.delta !== 0 && (up ? <TrendingUp className="h-3 w-3" /> : <TrendingDown className="h-3 w-3" />)}
      {up ? '+' : ''}{t.delta}
    </span>
  )
}

function TopicList({ title, icon: Icon, good, topics }: { title: string; icon: typeof TrendingUp; good: boolean; topics: Topic[] }) {
  return (
    <div className="min-w-0 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
      <h4 className="mb-3 flex items-center gap-1.5 text-sm font-semibold text-zinc-100">
        <Icon className={`h-4 w-4 ${good ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'}`} />{title}
      </h4>
      {topics.length === 0 ? (
        <p className="text-xs text-zinc-500">
          {good ? 'No topic has gone up by 10 points yet.' : 'No topic has gone down by 10 points.'} A topic needs 4 answers or more to say.
        </p>
      ) : (
        <ul className="flex flex-col gap-2">
          {topics.map((t) => (
            <li key={t.id} className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-3">
              <span className="min-w-0">
                <span className="block truncate text-sm text-zinc-200" title={t.label}>{t.label}</span>
                <span className="block text-[11px] tabular-nums text-zinc-500">{t.early}% → {t.late}% · {plural(t.n, 'answer')}</span>
              </span>
              <Sparkline values={t.spark.map((p) => p.v)} />
              <span className="w-10 text-right"><Change t={t} /></span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function AllTopics({ topics, docs, count }: { topics: Topic[]; docs: Topic[]; count: number }) {
  const [open, setOpen] = useState(false)
  const [by, setBy] = useState<'topic' | 'doc'>('topic')
  const rows = by === 'topic' ? topics : docs
  if (!topics.length) return null
  return (
    <section className="min-w-0 rounded-2xl border border-zinc-800 bg-zinc-900/40">
      <button onClick={() => setOpen((v) => !v)} aria-expanded={open} className="flex w-full items-center gap-2 p-4 text-left">
        <BookOpen className="h-4 w-4 text-zinc-500" />
        <span className="text-sm font-semibold text-zinc-100">Every topic</span>
        <span className="text-xs text-zinc-500">{plural(count, 'topic')} · {plural(docs.length, 'document')}</span>
        <ChevronDown className={`ml-auto h-4 w-4 text-zinc-500 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div className="border-t border-zinc-800 p-4 pt-3">
          <div className="mb-3 inline-flex gap-0.5 rounded-lg bg-zinc-800/60 p-0.5" role="radiogroup" aria-label="Group by">
            {([['topic', 'By topic'], ['doc', 'By document']] as const).map(([id, label]) => (
              <button key={id} role="radio" aria-checked={by === id} onClick={() => setBy(id)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${by === id ? 'bg-zinc-900 text-zinc-100 ring-1 ring-zinc-700' : 'text-zinc-400 hover:text-zinc-200'}`}>{label}</button>
            ))}
          </div>
          <div className="max-h-96 overflow-auto rounded-xl border border-zinc-800">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-zinc-900 text-zinc-500">
                <tr>
                  <th className="px-3 py-2 font-medium">{by === 'topic' ? 'Topic' : 'Document'}</th>
                  <th className="px-3 py-2 text-right font-medium">Answers</th>
                  <th className="px-3 py-2 text-right font-medium">Mean</th>
                  <th className="px-3 py-2 text-right font-medium">Latest</th>
                  <th className="px-3 py-2 font-medium">Over time</th>
                  <th className="px-3 py-2 text-right font-medium">Change</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800 text-zinc-300">
                {rows.map((t) => (
                  <tr key={t.id}>
                    <td className="max-w-[18rem] truncate px-3 py-1.5" title={t.label}>{t.label}</td>
                    <td className="px-3 py-1.5 text-right tabular-nums">{t.n}</td>
                    <td className="px-3 py-1.5 text-right tabular-nums">{t.mean}%</td>
                    <td className={`px-3 py-1.5 text-right tabular-nums ${scoreTone(t.latest)}`}>{t.latest}%</td>
                    <td className="px-3 py-1"><Sparkline values={t.spark.map((p) => p.v)} width={64} height={18} /></td>
                    <td className="px-3 py-1.5 text-right"><Change t={t} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  )
}

function HowToRead() {
  const [open, setOpen] = useState(false)
  return (
    <section className="rounded-2xl border border-zinc-800">
      <button onClick={() => setOpen((v) => !v)} aria-expanded={open} className="flex w-full items-center gap-2 px-4 py-3 text-left">
        <Info className="h-4 w-4 text-zinc-500" />
        <span className="text-sm font-medium text-zinc-300">How to read these, like a model's training curves</span>
        <ChevronDown className={`ml-auto h-4 w-4 text-zinc-500 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div className="flex flex-col gap-2 border-t border-zinc-800 px-4 py-3 text-xs leading-relaxed text-zinc-400">
          <p><b className="text-zinc-200">Accuracy</b> is the exam score: right counts 1, partly right ½.</p>
          <p>
            <b className="text-zinc-200">Loss</b> scores each answer by how close it came to what its documents say, as −ln p:
            a right answer costs about 0.05, a wrong one about 3.0. A wrong answer weighs far more than a partly right one gains
            back, so loss falls only when the wrong answers go. <b className="text-zinc-200">Perplexity</b> is e<sup>loss</sup>:
            near 1 when it knows its material, up to 20 when it knows none of it.
          </p>
          <p>
            <b className="text-zinc-200">New questions</b> are its held-out set: they show what it really knows.
            <b className="text-zinc-200"> Asked again</b> after teaching is its training set: it shows what the teaching left.
            When the asked-again loss falls and the new-questions loss doesn't, the lessons fix the questions taught but don't
            reach the rest of its documents — read the parts it misses, or teach rules rather than single answers.
          </p>
          <p>
            <b className="text-zinc-200">Taught, then right</b> is how much of the teaching baked in. The untaught wrong answers
            that came right anyway show how much is chance: a model doesn't answer the same way twice.
            <b className="text-zinc-200"> Covered</b> is how much of its documents the exams have asked about — loops lean to the
            sections not asked yet, like a training run working through its data.
          </p>
        </div>
      )}
    </section>
  )
}
