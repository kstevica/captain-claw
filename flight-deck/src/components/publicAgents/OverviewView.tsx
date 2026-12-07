// The Public console's Overview: what the agent's visitors did today or over
// the last 7, 30 or 90 days, read by Flight Deck from the agent's own conversations
// (public_activity.py) — when they came, what they asked, which tools the
// agent used for them, what it made, and who came most. Every question,
// file and visitor opens their conversation.

import { useEffect, useMemo, useState } from 'react'
import {
  CalendarClock, FileText, Loader2, MessageSquareText, MessagesSquare, RotateCcw, Sparkles, UserRound, Users,
} from 'lucide-react'
import { getActivity, type Activity, type ActivityWindow } from '../../services/publicAgents'
import { Button } from '../console/parts'
import { ChartCard, ColumnChart, RankedBars, type Column } from './charts'
import { seen, zoneName } from './when'

const WINDOWS: { value: ActivityWindow; label: string }[] = [
  { value: 1, label: 'Today' },
  { value: 7, label: 'Last 7 days' },
  { value: 30, label: 'Last 30 days' },
  { value: 90, label: 'Last 90 days' },
]
const WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

function dayLabel(day: string, short: boolean): string {
  const d = new Date(`${day}T12:00:00`)
  if (Number.isNaN(d.getTime())) return day
  return d.toLocaleDateString(undefined, short ? { weekday: 'short', day: 'numeric' } : { day: 'numeric', month: 'short' })
}

function Tile({ icon: Icon, label, value, sub }: { icon: typeof Users; label: string; value: number; sub?: string }) {
  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 px-4 py-3">
      <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-500">
        <Icon className="h-3.5 w-3.5" />{label}
      </div>
      <div className="mt-1 text-2xl font-semibold tracking-tight text-zinc-100">{value.toLocaleString()}</div>
      {sub && <div className="mt-0.5 truncate text-[11px] text-zinc-500">{sub}</div>}
    </div>
  )
}

function Panel({ title, hint, children, className = '' }: { title: string; hint?: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={`rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4 sm:p-5 ${className}`}>
      <h3 className="text-sm font-semibold text-zinc-100">{title}</h3>
      {hint && <p className="mt-0.5 text-xs text-zinc-500">{hint}</p>}
      <div className="mt-3">{children}</div>
    </section>
  )
}

export function OverviewView({ agentRef, tick, onOpen, onVisitor }: {
  agentRef: string
  /** Changes when the owner asks for fresh numbers. */
  tick: number
  onOpen: (sessionId: string) => void
  onVisitor: (codeId: string) => void
}) {
  const [days, setDays] = useState<ActivityWindow>(30)
  const [data, setData] = useState<Activity | null>(null)
  const [error, setError] = useState('')
  const [again, setAgain] = useState(0)
  // The request last answered: until this one is, the last numbers stay, dimmed.
  const key = `${agentRef}:${days}:${tick}:${again}`
  const [answered, setAnswered] = useState('')
  const loading = answered !== key

  useEffect(() => {
    let live = true
    getActivity(agentRef, days, zoneName())
      .then((a) => { if (live) { setData(a); setError('') } })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : 'Couldn’t load the overview') })
      .finally(() => { if (live) setAnswered(key) })
    return () => { live = false }
  }, [agentRef, days, key])

  const daily: Column[] = useMemo(() => (data?.per_day || []).map((d) => ({
    key: d.day, label: dayLabel(d.day, data!.days === 7), value: d.questions,
    detail: d.visitors ? `${d.visitors} ${d.visitors === 1 ? 'visitor' : 'visitors'}` : undefined,
  })), [data])
  const hourly: Column[] = useMemo(() => (data?.hours || []).map((v, h) => ({
    key: String(h), label: `${String(h).padStart(2, '0')}:00`, value: v,
  })), [data])
  const weekly: Column[] = useMemo(() => (data?.weekdays || []).map((v, i) => ({
    key: WEEKDAYS[i], label: WEEKDAYS[i], value: v,
  })), [data])

  if (!data) {
    return (
      <div className="flex flex-col items-center justify-center gap-3 py-20 text-sm text-zinc-500">
        {error ? (
          <>
            <p className="text-red-600 dark:text-red-400">{error}</p>
            <Button icon={RotateCcw} onClick={() => setAgain((n) => n + 1)}>Try again</Button>
          </>
        ) : <Loader2 className="h-5 w-5 animate-spin" />}
      </div>
    )
  }

  const t = data.totals
  const quiet = t.questions === 0 && t.scheduled_runs === 0
  const today = data.days === 1
  const span = today ? 'today' : `in the last ${data.days} days`
  const n = daily.length
  const dayTicks = n <= 7 ? daily.map((_, i) => i) : [0, Math.round((n - 1) / 3), Math.round((2 * (n - 1)) / 3), n - 1]

  return (
    <div className={`mx-auto max-w-6xl space-y-4 transition-opacity ${loading ? 'opacity-60' : ''}`}>
      <div className="flex flex-wrap items-center gap-2">
        <div role="radiogroup" aria-label="Period" className="inline-flex rounded-xl border border-zinc-800 bg-zinc-950/60 p-0.5 text-xs">
          {WINDOWS.map((w) => (
            <button key={w.value} type="button" role="radio" aria-checked={days === w.value} onClick={() => setDays(w.value)}
              className={`rounded-lg px-3 py-1 font-medium transition-colors ${days === w.value ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-200'}`}>
              {w.label}
            </button>
          ))}
        </div>
        {loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-500" />}
        <span className="ml-auto text-[11px] text-zinc-500">Times in {data.tz.replace(/_/g, ' ')}</span>
      </div>

      {error && <p role="alert" className="text-xs text-red-600 dark:text-red-400">{error}</p>}
      {!data.available && (
        <p className="rounded-xl border border-amber-500/30 bg-amber-500/5 px-4 py-2.5 text-xs leading-relaxed text-amber-700 dark:text-amber-300">
          Flight Deck can’t read this agent’s conversations from here, so only its codes are counted.
        </p>
      )}

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        <Tile icon={MessageSquareText} label="Questions" value={t.questions} sub={`${t.replies.toLocaleString()} replies`} />
        <Tile icon={Users} label={today ? 'Visitors today' : 'Visitors who asked'} value={t.active}
          sub={`of ${t.visitors} · ${t.new} new · ${t.returning} came back`} />
        <Tile icon={MessagesSquare} label="Conversations" value={t.conversations} />
        <Tile icon={FileText} label="Files made" value={t.files}
          sub={t.uploads ? `${t.uploads} sent by visitors` : undefined} />
        <Tile icon={CalendarClock} label="Scheduled runs" value={t.scheduled_runs} />
      </div>

      {quiet ? (
        <div className="flex flex-col items-center rounded-2xl border border-dashed border-zinc-800 px-6 py-12 text-center">
          <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
            <Sparkles className="h-5 w-5" />
          </span>
          <div className="mt-3 text-sm font-medium text-zinc-200">No visitor questions {span}</div>
          <p className="mt-1 max-w-sm text-xs leading-relaxed text-zinc-500">
            When visitors chat with the agent, you’ll see here when they come, what they ask and what it makes for them.
          </p>
        </div>
      ) : (
        <>
          {today ? (
            <ChartCard title="Questions today, by hour" hint={`Visitors’ own messages, scheduled runs not counted`}
              table={{ head: ['Hour', 'Questions'], rows: hourly.map((h) => [h.label, h.value]) }}>
              <ColumnChart data={hourly} labelled={[0, 3, 6, 9, 12, 15, 18, 21]} unit={['question', 'questions']} height={148} />
            </ChartCard>
          ) : (
            <>
              <ChartCard title="Questions each day" hint={`Visitors’ own messages, scheduled runs not counted`}
                table={{ head: ['Day', 'Questions', 'Visitors'], rows: (data.per_day || []).map((d) => [dayLabel(d.day, false), d.questions, d.visitors]) }}>
                <ColumnChart data={daily} labelled={dayTicks} unit={['question', 'questions']} height={148} />
              </ChartCard>

              <div className="grid gap-4 lg:grid-cols-3">
                <ChartCard className="lg:col-span-2" title="Time of day"
                  table={{ head: ['Hour', 'Questions'], rows: hourly.map((h) => [h.label, h.value]) }}>
                  <ColumnChart data={hourly} labelled={[0, 6, 12, 18, 23]} unit={['question', 'questions']} height={112} />
                </ChartCard>
                <ChartCard title="Day of the week"
                  table={{ head: ['Day', 'Questions'], rows: weekly.map((w) => [w.label, w.value]) }}>
                  <ColumnChart data={weekly} labelled={weekly.map((_, i) => i)} unit={['question', 'questions']} height={112} />
                </ChartCard>
              </div>
            </>
          )}

          <div className="grid gap-4 lg:grid-cols-2">
            <Panel title="What they ask about" hint="The agent’s topics from visitors’ conversations">
              <RankedBars empty="No topics yet — the agent sorts conversations into topics as they happen."
                rows={data.topics.map((tp) => ({
                  key: tp.label, label: tp.label, value: tp.visitors,
                  text: `${tp.visitors} ${tp.visitors === 1 ? 'visitor' : 'visitors'} · ${tp.asked} ${tp.asked === 1 ? 'ask' : 'asks'}`,
                  sub: tp.summary || undefined, title: tp.summary || undefined,
                }))} />
              {data.terms.length > 0 && (
                <div className="mt-4 border-t border-zinc-800 pt-3">
                  <div className="mb-2 text-[11px] font-medium text-zinc-500">Words they use most</div>
                  <ul className="flex flex-wrap gap-1.5">
                    {data.terms.map((w) => (
                      <li key={w.term} className="inline-flex items-center gap-1 rounded-full border border-zinc-800 bg-zinc-950/50 px-2 py-0.5 text-[11px] text-zinc-300">
                        {w.term}<span className="tabular-nums text-zinc-500">{w.count}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </Panel>
            <Panel title="How the agent helps them" hint="Tools it used in visitors’ conversations">
              <RankedBars empty="It answered without tools."
                rows={data.tools.map((tl) => ({
                  key: tl.name, label: <span className="font-mono">{tl.name}</span>, value: tl.count,
                  text: `${tl.count.toLocaleString()}× · ${tl.visitors} ${tl.visitors === 1 ? 'visitor' : 'visitors'}`,
                }))} />
            </Panel>
          </div>

          <div className="grid gap-4 lg:grid-cols-5">
            <Panel className="lg:col-span-3" title="Latest questions" hint="Open one to read the conversation">
              <ul className="-mx-2 divide-y divide-zinc-800/70">
                {data.recent.map((q, i) => (
                  <li key={`${q.session_id}-${i}`}>
                    <button type="button" onClick={() => onOpen(q.session_id)}
                      className="block w-full rounded-lg px-2 py-2 text-left hover:bg-zinc-800/50">
                      <span className="line-clamp-2 text-sm text-zinc-200">{q.text}</span>
                      <span className="mt-0.5 flex items-center gap-1.5 text-[11px] text-zinc-500">
                        <UserRound className="h-3 w-3" />{q.visitor.name}<span aria-hidden="true">·</span>{seen(q.ts)}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </Panel>
            <div className="space-y-4 lg:col-span-2">
              <Panel title="Who comes most">
                <RankedBars empty="No one asked yet."
                  rows={data.visitors.map((v) => ({
                    key: v.code_id, label: v.name, value: v.questions,
                    text: `${v.questions} ${v.questions === 1 ? 'question' : 'questions'}`,
                    sub: `${v.days} ${v.days === 1 ? 'day' : 'days'} · ${v.conversations} ${v.conversations === 1 ? 'chat' : 'chats'}${v.files ? ` · ${v.files} ${v.files === 1 ? 'file' : 'files'}` : ''} · ${seen(v.last)}`,
                    onClick: () => onVisitor(v.code_id),
                  }))} />
              </Panel>
              {data.files.length > 0 && (
                <Panel title="Files it made">
                  <ul className="-mx-2 space-y-0.5">
                    {data.files.map((f, i) => (
                      <li key={`${f.session_id}-${f.name}-${i}`}>
                        <button type="button" onClick={() => onOpen(f.session_id)}
                          className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left hover:bg-zinc-800/50">
                          <FileText className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                          <span className="min-w-0 flex-1 truncate text-xs text-zinc-200">{f.name}</span>
                          <span className="shrink-0 text-[11px] text-zinc-500">{f.visitor.name} · {seen(f.ts)}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </Panel>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
