import { useEffect, useState } from 'react'
import { Loader2, TrendingUp } from 'lucide-react'
import { getCreatorsFunnel, type CreatorsFunnel as Funnel } from '../../services/publicAgents'
import { Card, Segmented } from './parts'

// The creators' funnel (C8, plan §5.9): of the people who became creators in a
// period, how many opened Studio, started a new public agent, made a page
// public, had a first and a 10th visitor message, and came back another day;
// and how long they took from becoming a creator to their first public page
// (the goal: under 5 minutes).

type Period = '7' | '30' | '90' | '0'

/** "45 s", "3 min 20 s", "2 h 5 min", "3 days". */
function duration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  if (s < 60) return `${s} s`
  if (s < 3600) return `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ''}`
  if (s < 86_400) return `${Math.floor(s / 3600)} h${Math.floor((s % 3600) / 60) ? ` ${Math.floor((s % 3600) / 60)} min` : ''}`
  const d = Math.round(s / 86_400)
  return `${d} day${d === 1 ? '' : 's'}`
}

export function CreatorsFunnel({ tick = 0 }: { tick?: number }) {
  const [period, setPeriod] = useState<Period>('30')
  const [data, setData] = useState<Funnel | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let live = true
    getCreatorsFunnel(Number(period))
      .then((f) => { if (live) { setData(f); setError('') } })
      .catch((e: unknown) => { if (live) setError(e instanceof Error ? e.message : 'Couldn’t load the funnel') })
    return () => { live = false }
  }, [period, tick])

  const first = data?.steps[0]?.count || 0
  const pub = data?.publish
  const met = pub?.median_seconds != null && pub.median_seconds <= pub.goal_seconds
  const shown = data && String(data.days) === period ? data : null
  return (
    <Card icon={TrendingUp} title="How creators get on" bodyClassName="px-5 py-4"
      hint={data?.counting_since
        ? `People who became creators in the period, and how many of them reached each step since. Counting since ${new Date(data.counting_since).toLocaleDateString()}; admins aren’t counted.`
        : 'People who became creators in the period, and how many of them reached each step since. Admins aren’t counted.'}
      action={
        <Segmented value={period} onChange={setPeriod} label="Period" options={[
          { value: '7', label: '7 days' }, { value: '30', label: '30 days' },
          { value: '90', label: '90 days' }, { value: '0', label: 'All' },
        ]} />
      }>
      {error ? (
        <p className="text-sm text-red-600 dark:text-red-400">{error}</p>
      ) : !shown ? (
        <div className="flex items-center gap-2 py-4 text-sm text-zinc-500"><Loader2 className="h-4 w-4 animate-spin" />Loading…</div>
      ) : !first ? (
        <p className="py-2 text-sm text-zinc-500" data-testid="funnel-empty">
          {shown.counting_since
            ? 'No one became a creator in this period.'
            : 'Nothing counted yet: the deck counts people from when they become creators, from now on.'}
        </p>
      ) : (
        <div className="space-y-4" data-testid="funnel">
          <ol className="space-y-2">
            {shown.steps.map((s, i) => {
              const f = first ? s.count / first : 0
              return (
                <li key={s.step} className="grid grid-cols-[minmax(9rem,14rem)_1fr_5.5rem] items-center gap-3 text-sm" data-testid={`funnel-${s.step}`}>
                  <span className="truncate text-zinc-300"><span className="mr-2 tabular-nums text-zinc-600">{i + 1}</span>{s.label}</span>
                  <span className="h-2 overflow-hidden rounded-full bg-zinc-800" aria-hidden="true">
                    <span className="block h-full rounded-full bg-violet-500" style={{ width: `${Math.max(f * 100, s.count ? 2 : 0)}%` }} />
                  </span>
                  <span className="text-right tabular-nums text-zinc-200">
                    {s.count}{i > 0 && <span className="ml-1.5 text-xs text-zinc-500">{Math.round(f * 100)}%</span>}
                  </span>
                </li>
              )
            })}
          </ol>
          {pub && (
            <p className={`rounded-xl border px-4 py-2.5 text-sm ${pub.median_seconds == null ? 'border-zinc-800 text-zinc-400'
              : met ? 'border-emerald-500/30 bg-emerald-500/5 text-emerald-700 dark:text-emerald-300'
                : 'border-amber-500/30 bg-amber-500/5 text-amber-700 dark:text-amber-300'}`} data-testid="funnel-publish">
              {pub.median_seconds == null
                ? `No one has made a page public yet. The goal: under ${duration(pub.goal_seconds)} from becoming a creator.`
                : <>From becoming a creator to their first public page, half took <span className="font-semibold">{duration(pub.median_seconds)}</span> or
                  less (the goal: under {duration(pub.goal_seconds)}). {pub.under_goal} of {pub.published} made it within the goal.</>}
            </p>
          )}
        </div>
      )}
    </Card>
  )
}
