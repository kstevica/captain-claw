import type { LoopOverview } from '../../services/agentExam'
import type { LoopSettings } from './ExamLoop'

// Words and numbers the exam views share (AgentExamDialog, ExamLoop, ExamProgress).

export const message = (e: unknown) => (e instanceof Error ? e.message : String(e))
export const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`
export const kTokens = (n: number) => (n >= 1_000_000 ? `${(n / 1_000_000).toFixed(1)}M` : n >= 1000 ? `${Math.round(n / 1000)}k` : `${n}`)
export const when = (epoch: number) => new Date(epoch * 1000).toLocaleString(undefined, {
  month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
})
/** A span of seconds as a person says it: 40 s, 12 min, 3 h 10 min, 2 days 4 h. */
export const duration = (seconds: number) => {
  const s = Math.max(0, Math.round(seconds))
  if (s >= 86400) return `${Math.floor(s / 86400)} day${s >= 172800 ? 's' : ''} ${Math.round((s % 86400) / 3600)} h`
  if (s >= 3600) return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`
  return s >= 60 ? `${Math.round(s / 60)} min` : `${s} s`
}
export const scoreTone = (pct: number | null) =>
  pct === null ? 'text-zinc-500' : pct >= 80 ? 'text-emerald-600 dark:text-emerald-400'
    : pct >= 50 ? 'text-amber-600 dark:text-amber-400' : 'text-red-600 dark:text-red-400'
export const scoreBar = (pct: number | null) =>
  pct === null ? 'bg-zinc-600' : pct >= 80 ? 'bg-emerald-500' : pct >= 50 ? 'bg-amber-500' : 'bg-red-500'

/** The chart slots (.fd-viz in index.css), in their fixed order: a series keeps its slot whatever else is shown. */
export const VIZ = ['var(--viz-1)', 'var(--viz-2)', 'var(--viz-3)', 'var(--viz-4)', 'var(--viz-5)']

/** Exponential smoothing as training dashboards do it, debiased so the first values aren't pulled to 0. */
export function smooth(values: number[], weight: number): number[] {
  if (weight <= 0) return values
  let last = 0
  return values.map((v, n) => {
    last = last * weight + (1 - weight) * v
    return last / (1 - weight ** (n + 1))
  })
}

/** *settings* held to the largest loop allowed (*lim*) and the questions there are (*most*). */
export function withinLimits(settings: LoopSettings, lim: LoopOverview['limits'], most = Infinity): LoopSettings {
  return {
    ...settings,
    rounds: Math.min(settings.rounds, lim?.rounds ?? settings.rounds),
    count: Math.max(1, Math.min(settings.count, lim?.count ?? settings.count, most || settings.count)),
  }
}
