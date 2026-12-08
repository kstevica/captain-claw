// The visitor's daily allowance, as the header ring and the drawer show it.

import type { Allowance, Quota } from './api'
import { resetsWhen } from './text'

export interface Meter {
  key: 'messages' | 'tokens'
  label: string
  used: number
  limit: number
  fraction: number
}

function meter(key: Meter['key'], label: string, a: Allowance | undefined): Meter | null {
  if (!a || !a.limit) return null
  return { key, label, used: a.used, limit: a.limit, fraction: Math.min(1, a.used / a.limit) }
}

export function meters(q: Quota | null): Meter[] {
  if (!q) return []
  return [meter('messages', 'Messages', q.messages), meter('tokens', 'AI tokens', q.tokens)]
    .filter((m): m is Meter => !!m)
}

/** The fullest of the allowances (0–1), or null when there's no limit. */
export function fullest(q: Quota | null): number | null {
  const ms = meters(q)
  if (!ms.length) return null
  return q?.blocked ? 1 : Math.max(...ms.map((m) => m.fraction))
}

export type Level = 'ok' | 'warn' | 'spent'

export function level(q: Quota | null): Level {
  if (q?.blocked) return 'spent'
  const f = fullest(q)
  return f != null && f >= 0.8 ? 'warn' : 'ok'
}

export function compact(n: number): string {
  if (n < 1000) return String(n)
  if (n < 1_000_000) return `${(n / 1000).toFixed(n < 10_000 ? 1 : 0).replace(/\.0$/, '')}k`
  return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`
}

/** One line on what's left, for the composer and the drawer. */
export function spentLine(q: Quota | null): string {
  if (!q?.blocked) return ''
  const when = resetsWhen(q.resets_at)
  if (q.blocked === 'agent') return `The agent has reached its limit for today. It’s back ${when}.`
  // The deck's limit for creators' visitors (usage_quota's breaker).
  if (q.blocked === 'busy') return `The agent is busy for today. It’s back ${when}.`
  return `You’ve used today’s allowance. It resets ${when}.`
}
