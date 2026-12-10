import { useEffect, useId, useState, type ReactNode } from 'react'
import type { Clock } from 'lucide-react'
import { scoreTone } from './examFormat'

// Pieces the exam views share (AgentExamDialog, ExamLoop, ExamProgress).

/** An exam score as a ring, drawn in on arrival and coloured by how good it is. */
export function ScoreRing({ pct, size = 96 }: { pct: number | null; size?: number }) {
  const gradient = `fd-ring-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  const [drawn, setDrawn] = useState(0)
  useEffect(() => {
    const f = requestAnimationFrame(() => setDrawn(pct ?? 0))
    return () => cancelAnimationFrame(f)
  }, [pct])
  const r = 34
  const c = 2 * Math.PI * r
  const [from, to] = pct === null ? ['#71717a', '#52525b'] : pct >= 80 ? ['#34d399', '#059669']
    : pct >= 50 ? ['#fbbf24', '#d97706'] : ['#f87171', '#dc2626']
  return (
    <div className="relative shrink-0 self-center" style={{ width: size, height: size }}>
      <svg viewBox="0 0 80 80" className="h-full w-full -rotate-90" aria-hidden>
        <defs>
          <linearGradient id={gradient} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor={from} />
            <stop offset="1" stopColor={to} />
          </linearGradient>
        </defs>
        <circle cx="40" cy="40" r={r} className="fill-none stroke-zinc-800" strokeWidth="6" />
        <circle cx="40" cy="40" r={r} fill="none" stroke={`url(#${gradient})`} strokeWidth="6" strokeLinecap="round"
          strokeDasharray={`${(c * drawn) / 100} ${c}`} style={{ transition: 'stroke-dasharray 900ms cubic-bezier(.2,.8,.2,1)' }} />
      </svg>
      <span className={`absolute inset-0 flex items-center justify-center font-bold tabular-nums tracking-tight ${scoreTone(pct)}`}
        style={{ fontSize: Math.round(size * 0.25) }}>
        {pct === null ? '—' : <>{pct}<span className="font-semibold opacity-70" style={{ fontSize: Math.round(size * 0.13) }}>%</span></>}
      </span>
    </div>
  )
}

export function Meta({ icon: Icon, children }: { icon: typeof Clock; children: ReactNode }) {
  return (
    <span className="inline-flex max-w-full items-center gap-1 rounded-md bg-zinc-800/70 px-2 py-0.5 text-[11px] text-zinc-400">
      <Icon className="h-3 w-3 shrink-0 text-zinc-500" /><span className="truncate">{children}</span>
    </span>
  )
}

export function Centered({ children }: { children: ReactNode }) {
  return <div className="flex h-full min-h-[16rem] flex-col items-center justify-center gap-3 p-6 text-center">{children}</div>
}
