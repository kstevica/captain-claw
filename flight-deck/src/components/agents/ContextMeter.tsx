import { useEffect, useMemo, useRef, useState } from 'react'
import { X } from 'lucide-react'
import { contextBreakdown, fmtShare, fmtTokens, type ContextWindow } from './contextWindow'

// A ring in the chat header with the share of the context window the agent's
// last request used; a click opens what used it — messages, tools, system
// prompt, skills, profile, memory — and how much room is left.

// Colours that read on both themes (the light theme darkens amber-400).
const level = (pct: number) =>
  pct >= 90 ? { ring: 'text-red-500', text: 'text-red-500' }
    : pct >= 70 ? { ring: 'text-amber-400', text: 'text-amber-400' }
      : { ring: 'text-emerald-500', text: 'text-zinc-200' }

export function ContextMeter({ window: w }: { window: ContextWindow | null | undefined }) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const b = useMemo(() => (w ? contextBreakdown(w) : null), [w])

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  if (!w || !b) return null
  const lv = level(b.pct)
  const r = 6
  const circ = 2 * Math.PI * r
  const filled = Math.min(1, b.used / b.budget) * circ

  return (
    <div className="relative mr-1" ref={ref}>
      <button
        onClick={() => setOpen((o) => !o)}
        title={`Context: ${b.pct}% used (${fmtTokens(b.used)} of ${fmtTokens(b.budget)}) — what's using it`}
        aria-label={`Context ${b.pct}% used`}
        aria-expanded={open}
        className={`flex items-center gap-1 rounded px-1 py-1 text-[10px] font-semibold tabular-nums transition-colors ${
          open ? 'bg-zinc-800 text-zinc-200' : 'text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300'
        }`}
      >
        <svg viewBox="0 0 16 16" className="h-4 w-4 -rotate-90">
          <circle cx="8" cy="8" r={r} fill="none" strokeWidth="2.5" className="stroke-zinc-700" />
          <circle
            cx="8" cy="8" r={r} fill="none" strokeWidth="2.5" stroke="currentColor"
            strokeDasharray={`${filled} ${circ}`} strokeLinecap="round" className={lv.ring}
          />
        </svg>
        <span className="leading-none">{b.pct}%</span>
      </button>
      {open && (
        <div
          role="dialog"
          aria-label="Context usage"
          className="absolute right-0 top-full z-50 mt-1 w-80 max-w-[calc(100vw-1.5rem)] rounded-lg border border-zinc-700 bg-zinc-900 p-3 text-xs text-zinc-300 shadow-xl"
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="text-sm font-semibold text-zinc-100">Context</span>
            <button
              onClick={() => setOpen(false)}
              className="rounded p-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300"
              aria-label="Close"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="mb-1.5 flex items-baseline justify-between">
            <span className={`text-sm font-semibold ${lv.text}`}>{b.pct}% used</span>
            <span className="tabular-nums text-zinc-400">{fmtTokens(b.used)} / {fmtTokens(b.budget)}</span>
          </div>
          <div className="relative mb-2 flex h-2 w-full gap-px overflow-hidden rounded-full bg-zinc-800">
            {b.parts.map((p) => (
              <div
                key={p.key}
                className={`${p.color} h-full`}
                style={{ width: `${(p.tokens / Math.max(b.budget, b.used)) * 100}%` }}
                title={`${p.label}: ${fmtTokens(p.tokens)}`}
              />
            ))}
            {b.compactAt > 0 && (
              <div
                className="absolute inset-y-0 w-0.5 bg-zinc-100/80"
                style={{ left: `${(b.compactAt / b.budget) * 100}%` }}
                title={`Older messages are summarised at about ${fmtTokens(b.compactAt)}`}
              />
            )}
          </div>
          {b.compactAt > 0 && (
            <p className="mb-2 text-[11px] leading-snug text-zinc-500">
              Older messages are summarised when the context reaches about{' '}
              <span className="tabular-nums text-zinc-300">{fmtTokens(b.compactAt)}</span>{' '}
              ({fmtShare(b.compactAt, b.budget)}).
            </p>
          )}
          <ul className="space-y-1">
            {b.parts.map((p) => (
              <li key={p.key} className="flex items-center gap-2" title={p.hint}>
                <span className={`h-2.5 w-2.5 shrink-0 rounded-sm ${p.color}`} />
                <span className="min-w-0 flex-1 truncate">{p.label}</span>
                <span className="w-14 text-right tabular-nums text-zinc-400">{fmtTokens(p.tokens)}</span>
                <span className="w-11 text-right tabular-nums text-zinc-500">{fmtShare(p.tokens, b.budget)}</span>
              </li>
            ))}
            <li className="flex items-center gap-2 border-t border-zinc-800 pt-1">
              <span className="h-2.5 w-2.5 shrink-0 rounded-sm border border-zinc-600 bg-zinc-800" />
              <span className="flex-1">Free space</span>
              <span className="w-14 text-right tabular-nums text-zinc-400">{fmtTokens(b.free)}</span>
              <span className="w-11 text-right tabular-nums text-zinc-500">{fmtShare(b.free, b.budget)}</span>
            </li>
          </ul>
          <p className="mt-2 border-t border-zinc-800 pt-2 text-[11px] leading-snug text-zinc-500">
            Measured on the agent's last request
            {w.includedMessages > 0 && <> · {w.includedMessages} messages sent</>}
            {w.droppedMessages > 0 && <> · {w.droppedMessages} older left out to fit</>}
            {w.reasoningTokens > 0 && <> · {fmtTokens(w.reasoningTokens)} of it the model's reasoning</>}
          </p>
        </div>
      )}
    </div>
  )
}
