// Small pieces of the Share dialog's Public side: a dialog inside the Share
// dialog, copy buttons, a meter. Dark-first zinc classes, as the deck's (the
// light theme remaps zinc); coloured text carries its own light/dark pair.

import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Check, Copy, X, type LucideIcon } from 'lucide-react'
import { copyText } from './copy'

/** A copy button that says "Copied" for a moment. */
export function CopyButton({ text, label = 'Copy', copiedLabel = 'Copied', icon: Icon = Copy, className = '', compact = false, boxed = false, title }: {
  text: string
  label?: string
  copiedLabel?: string
  icon?: LucideIcon
  className?: string
  /** Just the icon (the label is its tooltip). */
  compact?: boolean
  /** A bordered button, sized as the console's. */
  boxed?: boolean
  title?: string
}) {
  const [done, setDone] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current) }, [])
  const copy = async () => {
    if (!(await copyText(text))) return
    setDone(true)
    if (timer.current) clearTimeout(timer.current)
    timer.current = setTimeout(() => setDone(false), 1600)
  }
  const Shown = done ? Check : Icon
  return (
    <button
      type="button"
      onClick={copy}
      title={title || label}
      aria-label={compact ? (done ? copiedLabel : label) : undefined}
      className={`inline-flex items-center gap-1.5 font-medium transition-colors ${
        boxed ? 'rounded-xl border border-zinc-700 px-3.5 py-2 text-sm' : compact ? 'rounded-lg p-1.5 text-xs' : 'rounded-lg px-2.5 py-1.5 text-xs'
      } ${done ? 'text-emerald-600 dark:text-emerald-400' : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100'} ${className}`}
    >
      <Shown className={boxed ? 'h-4 w-4' : 'h-3.5 w-3.5'} />
      {!compact && <span aria-live="polite">{done ? copiedLabel : label}</span>}
    </button>
  )
}

/** A dialog over the Share dialog (the console's Dialog sits under it). The
 *  Share dialog lets Escape through to it while one is open
 *  (data-share-layer). */
export function InnerDialog({ title, icon: Icon, onClose, footer, children, wide = false }: {
  title: ReactNode
  icon?: LucideIcon
  onClose: () => void
  footer?: ReactNode
  children: ReactNode
  wide?: boolean
}) {
  const box = useRef<HTMLDivElement | null>(null)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopImmediatePropagation()
      e.preventDefault()
      onClose()
    }
    window.addEventListener('keydown', onKey, true)
    box.current?.querySelector<HTMLElement>('input, textarea, select, button:not([data-close])')?.focus()
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose])
  return (
    <div
      data-share-layer=""
      className="fixed inset-0 z-[70] flex items-end justify-center bg-black/55 p-0 sm:items-center sm:p-4"
      onClick={onClose}
    >
      <div
        ref={box}
        role="dialog"
        aria-modal="true"
        className={`flex max-h-[92dvh] w-full flex-col overflow-hidden rounded-t-2xl border border-zinc-800 bg-zinc-950 shadow-2xl sm:rounded-2xl ${wide ? 'sm:max-w-2xl' : 'sm:max-w-md'}`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-zinc-800 px-5 py-3.5">
          {Icon && (
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
              <Icon className="h-4 w-4" />
            </span>
          )}
          <h3 className="min-w-0 flex-1 truncate text-[15px] font-semibold text-zinc-100">{title}</h3>
          <button data-close onClick={onClose} aria-label="Close" title="Close" className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">{children}</div>
        {footer && (
          <div className="flex flex-wrap items-center justify-end gap-2 border-t border-zinc-800 px-5 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
            {footer}
          </div>
        )}
      </div>
    </div>
  )
}

/** used of limit, as a thin bar (amber from 80%, red when spent); none when
 *  there is no limit. */
export function Meter({ used, limit, className = '' }: { used: number; limit: number; className?: string }) {
  if (!limit) return null
  const f = Math.min(1, used / limit)
  const tone = f >= 1 ? 'bg-red-500' : f >= 0.8 ? 'bg-amber-500' : 'bg-violet-500'
  return (
    <span className={`block h-1 overflow-hidden rounded-full bg-zinc-800 ${className}`} aria-hidden="true">
      <span className={`block h-full rounded-full ${tone}`} style={{ width: `${Math.max(f * 100, used ? 4 : 0)}%` }} />
    </span>
  )
}

/** A small round swatch of an agent's colour. */
export function AccentDot({ accent, className = '' }: { accent: string; className?: string }) {
  return <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${className}`} style={{ background: accent }} aria-hidden="true" />
}
