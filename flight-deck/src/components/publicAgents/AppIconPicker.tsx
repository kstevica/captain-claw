import { useEffect, useRef, useState } from 'react'
import { ChevronDown, LayoutGrid } from 'lucide-react'

// ── An app's icon ──
//
// The Icon field: a button showing the app's icon that opens 32 to pick from.
// A build or a file's manifest can give an app another emoji: it stays, and
// shows on the button, until the owner picks one here. "No icon" puts the
// grid symbol back. Escape and a click elsewhere close it, and the Share
// dialog under it stays open (data-share-layer).

/** The icons an owner picks from, with what a screen reader calls each. */
const APP_ICONS: { emoji: string; label: string }[] = [
  { emoji: '📝', label: 'Notes' },
  { emoji: '✅', label: 'Check mark' },
  { emoji: '📋', label: 'Clipboard' },
  { emoji: '📅', label: 'Calendar' },
  { emoji: '⏱️', label: 'Stopwatch' },
  { emoji: '🔔', label: 'Bell' },
  { emoji: '📊', label: 'Bar chart' },
  { emoji: '📈', label: 'Rising chart' },
  { emoji: '💰', label: 'Money bag' },
  { emoji: '🧾', label: 'Receipt' },
  { emoji: '🛒', label: 'Shopping cart' },
  { emoji: '📦', label: 'Package' },
  { emoji: '🏃', label: 'Runner' },
  { emoji: '💪', label: 'Muscle' },
  { emoji: '🥗', label: 'Salad' },
  { emoji: '💧', label: 'Water drop' },
  { emoji: '😴', label: 'Sleep' },
  { emoji: '❤️', label: 'Heart' },
  { emoji: '📚', label: 'Books' },
  { emoji: '🎓', label: 'Graduation cap' },
  { emoji: '💡', label: 'Light bulb' },
  { emoji: '🎯', label: 'Target' },
  { emoji: '⭐', label: 'Star' },
  { emoji: '🗳️', label: 'Ballot box' },
  { emoji: '💬', label: 'Speech bubble' },
  { emoji: '📬', label: 'Mailbox' },
  { emoji: '📍', label: 'Pin' },
  { emoji: '✈️', label: 'Plane' },
  { emoji: '🏠', label: 'House' },
  { emoji: '🐾', label: 'Paw prints' },
  { emoji: '🌱', label: 'Seedling' },
  { emoji: '🎵', label: 'Music' },
]

const COLS = 8

export function AppIconPicker({ value, onChange }: { value: string; onChange: (icon: string) => void }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement | null>(null)
  const trigger = useRef<HTMLButtonElement | null>(null)
  const cells = useRef<(HTMLButtonElement | null)[]>([])
  const at = APP_ICONS.findIndex((i) => i.emoji === value)
  const label = at >= 0 ? APP_ICONS[at].label : value ? 'The app’s own icon' : 'No icon'

  useEffect(() => {
    if (!open) return
    cells.current[Math.max(at, 0)]?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopImmediatePropagation()
      setOpen(false)
      trigger.current?.focus()
    }
    const onDown = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false) }
    window.addEventListener('keydown', onKey, true)
    window.addEventListener('pointerdown', onDown)
    return () => { window.removeEventListener('keydown', onKey, true); window.removeEventListener('pointerdown', onDown) }
    // `at` is read once, when it opens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  const pick = (icon: string) => {
    onChange(icon)
    setOpen(false)
    trigger.current?.focus()
  }

  // Arrows move through the grid, Home/End to its ends.
  const move = (e: React.KeyboardEvent, i: number) => {
    const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: COLS, ArrowUp: -COLS }[e.key]
    let to = step === undefined ? -1 : i + step
    if (e.key === 'Home') to = 0
    if (e.key === 'End') to = APP_ICONS.length - 1
    if (to < 0 || to >= APP_ICONS.length) return
    e.preventDefault()
    cells.current[to]?.focus()
  }

  return (
    <div ref={box} className="relative" {...(open ? { 'data-share-layer': '' } : {})}>
      <button ref={trigger} type="button" onClick={() => setOpen((v) => !v)} aria-haspopup="dialog" aria-expanded={open}
        aria-label={`Icon: ${label}. Choose another`} title="Choose an icon"
        className="flex h-[38px] w-full items-center justify-center gap-1 rounded-xl border border-zinc-700 bg-zinc-950 px-2 transition-colors hover:border-zinc-600 focus:border-violet-500/60 focus:outline-none focus:ring-2 focus:ring-violet-500/15">
        <span className="flex h-6 w-6 items-center justify-center text-lg leading-none" aria-hidden="true">
          {value || <LayoutGrid className="h-4 w-4 text-zinc-500" />}
        </span>
        <ChevronDown className={`h-3.5 w-3.5 shrink-0 text-zinc-500 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
      </button>
      {open && (
        <div role="dialog" aria-label="Choose the app’s icon" data-testid="app-icon-picker"
          className="absolute left-0 top-full z-30 mt-1.5 w-[min(21rem,calc(100vw-2rem))] rounded-2xl border border-zinc-800 bg-zinc-950 p-2 shadow-xl">
          <div role="radiogroup" aria-label="Icons" className="grid grid-cols-8 gap-1">
            {APP_ICONS.map(({ emoji, label: name }, i) => {
              const on = i === at
              return (
                <button key={emoji} ref={(el) => { cells.current[i] = el }} type="button" role="radio" aria-checked={on}
                  aria-label={name} title={name} tabIndex={i === Math.max(at, 0) ? 0 : -1}
                  onClick={() => pick(emoji)} onKeyDown={(e) => move(e, i)}
                  className={`flex aspect-square items-center justify-center rounded-lg text-xl leading-none transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-500/50 ${
                    on ? 'bg-violet-500/15 ring-2 ring-violet-500/60' : 'hover:bg-zinc-800'}`}>
                  <span aria-hidden="true" className="select-none">{emoji}</span>
                </button>
              )
            })}
          </div>
          <div className="mt-2 flex items-center justify-between gap-2 border-t border-zinc-800 px-1 pt-2 text-[11px] text-zinc-500">
            <span className="min-w-0 truncate">
              {at < 0 && value ? <>Now the app’s own: <span className="text-sm">{value}</span></> : 'Shown on the app’s card.'}
            </span>
            <button type="button" onClick={() => pick('')} disabled={!value}
              className="shrink-0 rounded-lg px-2 py-1 font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-40 disabled:hover:bg-transparent">
              No icon
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
