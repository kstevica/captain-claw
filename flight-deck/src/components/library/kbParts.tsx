import { useEffect, useState, type ReactNode } from 'react'
import { Loader2, X } from 'lucide-react'
import { libraryIconBtn as iconBtn } from './libraryParts'
import { message, primaryBtn, quietBtn } from './kbText'

// Small parts shared by Library → Knowledge bases and its groups.

export function Chip({ icon, tone = 'off', children }: { icon: ReactNode; tone?: 'on' | 'off'; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 ${tone === 'on'
      ? 'bg-violet-500/10 text-violet-700 dark:text-violet-300' : 'bg-zinc-800 text-zinc-400'}`}>
      {icon}{children}
    </span>
  )
}

export function NameDialog({ title, initial, action, hint, placeholder = 'e.g. Falcon data room', onSubmit, onClose }: {
  title: string; initial: string; action: string; hint: string
  placeholder?: string
  onSubmit: (name: string) => Promise<void>
  onClose: () => void
}) {
  const [name, setName] = useState(initial)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, onClose])
  const submit = async () => {
    const clean = name.trim()
    if (!clean || busy) return
    setBusy(true)
    setError('')
    try {
      await onSubmit(clean)
    } catch (e) {
      setError(message(e))
      setBusy(false)
    }
  }
  return (
    <div className="fixed inset-0 z-[60] flex items-end justify-center bg-black/60 wide:items-center wide:p-4" onClick={() => !busy && onClose()}>
      <div role="dialog" aria-label={title} onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md rounded-t-2xl border border-zinc-800 bg-zinc-950 pb-[env(safe-area-inset-bottom)] shadow-2xl wide:rounded-2xl wide:pb-0">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
          <h3 className="text-[15px] font-semibold text-zinc-100">{title}</h3>
          <button onClick={onClose} disabled={busy} className={iconBtn} aria-label="Close"><X className="h-4 w-4" /></button>
        </div>
        <form className="flex flex-col gap-3 px-5 py-4" onSubmit={(e) => { e.preventDefault(); void submit() }}>
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-zinc-500">Name</span>
            <input autoFocus value={name} maxLength={120} onChange={(e) => setName(e.target.value)}
              className="h-10 w-full rounded-xl border border-zinc-800 bg-zinc-900 px-3 text-base text-zinc-100 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none wide:text-sm"
              placeholder={placeholder} />
          </label>
          <p className="text-xs leading-relaxed text-zinc-500">{hint}</p>
          {error && <p role="alert" className="rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{error}</p>}
          <div className="flex justify-end gap-2 pt-1">
            <button type="button" onClick={onClose} disabled={busy} className={quietBtn}>Cancel</button>
            <button type="submit" disabled={busy || !name.trim()} className={primaryBtn}>
              {busy && <Loader2 className="h-4 w-4 animate-spin" />}{action}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
