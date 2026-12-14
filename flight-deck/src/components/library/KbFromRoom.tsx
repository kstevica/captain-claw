import { useEffect, useState } from 'react'
import { Check, FolderLock, Loader2, X } from 'lucide-react'
import { kbApi, type KbRoomCopy } from '../../services/knowledgeBases'
import type { RoomSummary } from '../../services/roomsApi'
import { libraryIconBtn as iconBtn } from './libraryParts'

// ── A knowledge base from a data room ─────────────────────────────────
//
// The person picks one of their data rooms; its released files go into a new
// knowledge base as Claude reads them — every name a token (/fd/kb/from-room).
// Agents attached to it, on any model, see tokens only; the person reads their
// answers with the real names in the chat ("Real names"). Its name defaults to
// the room's codename, because agents see it.

export function KbFromRoomDialog({ rooms, onClose, onDone }: {
  rooms: RoomSummary[]
  onClose: () => void
  onDone: (res: KbRoomCopy) => void
}) {
  const ready = rooms.filter((r) => r.counts.released > 0)
  const [picked, setPicked] = useState<RoomSummary | null>(ready[0] ?? null)
  const [name, setName] = useState(ready[0]?.codename ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || busy) return
      e.stopImmediatePropagation()
      onClose()
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [busy, onClose])

  const pick = (r: RoomSummary) => {
    // The name follows the room unless the person changed it.
    if (!picked || name.trim() === picked.codename) setName(r.codename)
    setPicked(r)
  }

  const submit = async () => {
    if (!picked || busy) return
    setBusy(true)
    setError('')
    try {
      onDone(await kbApi.fromRoom(picked.id, name.trim() || picked.codename))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-[60] flex items-end justify-center bg-black/60 wide:items-center wide:p-4" onClick={() => !busy && onClose()}>
      <div role="dialog" aria-label="From a data room" onClick={(e) => e.stopPropagation()}
        className="flex max-h-[90vh] w-full max-w-lg flex-col rounded-t-2xl border border-zinc-800 bg-zinc-950 pb-[env(safe-area-inset-bottom)] shadow-2xl wide:rounded-2xl wide:pb-0">
        <div className="flex items-center gap-3 border-b border-zinc-800 px-5 py-3.5">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-fuchsia-500/10 text-fuchsia-600 dark:text-fuchsia-400">
            <FolderLock className="h-4 w-4" />
          </span>
          <h3 className="min-w-0 flex-1 truncate text-[15px] font-semibold text-zinc-100">A knowledge base from a data room</h3>
          <button onClick={onClose} disabled={busy} className={iconBtn} aria-label="Close"><X className="h-4 w-4" /></button>
        </div>
        <form className="flex min-h-0 flex-col gap-4 overflow-y-auto px-5 py-4" onSubmit={(e) => { e.preventDefault(); void submit() }}>
          <p className="text-xs leading-relaxed text-zinc-400">
            Its released files go in as Claude reads them: every name, company and number a token like ⟦ORG_7⟧.
            The agents you attach it to search them on any model and never see a name. In a chat, <span className="font-medium text-zinc-200">Real names</span> shows
            you their answers with the names — here, and to you alone.
          </p>
          <div>
            <p className="fd-section-label mb-2">Data room</p>
            <ul className="divide-y divide-zinc-800 overflow-hidden rounded-2xl border border-zinc-800">
              {rooms.map((r) => {
                const on = picked?.id === r.id
                const off = r.counts.released === 0
                return (
                  <li key={r.id}>
                    <button type="button" disabled={off || busy} onClick={() => pick(r)} aria-pressed={on}
                      className={`flex w-full items-center gap-3 px-4 py-2.5 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${on ? 'bg-violet-500/[0.07]' : 'hover:bg-zinc-900/60'}`}>
                      <span className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border ${on ? 'border-violet-500 bg-violet-600 text-white' : 'border-zinc-700'}`}>
                        {on && <Check className="h-3 w-3" />}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-sm font-medium text-zinc-100">{r.codename}</span>
                        <span className="block truncate text-[11px] text-zinc-500">
                          {[r.name, off ? 'nothing released yet' : `${r.counts.released} released file${r.counts.released === 1 ? '' : 's'}`]
                            .filter(Boolean).join(' · ')}
                        </span>
                      </span>
                    </button>
                  </li>
                )
              })}
            </ul>
          </div>
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-zinc-500">Name</span>
            <input value={name} maxLength={120} onChange={(e) => setName(e.target.value)} disabled={!picked}
              className="h-10 w-full rounded-xl border border-zinc-800 bg-zinc-900 px-3 text-base text-zinc-100 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none wide:text-sm" />
            <span className="mt-1 block text-[11px] text-zinc-500">Agents see this name: keep real names out of it. The room's codename is safe.</span>
          </label>
          {error && <p role="alert" className="rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{error}</p>}
          <div className="flex items-center justify-end gap-2">
            <button type="button" onClick={onClose} disabled={busy}
              className="rounded-xl px-3 py-2 text-sm text-zinc-400 transition-colors hover:bg-zinc-800/60 hover:text-zinc-100">Cancel</button>
            <button type="submit" disabled={!picked || busy}
              className="inline-flex items-center gap-1.5 rounded-xl bg-violet-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors hover:bg-violet-500 disabled:opacity-50">
              {busy && <Loader2 className="h-4 w-4 animate-spin" />} {busy ? 'Copying…' : 'Make it'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
