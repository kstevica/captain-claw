import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { ArrowRight, BookMarked, Check, Loader2, Share2, X } from 'lucide-react'
import { kbApi, type KbFromAgent } from '../../services/knowledgeBases'
import { mirrorInstructions } from './kbInstructions'
import { libraryIconBtn as iconBtn } from './libraryParts'

// ── Share an agent's knowledge as a knowledge base ────────────────────
//
// "I onboarded one agent and now want specialists": its documents, the facts
// found in them, its glossary and its spreadsheets' tables move into a new
// knowledge base, attached back to it — nothing is read again. It keeps how
// it works. Then the knowledge base can be attached to other agents.

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))
const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`

function movedWords(m: KbFromAgent['moved']): string {
  const parts = [
    m.knowledge && plural(m.knowledge, 'document'), m.facts && plural(m.facts, 'fact'),
    m.glossary && plural(m.glossary, 'term'), m.tables && plural(m.tables, 'table'),
  ].filter(Boolean) as string[]
  return parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}` : parts[0] ?? 'nothing'
}

export function ShareAsKbDialog({ agent, onDone, onClose }: {
  agent: { slug: string; name: string }
  /** It moved: what shows the agent's knowledge reads it again. */
  onDone: (res: KbFromAgent) => void
  onClose: () => void
}) {
  const [name, setName] = useState(`${agent.name}'s knowledge`)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [done, setDone] = useState<KbFromAgent | null>(null)

  // Before the dialogs under it: Escape closes this one only.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopPropagation()
      if (!busy) onClose()
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [busy, onClose])

  const share = async () => {
    const clean = name.trim()
    if (!clean || busy) return
    setBusy(true)
    setError('')
    try {
      const res = await kbApi.fromAgent(agent.slug, clean)
      mirrorInstructions(agent.slug, res)
      setDone(res)
      onDone(res)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  return createPortal(
    <div className="fixed inset-0 z-[80] flex items-end justify-center bg-black/60 wide:items-center wide:p-4" onClick={() => !busy && onClose()}>
      <div role="dialog" aria-label="Share as a knowledge base" onClick={(e) => e.stopPropagation()}
        className="flex max-h-[88vh] w-full max-w-lg flex-col rounded-t-2xl border border-zinc-800 bg-zinc-950 pb-[env(safe-area-inset-bottom)] shadow-2xl wide:rounded-2xl wide:pb-0">
        <div className="flex shrink-0 items-start gap-3 border-b border-zinc-800 px-5 py-3.5">
          <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-400"><Share2 className="h-4 w-4" /></span>
          <span className="min-w-0 flex-1">
            <h3 className="truncate text-[15px] font-semibold text-zinc-100">Share as a knowledge base</h3>
            <p className="truncate text-xs text-zinc-500">{agent.name}’s documents, for other agents too</p>
          </span>
          <button onClick={onClose} disabled={busy} className={iconBtn} aria-label="Close"><X className="h-4 w-4" /></button>
        </div>

        {done ? (
          <div className="flex flex-col items-center gap-3 overflow-y-auto px-5 py-8 text-center">
            <span className="flex h-11 w-11 items-center justify-center rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"><Check className="h-5 w-5" /></span>
            <p className="text-sm font-medium text-zinc-100">{done.kb.name} now holds {movedWords(done.moved)}.</p>
            <p className="max-w-sm text-xs leading-relaxed text-zinc-500">
              It is attached to {agent.name}, which searches it as before{done.running ? '' : ' when it is next switched on'}.
              Attach it to other agents from its page in Library → Knowledge bases.
            </p>
            {done.warnings.length > 0 && (
              <ul className="w-full space-y-1 rounded-xl bg-amber-500/10 px-3 py-2 text-left text-xs text-amber-800 dark:text-amber-200">
                {done.warnings.map((w) => <li key={w}>{w}</li>)}
              </ul>
            )}
          </div>
        ) : (
          <form className="flex min-h-0 flex-col gap-4 overflow-y-auto px-5 py-4" onSubmit={(e) => { e.preventDefault(); void share() }}>
            <div className="grid grid-cols-[1fr_auto_1fr] items-stretch gap-2 text-xs">
              <div className="rounded-xl border border-zinc-800 p-3">
                <p className="mb-1.5 font-medium text-zinc-200">Moves into it</p>
                <p className="leading-relaxed text-zinc-500">Its documents, the facts found in them, its glossary and its spreadsheets’ tables</p>
              </div>
              <span className="flex items-center text-zinc-600"><ArrowRight className="h-4 w-4" /></span>
              <div className="rounded-xl border border-violet-500/30 bg-violet-500/[0.06] p-3">
                <p className="mb-1.5 flex items-center gap-1.5 font-medium text-zinc-200"><BookMarked className="h-3.5 w-3.5 text-violet-600 dark:text-violet-400" /> Attached back</p>
                <p className="leading-relaxed text-zinc-500">{agent.name} searches it as before. Nothing is read again.</p>
              </div>
            </div>
            <p className="text-xs leading-relaxed text-zinc-500">
              {agent.name} keeps how it works: its rules, skills, templates and what its exams taught it.
              Then attach the knowledge base to other agents — specialists that share what it knows.
            </p>
            <label className="block">
              <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-zinc-500">Name</span>
              <input autoFocus value={name} maxLength={120} onChange={(e) => setName(e.target.value)}
                className="h-10 w-full rounded-xl border border-zinc-800 bg-zinc-900 px-3 text-base text-zinc-100 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none wide:text-sm"
                placeholder="e.g. Falcon data room" />
            </label>
            {error && <p role="alert" className="rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{error}</p>}
            <div className="flex flex-col-reverse gap-2 wide:flex-row wide:justify-end">
              <button type="button" onClick={onClose} disabled={busy}
                className="inline-flex h-9 shrink-0 items-center justify-center whitespace-nowrap rounded-full border border-zinc-800 px-3.5 text-sm text-zinc-300 hover:bg-zinc-800/60 disabled:opacity-50">Cancel</button>
              <button type="submit" disabled={busy || !name.trim()}
                className="inline-flex h-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-full bg-violet-600 px-4 text-sm font-medium text-white shadow-sm hover:bg-violet-500 disabled:opacity-50">
                {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Share2 className="h-4 w-4" />} Move into a knowledge base
              </button>
            </div>
          </form>
        )}
        {done && (
          <div className="flex shrink-0 justify-end border-t border-zinc-800 px-5 py-3">
            <button onClick={onClose} className="inline-flex h-9 items-center justify-center gap-1.5 rounded-full bg-violet-600 px-4 text-sm font-medium text-white hover:bg-violet-500">
              <Check className="h-4 w-4" /> Done
            </button>
          </div>
        )}
      </div>
    </div>,
    document.body,
  )
}
