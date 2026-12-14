import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { AlertTriangle, Check, Loader2, RotateCcw, X } from 'lucide-react'
import { getResettable, resetKnowledge, type ResetCounts, type ResetDone } from '../../services/agentPreset'
import { syncInstructions } from './lessonSync'

// ── Start an agent's knowledge over ──────────────────────────────────
//
// Reset, in its Onboarding's Materials (POST /fd/agent-preset/reset/{slug}):
// what setups gave it always goes — its documents, their tables, its skills
// and the rules, facts and glossary read from them. What it was taught since
// and its exams go when ticked. Nothing is put in its place, and there is no
// undo, so the dialog says what the agent has before anything goes.

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`

function listed(parts: [number, string, string?][]): string {
  const said = parts.filter(([n]) => n > 0).map(([n, one, many]) => plural(n, one, many))
  return said.length ? said.join(' · ') : 'Nothing yet'
}

export function KnowledgeResetDialog({ agent, asUser, onClose, onDone }: {
  agent: { slug: string; name: string }
  /** An admin resetting a user's agent for them: its base goes too. */
  asUser?: string
  onClose: () => void
  /** After a reset: what the page shows is stale. */
  onDone: () => void
}) {
  const [has, setHas] = useState<ResetCounts | null>(null)
  const [busy, setBusy] = useState('')
  const [lessons, setLessons] = useState(false)
  const [exams, setExams] = useState(false)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState('')
  const [done, setDone] = useState<ResetDone | null>(null)

  useEffect(() => {
    let live = true
    getResettable(agent.slug, asUser)
      .then((r) => { if (live) { setHas(r.has); setBusy(r.busy) } })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : String(e)) })
    return () => { live = false }
  }, [agent.slug, asUser])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !working) { e.stopPropagation(); onClose() } }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose, working])

  const go = async () => {
    setWorking(true); setError('')
    try {
      const res = await resetKnowledge(agent.slug, { lessons, exams }, asUser)
      syncInstructions(agent.slug, res)
      setDone(res)
      onDone()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setWorking(false)
    }
  }

  const fromSetups = has && listed([
    [has.documents, 'document'], [has.tables, 'table'], [has.skills, 'skill'], [has.rules, 'rule'],
    [has.facts, 'fact'], [has.glossary, 'glossary term'], [has.templates, 'template'],
  ])
  const nothing = !!has && !has.documents && !has.tables && !has.skills && !has.rules && !has.facts
    && !has.glossary && !has.templates && !(lessons && has.lessons) && !(exams && has.exams)
  const left = done && listed([
    [done.has.documents, 'document'], [done.has.skills, 'skill'], [done.has.rules, 'rule'], [done.has.facts, 'fact'],
    [done.has.lessons, 'lesson'], [done.has.exams, 'exam'],
  ])

  const option = (on: boolean, set: (v: boolean) => void, title: string, detail: string, count: number) => (
    <label className={`flex cursor-pointer items-start gap-3 rounded-xl border px-3 py-2.5 transition-colors ${
      on ? 'border-red-500/40 bg-red-500/5' : 'border-zinc-800 hover:border-zinc-700'}`}>
      <input type="checkbox" checked={on} disabled={working} onChange={(e) => set(e.target.checked)}
        className="mt-0.5 h-4 w-4 shrink-0 accent-red-600" />
      <span className="min-w-0 flex-1">
        <span className="block text-sm text-zinc-200">{title}</span>
        <span className="block text-xs text-zinc-500">{detail}</span>
      </span>
      <span className="shrink-0 text-xs tabular-nums text-zinc-500">{count.toLocaleString()}</span>
    </label>
  )

  return createPortal(
    <div className="fixed inset-0 z-[60] flex items-end justify-center bg-black/60 p-0 sm:items-center sm:p-4"
      onClick={() => { if (!working) onClose() }}>
      <div role="dialog" aria-label={`Reset ${agent.name}'s knowledge`} onClick={(e) => e.stopPropagation()}
        className="w-full max-w-lg rounded-t-2xl border border-zinc-800 bg-zinc-900 p-4 shadow-2xl sm:rounded-2xl">
        <div className="mb-3 flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-red-500/10 text-red-600 dark:text-red-400">
            <RotateCcw className="h-4 w-4" />
          </span>
          <div className="min-w-0 flex-1">
            <h3 className="text-sm font-semibold text-zinc-100">Reset {agent.name}'s knowledge</h3>
            <p className="truncate text-xs text-zinc-500">Start it over, to set it up again from nothing</p>
          </div>
          <button onClick={onClose} disabled={working} aria-label="Close" className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <X className="h-4 w-4" />
          </button>
        </div>

        {done ? (
          <div className="flex flex-col gap-3">
            <p className="flex items-start gap-2 text-sm text-zinc-200">
              <Check className="mt-0.5 h-4 w-4 shrink-0 text-emerald-500" />
              <span>{agent.name}'s knowledge was reset.{done.running ? ' It is running and needs no restart.' : ''}</span>
            </p>
            <p className="text-xs text-zinc-500">
              {left === 'Nothing yet' ? 'It has no documents, lessons or exams now.' : `It still has: ${left}.`}
            </p>
            <div className="flex justify-end">
              <button onClick={onClose} className="rounded-lg bg-zinc-800 px-4 py-2 text-sm text-zinc-100 hover:bg-zinc-700">Done</button>
            </div>
          </div>
        ) : !has ? (
          error
            ? <p className="flex items-start gap-2 py-4 text-sm text-amber-600 dark:text-amber-400"><AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />{error}</p>
            : <div className="flex justify-center py-8"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>
        ) : (
          <div className="flex flex-col gap-3">
            <div className="rounded-xl border border-zinc-800 px-3 py-2.5">
              <p className="text-sm text-zinc-200">What its setups gave it</p>
              <p className="text-xs text-zinc-500">Its documents and their tables, its skills, and the rules, facts and glossary read from them. Always removed.</p>
              <p className="mt-1.5 text-xs tabular-nums text-zinc-400">{fromSetups}</p>
            </div>
            {option(lessons, setLessons, 'Also what it was taught',
              'Lessons from you, its chats, practice and exams.', has.lessons)}
            {option(exams, setExams, 'Also its exams',
              'Every exam and exam loop, and the progress curves.', has.exams)}
            <p className="text-xs text-zinc-500">
              Its conversations, memory and practice tasks stay. This can't be undone: the documents would have to be given again.
            </p>
            {busy && <p className="flex items-start gap-2 text-xs text-amber-600 dark:text-amber-400"><AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />{busy}</p>}
            {error && <p className="flex items-start gap-2 text-xs text-red-600 dark:text-red-400"><AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />{error}</p>}
            <div className="flex justify-end gap-2">
              <button onClick={onClose} disabled={working} className="rounded-lg px-4 py-2 text-sm text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200">Cancel</button>
              <button onClick={go} disabled={working || !!busy || nothing}
                className="flex items-center gap-1.5 rounded-lg bg-red-600 px-4 py-2 text-sm font-medium text-white hover:bg-red-500 disabled:cursor-not-allowed disabled:opacity-50">
                {working ? <Loader2 className="h-4 w-4 animate-spin" /> : <RotateCcw className="h-4 w-4" />}
                {nothing ? 'Nothing to reset' : 'Reset knowledge'}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>,
    document.body,
  )
}
