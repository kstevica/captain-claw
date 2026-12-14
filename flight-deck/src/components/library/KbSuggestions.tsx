import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { BookCheck, Check, FileText, ListChecks, Loader2, ShieldQuestion, Sparkles, X } from 'lucide-react'
import {
  kbApi, suggestedTotal, suggestedWords, type KbGiven, type KbSuggestionGroup, type KbSuggestionItems, type KbSuggestions,
} from '../../services/knowledgeBases'
import { useChatStore } from '../../stores/chatStore'
import { useProcessStore } from '../../stores/processStore'
import { stripOwnerBlock } from '../layout/agentSetup'
import { libraryIconBtn as iconBtn } from './libraryParts'

// ── A knowledge base's suggestions, for an agent it is attached to ────
//
// How to work found in its documents — rules, when to ask first, templates,
// skills — is kept with the knowledge base, never given to an agent by
// itself. Right after it is attached (the base's Agents tab, the picker in an
// agent's Materials or Way of working) SuggestOffer says what it suggests;
// the dialog lists them, each ticked, and gives the agent the ones kept, as
// its setup gives them: rules and when-to-ask as lessons and in its
// instructions' block, templates, skills.

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** Right after an attach: what the knowledge base suggests for the agent, and Review / Not now. */
export function SuggestOffer({ kbName, agentName, suggestions, onReview, onDismiss }: {
  kbName: string; agentName: string; suggestions: KbSuggestions
  onReview: () => void; onDismiss: () => void
}) {
  return (
    <div role="status" className="flex flex-col gap-2 rounded-2xl border border-violet-500/30 bg-violet-500/[0.07] px-3.5 py-3 sm:flex-row sm:items-center">
      <span className="flex min-w-0 flex-1 items-start gap-2.5">
        <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-violet-600 dark:text-violet-400" />
        <span className="text-xs leading-relaxed text-zinc-300">
          <span className="font-medium text-zinc-100">{kbName}</span> also suggests {suggestedWords(suggestions)}, found in its documents.
          Add {suggestedTotal(suggestions) === 1 ? 'it' : 'them'} to {agentName}?
        </span>
      </span>
      <span className="flex shrink-0 gap-2 self-end sm:self-auto">
        <button onClick={onDismiss} className="h-8 rounded-full px-3 text-xs text-zinc-400 transition-colors hover:bg-zinc-800/60 hover:text-zinc-100">Not now</button>
        <button onClick={onReview} className="inline-flex h-8 items-center gap-1.5 rounded-full bg-violet-600 px-3.5 text-xs font-medium text-white transition-colors hover:bg-violet-500">
          <ListChecks className="h-3.5 w-3.5" /> Review…
        </button>
      </span>
    </div>
  )
}

type Picked = Record<KbSuggestionGroup, Set<number>>

const GROUPS: { group: KbSuggestionGroup; label: string; icon: ReactNode; hint: string }[] = [
  { group: 'rules', label: 'Rules', icon: <BookCheck className="h-3.5 w-3.5" />, hint: 'How it works — each a lesson it gets with the messages it bears on' },
  { group: 'escalation', label: 'Ask you first', icon: <ShieldQuestion className="h-3.5 w-3.5" />, hint: 'When it checks with you before acting' },
  { group: 'intents', label: 'Skills', icon: <Sparkles className="h-3.5 w-3.5" />, hint: 'Step-by-step procedures it follows when the moment comes' },
  { group: 'templates', label: 'Templates', icon: <FileText className="h-3.5 w-3.5" />, hint: 'Texts it starts from' },
]

function lines(items: KbSuggestionItems, group: KbSuggestionGroup): { title: string; detail: string }[] {
  if (group === 'rules') return items.rules.map((r) => ({ title: r.text, detail: '' }))
  if (group === 'escalation') return items.escalation.map((r) => ({ title: r.text, detail: '' }))
  if (group === 'templates') return items.templates.map((t) => ({ title: t.name, detail: t.body }))
  return items.intents.map((i) => ({ title: i.name, detail: [i.when, ...i.steps.map((s, n) => `${n + 1}. ${s}`)].filter(Boolean).join(' · ') }))
}

/** Its suggestions for one attached agent: each ticked, given as its setup gives them. */
export function KbSuggestionsDialog({ kb, agent, onClose }: {
  kb: { id: string; name: string }
  agent: { slug: string; name: string }
  onClose: () => void
}) {
  const [items, setItems] = useState<KbSuggestionItems | null>(null)
  const [picked, setPicked] = useState<Picked | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [given, setGiven] = useState<KbGiven | null>(null)

  useEffect(() => {
    let live = true
    kbApi.suggestions(kb.id).then((got) => {
      if (!live) return
      setItems(got)
      const all = (g: KbSuggestionGroup) => new Set(got[g].map((_, n) => n))
      setPicked({ rules: all('rules'), escalation: all('escalation'), templates: all('templates'), intents: all('intents') })
    }).catch((e) => { if (live) setError(message(e)) })
    return () => { live = false }
  }, [kb.id])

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

  const count = picked ? picked.rules.size + picked.escalation.size + picked.templates.size + picked.intents.size : 0
  const shown = useMemo(() => (items ? GROUPS.filter((g) => items[g.group].length > 0) : []), [items])

  const toggle = (group: KbSuggestionGroup, n: number) => setPicked((p) => {
    if (!p) return p
    const next = new Set(p[group])
    if (next.has(n)) next.delete(n)
    else next.add(n)
    return { ...p, [group]: next }
  })
  const setAll = (group: KbSuggestionGroup, on: boolean) => setPicked((p) =>
    p && items ? { ...p, [group]: on ? new Set(items[group].map((_, n) => n)) : new Set<number>() } : p)

  const give = async () => {
    if (!picked || !count || busy) return
    setBusy(true)
    setError('')
    try {
      const res = await kbApi.giveSuggestions(kb.id, agent.slug, {
        rules: [...picked.rules], escalation: [...picked.escalation], templates: [...picked.templates], intents: [...picked.intents],
      })
      // The agent's chat sends its instructions: mirror what Flight Deck stored (or, without
      // accounts, put the block in this browser's copy) and send them again.
      const procs = useProcessStore.getState()
      const had = procs.getFleetInstructions(agent.slug)
      const next = res.stored ? res.instructions : [stripOwnerBlock(had), res.block].filter(Boolean).join('\n\n')
      if (next !== had) {
        void procs.setFleetInstructions(agent.slug, next)
          .then(() => useChatStore.getState().resendFleetIdentity(`proc-${agent.slug}`))
      }
      setGiven(res)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  const added = given ? suggestedWords(given.added) : ''
  const had = given ? Object.values(given.given).reduce((a, b) => a + b, 0) - Object.values(given.added).reduce((a, b) => a + b, 0) : 0

  return createPortal(
    <div className="fixed inset-0 z-[80] flex items-end justify-center bg-black/60 wide:items-center wide:p-4" onClick={() => !busy && onClose()}>
      <div role="dialog" aria-label={`Suggestions from ${kb.name}`} onClick={(e) => e.stopPropagation()}
        className="flex max-h-[88vh] w-full max-w-2xl flex-col rounded-t-2xl border border-zinc-800 bg-zinc-950 pb-[env(safe-area-inset-bottom)] shadow-2xl wide:rounded-2xl wide:pb-0">
        <div className="flex shrink-0 items-start gap-3 border-b border-zinc-800 px-5 py-3.5">
          <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-400"><Sparkles className="h-4 w-4" /></span>
          <span className="min-w-0 flex-1">
            <h3 className="truncate text-[15px] font-semibold text-zinc-100">Suggestions from {kb.name}</h3>
            <p className="truncate text-xs text-zinc-500">For {agent.name} — found in its documents. Keep the ones it should go by.</p>
          </span>
          <button onClick={onClose} disabled={busy} className={iconBtn} aria-label="Close"><X className="h-4 w-4" /></button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          {error && <p role="alert" className="mb-3 rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{error}</p>}
          {!items && !error && <div className="flex justify-center py-10"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>}
          {given ? (
            <div className="flex flex-col items-center gap-3 py-8 text-center">
              <span className="flex h-11 w-11 items-center justify-center rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"><Check className="h-5 w-5" /></span>
              <p className="text-sm font-medium text-zinc-100">{added ? `${agent.name} now has ${added} from ${kb.name}.` : `${agent.name} already had all of them.`}</p>
              <p className="max-w-md text-xs leading-relaxed text-zinc-500">
                {had > 0 && `${had.toLocaleString()} it already had ${had === 1 ? 'was' : 'were'} left as ${had === 1 ? 'it was' : 'they were'}. `}
                {given.running ? 'It goes by them from its next reply.' : 'It goes by them when it is next switched on.'} They show in its Onboarding, and a setup that replaces its own keeps them.
              </p>
            </div>
          ) : items && picked && (
            shown.length === 0 ? (
              <p className="py-10 text-center text-sm text-zinc-500">{kb.name} suggests nothing yet.</p>
            ) : (
              <div className="space-y-5">
                {shown.map(({ group, label, icon, hint }) => {
                  const rows = lines(items, group)
                  const on = picked[group]
                  return (
                    <section key={group}>
                      <div className="mb-1.5 flex items-center gap-2">
                        <span className="fd-section-label flex items-center gap-1.5">{icon} {label}</span>
                        <span className="text-[11px] tabular-nums text-zinc-500">{on.size} of {rows.length}</span>
                        <button onClick={() => setAll(group, on.size < rows.length)} className="ml-auto text-[11px] text-violet-600 hover:underline dark:text-violet-400">
                          {on.size < rows.length ? 'All' : 'None'}
                        </button>
                      </div>
                      <p className="mb-2 text-[11px] text-zinc-500">{hint}</p>
                      <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800">
                        {rows.map((r, n) => (
                          <li key={n}>
                            <label className="flex cursor-pointer items-start gap-3 px-3.5 py-2.5 hover:bg-zinc-900/60">
                              <input type="checkbox" checked={on.has(n)} onChange={() => toggle(group, n)}
                                className="mt-0.5 h-4 w-4 shrink-0 accent-violet-600" />
                              <span className="min-w-0 flex-1">
                                <span className={`block text-sm ${on.has(n) ? 'text-zinc-100' : 'text-zinc-500'}`}>{r.title}</span>
                                {r.detail && <span className="mt-0.5 line-clamp-2 block text-[11px] leading-relaxed text-zinc-500">{r.detail}</span>}
                              </span>
                            </label>
                          </li>
                        ))}
                      </ul>
                    </section>
                  )
                })}
              </div>
            )
          )}
        </div>

        <div className="flex shrink-0 flex-col-reverse gap-2 border-t border-zinc-800 px-5 py-3 wide:flex-row wide:items-center">
          {given ? (
            <button onClick={onClose} className="inline-flex h-9 items-center justify-center gap-1.5 rounded-full bg-violet-600 px-4 text-sm font-medium text-white hover:bg-violet-500 wide:ml-auto">
              <Check className="h-4 w-4" /> Done
            </button>
          ) : (
            <>
              <span className="min-w-0 text-xs text-zinc-500 wide:mr-auto">Rules and things to ask first reach it as lessons; skills and templates go in its way of working.</span>
              <button onClick={onClose} disabled={busy} className="inline-flex h-9 shrink-0 items-center justify-center whitespace-nowrap rounded-full border border-zinc-800 px-3.5 text-sm text-zinc-300 hover:bg-zinc-800/60 disabled:opacity-50">Not now</button>
              <button onClick={() => void give()} disabled={busy || !count}
                className="inline-flex h-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-full bg-violet-600 px-4 text-sm font-medium text-white shadow-sm hover:bg-violet-500 disabled:opacity-50">
                {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
                {count ? `Add ${count.toLocaleString()} to ${agent.name}` : 'Pick at least one'}
              </button>
            </>
          )}
        </div>
      </div>
    </div>,
    document.body,
  )
}
