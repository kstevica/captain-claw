import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { MouseEvent as ReactMouseEvent } from 'react'
import {
  AlertCircle, BookMarked, BookOpen, Check, ChevronDown, Folder, FolderOpen, Library, Loader2, Map as MapIcon, Minus, Plus, Search, Sparkles,
  Table2, Trash2, UploadCloud, X,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import type { DocUsage } from '../../services/agentPreset'
import { USAGE_LOOKS, USAGE_ORDER, fileLook, fmtBytes, kTokens, mapped, plural, readLine, type Doc } from './agentSetup'

// ── The setup's documents, as a list that holds hundreds ─────────────
//
// One compact row a document: what it is, its pages and tokens, how the
// agent uses it (a menu) and whether the model reads it or it is kept for
// search only (a switch). A row opens for "What is it?" and the details.
// Past a handful there are a search and filters; rows can be picked (shift
// for a run of them) and changed or removed together.

type Filter = 'all' | 'read' | 'search' | 'problems'

/** Past this many documents: a search and filters. */
const FIND_FROM = 7

export function DocList({ docs, maxFiles, agentName, kb = false, stepTokens, budgeted, notice, onUpload, onFolders, onLibrary,
  onKnowledgeBase, onPatch, onRemove }: {
  docs: Doc[]
  maxFiles: number
  /** The agent being set up (or the knowledge base read into). */
  agentName: string
  /** Read into a knowledge base, not an agent. */
  kb?: boolean
  /** How much one reading step takes (0 until known). */
  stepTokens: number
  /** The documents to read are more than the budget: their best sections are read. */
  budgeted: boolean
  notice: string
  onUpload: () => void
  /** Pick from the shared folders (not when an admin sets up for someone). */
  onFolders?: () => void
  /** Pick from the File library (not when an admin sets up for someone). */
  onLibrary?: () => void
  /** Attach a knowledge base to the agent, instead of adding documents. */
  onKnowledgeBase?: () => void
  onPatch: (keys: string[], patch: Partial<Doc>) => void
  onRemove: (keys: string[]) => void
}) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const [picked, setPicked] = useState<Set<string>>(() => new Set())
  const [open, setOpen] = useState<string | null>(null)
  const anchor = useRef<string | null>(null)

  const ready = docs.filter((d) => d.status === 'ready')
  const staging = docs.filter((d) => d.status === 'staging').length
  const counts: Record<Filter, number> = {
    all: docs.length,
    read: ready.filter((d) => d.read).length,
    search: ready.filter((d) => !d.read).length,
    problems: docs.filter((d) => d.status === 'error').length,
  }
  const tokens = ready.reduce((n, d) => n + (d.read && d.staged ? d.staged.tokens : 0), 0)
  const bytes = docs.reduce((n, d) => n + (d.size || 0), 0)
  const full = docs.length >= maxFiles

  // A filter emptied by what changed (the last problem removed): all of them again.
  const activeFilter: Filter = filter !== 'all' && counts[filter] === 0 ? 'all' : filter
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    return docs.filter((d) => {
      if (activeFilter === 'read' && !(d.status === 'ready' && d.read)) return false
      if (activeFilter === 'search' && !(d.status === 'ready' && !d.read)) return false
      if (activeFilter === 'problems' && d.status !== 'error') return false
      return !q || d.name.toLowerCase().includes(q) || d.description.toLowerCase().includes(q)
    })
  }, [docs, query, activeFilter])

  // Picked ones still here (removed ones drop out).
  const here = useMemo(() => new Set(docs.map((d) => d.key)), [docs])
  const chosen = useMemo(() => [...picked].filter((k) => here.has(k)), [picked, here])
  const shownPicked = shown.filter((d) => picked.has(d.key)).length
  const allState: boolean | 'some' = shownPicked === 0 ? false : shownPicked === shown.length ? true : 'some'

  // The rows as shown, for a shift-click's run — a ref, so a row's callbacks
  // stay the same as documents come in and only the rows that change redraw.
  const shownRef = useRef(shown)
  useEffect(() => { shownRef.current = shown }, [shown])
  const pick = useCallback((key: string, run: boolean) => {
    setPicked((prev) => {
      const next = new Set(prev)
      const shown = shownRef.current
      const from = run && anchor.current ? shown.findIndex((d) => d.key === anchor.current) : -1
      const to = shown.findIndex((d) => d.key === key)
      if (from >= 0 && to >= 0) {
        const on = !prev.has(key)
        for (let i = Math.min(from, to); i <= Math.max(from, to); i++) {
          if (on) next.add(shown[i].key)
          else next.delete(shown[i].key)
        }
      } else if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
    anchor.current = key
  }, [])
  const pickAll = () => setPicked((prev) => {
    const next = new Set(prev)
    if (allState === true) shown.forEach((d) => next.delete(d.key))
    else shown.forEach((d) => next.add(d.key))
    return next
  })
  const toggleOpen = useCallback((key: string) => setOpen((o) => (o === key ? null : key)), [])
  const removeOne = useCallback((keys: string[]) => {
    setPicked((prev) => { const next = new Set(prev); keys.forEach((k) => next.delete(k)); return next })
    onRemove(keys)
  }, [onRemove])

  // Where documents come from: this computer, the shared folders, the File library.
  const sources: { id: string; icon: LucideIcon; short: string; title: string; hint: string; run: () => void }[] = [
    { id: 'upload', icon: UploadCloud, short: 'Upload', title: 'This computer', hint: 'Drop files here, or browse', run: onUpload },
    ...(onFolders ? [{ id: 'folders', icon: Folder, short: 'Folders', title: 'Shared folders', hint: 'Files, or whole folders, your agents work in', run: onFolders }] : []),
    ...(onLibrary ? [{ id: 'library', icon: Library, short: 'Library', title: 'File library', hint: 'What your agents made or were given', run: onLibrary }] : []),
    ...(onKnowledgeBase ? [{ id: 'kb', icon: BookMarked, short: 'Knowledge base', title: 'Knowledge base', hint: 'Attach documents read once, kept for many agents', run: onKnowledgeBase }] : []),
  ]

  const FILTERS: { id: Filter; label: string }[] = [
    { id: 'all', label: 'All' }, { id: 'read', label: 'To read' }, { id: 'search', label: 'Search only' },
    ...(counts.problems ? [{ id: 'problems' as Filter, label: 'Problems' }] : []),
  ]

  return (
    <>
      {/* Head: what's here, adding, finding, picking — stays in view as the list scrolls. */}
      <div className="sticky top-0 z-20 -mx-4 -mt-4 bg-[var(--fd-surface)]/95 px-4 pt-4 pb-3 backdrop-blur wide:-top-5 wide:-mx-6 wide:-mt-5 wide:px-6 wide:pt-5">
        <div className="flex flex-wrap items-start gap-x-3 gap-y-2.5">
          <div className="min-w-[15rem] flex-1">
            <h4 className="flex items-center gap-2 text-[15px] font-semibold tracking-tight text-zinc-100">
              Documents
              {docs.length > 0 && (
                <span className={`fd-count whitespace-nowrap ${full ? '!bg-amber-500/15 !text-amber-700 dark:!text-amber-300' : ''}`}
                  title={`Up to ${maxFiles} documents in one setup`}>
                  {docs.length} / {maxFiles}
                </span>
              )}
            </h4>
            <p className="mt-0.5 text-xs text-zinc-500">{kb
              ? 'Contracts, manuals, policies, reports — read once, searched by every agent you attach it to.'
              : `Policies, FAQs, procedures, price lists, templates — whatever ${agentName} should go by.`}</p>
          </div>
          {docs.length > 0 && (
            <div className="flex shrink-0 items-center gap-0.5 rounded-full border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-1 shadow-sm" role="group" aria-label="Add documents">
              {sources.map(({ id, icon: Icon, short, title, run }) => (
                <button key={id} onClick={run} disabled={full && id !== 'kb'} title={title}
                  className={`flex h-8 items-center gap-1.5 rounded-full px-3 text-xs font-medium transition-colors disabled:opacity-50 ${id === 'upload'
                    ? 'bg-violet-600 text-white shadow-sm hover:bg-violet-500' : 'text-zinc-400 hover:bg-[var(--fd-hover)] hover:text-zinc-100'}`}>
                  <Icon className="h-3.5 w-3.5" /> {short}
                </button>
              ))}
            </div>
          )}
        </div>

        {docs.length > 0 && (
          <>
            <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-zinc-500">
              <span className="tabular-nums">{plural(docs.length, 'document')} · {fmtBytes(bytes)}</span>
              {counts.read > 0 && (
                <span className="flex items-center gap-1 text-violet-700 dark:text-violet-300">
                  <Sparkles className="h-3 w-3" />{counts.read} to read · ~{kTokens(tokens)} tokens
                </span>
              )}
              {counts.search > 0 && (
                <span className="flex items-center gap-1 text-sky-700 dark:text-sky-400"><Search className="h-3 w-3" />{counts.search} search only · no tokens</span>
              )}
              {counts.problems > 0 && (
                <span className="flex items-center gap-1 text-red-600 dark:text-red-400"><AlertCircle className="h-3 w-3" />{counts.problems} couldn’t be read</span>
              )}
            </div>

            {staging > 0 && (
              <div className="mt-2.5" role="status">
                <div className="flex items-center justify-between text-[11px] text-zinc-500">
                  <span className="flex items-center gap-1.5"><Loader2 className="h-3 w-3 animate-spin" />Reading the pages of {plural(staging, 'document')} — no tokens</span>
                  <span className="tabular-nums">{docs.length - staging} / {docs.length}</span>
                </div>
                <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-[var(--fd-selected)]">
                  <span className="block h-full rounded-full bg-gradient-to-r from-violet-600 to-fuchsia-500 transition-[width] duration-300"
                    style={{ width: `${Math.max(3, ((docs.length - staging) / docs.length) * 100)}%` }} />
                </div>
              </div>
            )}

            {docs.length > 1 && (
              <div className="mt-3 flex min-h-[2.125rem] items-center gap-2">
                <Box state={allState} onClick={pickAll} label={allState === true ? 'Unpick the ones shown' : 'Pick all shown'} />
                {chosen.length > 0 ? (
                  <BulkBar count={chosen.length}
                    usage={chosen.every((k) => docs.find((d) => d.key === k)?.usage === docs.find((d) => d.key === chosen[0])?.usage)
                      ? docs.find((d) => d.key === chosen[0])?.usage ?? null : null}
                    onUsage={(u) => onPatch(chosen, { usage: u, read: u !== 'reference' })}
                    onRead={(read) => onPatch(chosen, { read })}
                    onRemove={() => removeOne(chosen)}
                    onClear={() => setPicked(new Set())} />
                ) : docs.length >= FIND_FROM ? (
                  <>
                    <label className="relative min-w-0 flex-1">
                      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
                      <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a document"
                        aria-label="Find a document"
                        className="w-full rounded-full border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] py-1.5 pl-8 pr-7 text-base text-zinc-200 placeholder:text-zinc-500 focus:border-violet-500/60 focus:outline-none focus:ring-4 focus:ring-violet-500/10 wide:text-xs" />
                      {query && (
                        <button onClick={() => setQuery('')} aria-label="Clear the search"
                          className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-zinc-500 hover:text-zinc-300">
                          <X className="h-3 w-3" />
                        </button>
                      )}
                    </label>
                    <div className="hidden shrink-0 gap-0.5 rounded-full bg-[var(--fd-selected)] p-0.5 sm:flex" role="radiogroup" aria-label="Show">
                      {FILTERS.map((f) => (
                        <button key={f.id} role="radio" aria-checked={activeFilter === f.id} onClick={() => setFilter(f.id)}
                          disabled={f.id !== 'all' && counts[f.id] === 0}
                          className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition-colors disabled:pointer-events-none disabled:opacity-40 ${activeFilter === f.id
                            ? 'bg-[var(--fd-surface-raised)] text-zinc-100 shadow-sm' : 'text-zinc-500 hover:text-zinc-300'}`}>
                          {f.label} <span className="tabular-nums opacity-60">{counts[f.id]}</span>
                        </button>
                      ))}
                    </div>
                  </>
                ) : (
                  <span className="text-[11px] text-zinc-500">Pick several to change them together</span>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {docs.length === 0 ? (
        <div className="mt-1 flex flex-1 flex-col justify-center rounded-[var(--fd-radius-card)] border-2 border-dashed border-[var(--fd-line)] bg-[var(--fd-shell)]/40 px-4 py-8 wide:min-h-[22rem] wide:px-8">
          <div className="flex flex-col items-center text-center">
            <span className="fd-empty-mark"><FolderOpen className="h-6 w-6" /></span>
            <p className="fd-empty-title mt-4 text-base">{kb ? `Add documents to ${agentName}` : `Give ${agentName} what it should go by`}</p>
            <p className="fd-empty-text mt-1 max-w-md text-xs leading-relaxed">
              {kb ? 'Drop documents anywhere here, or add them from below. Hundreds are fine — each is kept whole and searchable, read or not.'
                : 'Drop documents anywhere here, or add them from below. A whole folder’s worth is fine — say what they are and how to use them after.'}
            </p>
          </div>
          <div className={`mx-auto mt-6 grid w-full gap-2.5 ${sources.length === 4 ? 'max-w-3xl sm:grid-cols-2 xl:grid-cols-4'
            : sources.length === 3 ? 'max-w-2xl sm:grid-cols-3' : sources.length === 2 ? 'max-w-2xl sm:grid-cols-2' : 'max-w-2xl'}`}>
            {sources.map(({ id, icon: Icon, title, hint, run }) => (
              <button key={id} onClick={run}
                className="group flex items-center gap-3 rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-3.5 text-left shadow-sm transition-all hover:-translate-y-0.5 hover:border-violet-500/40 hover:shadow-md sm:flex-col sm:items-start sm:gap-3 sm:p-4">
                <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl transition-colors ${id === 'upload'
                  ? 'bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-sm shadow-violet-500/25'
                  : 'bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)] group-hover:bg-violet-600 group-hover:text-white'}`}>
                  <Icon className="h-[18px] w-[18px]" />
                </span>
                <span className="min-w-0">
                  <span className="block text-sm font-semibold text-zinc-100">{title}</span>
                  <span className="mt-0.5 block text-[11px] leading-snug text-zinc-500">{hint}</span>
                </span>
              </button>
            ))}
          </div>
          <p className="mt-5 text-center text-[11px] text-zinc-500">
            PDF, Word, Excel, PowerPoint, text, Markdown, CSV, HTML · up to 25 MB each · up to {maxFiles}
          </p>
        </div>
      ) : (
        <>
          {shown.length > 0 ? (
            <ul className="mt-1 divide-y divide-[var(--fd-line)] rounded-[var(--fd-radius-card)] border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] shadow-sm">
              {shown.map((d) => (
                <DocRow key={d.key} doc={d} agentName={agentName} stepTokens={stepTokens} budgeted={budgeted}
                  picked={picked.has(d.key)} open={open === d.key}
                  onPick={pick} onOpen={toggleOpen} onPatch={onPatch} onRemove={removeOne} />
              ))}
            </ul>
          ) : (
            <p className="mt-1 rounded-[var(--fd-radius-card)] border border-dashed border-[var(--fd-line)] px-4 py-8 text-center text-xs text-zinc-500">
              No document {query ? <>matches “{query}”</> : 'here'}.
            </p>
          )}
          {!full && (
            <button onClick={onUpload}
              className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-2xl border border-dashed border-[var(--fd-line)] px-3 py-3 text-xs text-zinc-500 transition-colors hover:border-violet-500/50 hover:bg-violet-500/[0.04] hover:text-zinc-200">
              <Plus className="h-3.5 w-3.5" /> Drop more files anywhere here, or click to add
            </button>
          )}
        </>
      )}
      {notice && (
        <p role="status" className="mt-3 flex items-start gap-2 rounded-xl bg-amber-500/10 px-3 py-2 text-[11px] leading-relaxed text-amber-700 dark:text-amber-300">
          <AlertCircle className="mt-px h-3.5 w-3.5 shrink-0" /> {notice}
        </p>
      )}
    </>
  )
}

/** A check box: on, off, or some of them ('some'). */
function Box({ state, onClick, label }: { state: boolean | 'some'; onClick: (e: ReactMouseEvent) => void; label: string }) {
  return (
    <button role="checkbox" aria-checked={state === 'some' ? 'mixed' : state} aria-label={label} title={label} onClick={onClick}
      className={`flex h-[1.125rem] w-[1.125rem] shrink-0 items-center justify-center rounded-md border transition-colors ${state
        ? 'border-violet-500 bg-violet-600 text-white' : 'border-zinc-600 bg-[var(--fd-surface-raised)] hover:border-violet-500/70'}`}>
      {state === 'some' ? <Minus className="h-3 w-3" strokeWidth={3} /> : state ? <Check className="h-3 w-3" strokeWidth={3} /> : null}
    </button>
  )
}

function BulkBar({ count, usage, onUsage, onRead, onRemove, onClear }: {
  count: number
  /** How they are all used, when it's the same for all. */
  usage: DocUsage | null
  onUsage: (u: DocUsage) => void
  onRead: (read: boolean) => void
  onRemove: () => void
  onClear: () => void
}) {
  const [sure, setSure] = useState(false)
  return (
    <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5 rounded-xl bg-violet-500/10 px-2 py-1 ring-1 ring-violet-500/30">
      <span className="px-1 text-xs font-semibold tabular-nums text-violet-700 dark:text-violet-200">{count} picked</span>
      <UsageMenu value={usage} onPick={onUsage} label="Use as" align="left" />
      <button onClick={() => onRead(true)} title="The model reads them for rules, skills and facts"
        className="flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium text-zinc-300 ring-1 ring-zinc-700 hover:bg-zinc-800">
        <Sparkles className="h-3 w-3" /> Read
      </button>
      <button onClick={() => onRead(false)} title="Kept whole to look things up in — no tokens"
        className="flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium text-zinc-300 ring-1 ring-zinc-700 hover:bg-zinc-800">
        <Search className="h-3 w-3" /> Search only
      </button>
      {sure ? (
        <button onClick={() => { setSure(false); onRemove() }} onBlur={() => setSure(false)} autoFocus
          className="flex items-center gap-1 rounded-full bg-red-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-red-500">
          <Trash2 className="h-3 w-3" /> Remove {count}?
        </button>
      ) : (
        <button onClick={() => setSure(true)}
          className="flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium text-red-600 ring-1 ring-red-500/30 hover:bg-red-500/10 dark:text-red-400">
          <Trash2 className="h-3 w-3" /> Remove
        </button>
      )}
      <button onClick={onClear} aria-label="Unpick all" title="Unpick all"
        className="ml-auto rounded-full p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
        <X className="h-3.5 w-3.5" />
      </button>
    </div>
  )
}

/** How the agent uses a document: its look, and a menu of the five ways. */
function UsageMenu({ value, onPick, label, compact = false, align = 'right' }: {
  value: DocUsage | null
  onPick: (u: DocUsage) => void
  /** The button's words in place of the way picked. */
  label?: string
  /** Narrow: the icon alone until there's room. */
  compact?: boolean
  /** Which edge of the button the menu lines up with. */
  align?: 'left' | 'right'
}) {
  const [open, setOpen] = useState(false)
  const [up, setUp] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const away = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false) }
    // Ahead of the dialog's own Escape (which closes it).
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false) } }
    document.addEventListener('mousedown', away)
    document.addEventListener('keydown', esc, true)
    return () => { document.removeEventListener('mousedown', away); document.removeEventListener('keydown', esc, true) }
  }, [open])
  const toggle = () => {
    if (!open && ref.current) setUp(window.innerHeight - ref.current.getBoundingClientRect().bottom < 320)
    setOpen(!open)
  }
  const cur = value ? USAGE_LOOKS[value] : null
  const Icon = cur?.icon
  return (
    <div ref={ref} className="relative shrink-0">
      <button aria-haspopup="menu" aria-expanded={open} onClick={toggle}
        title={cur ? `${cur.label}: ${cur.blurb}` : 'How the agent uses them'}
        className={`flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium ring-1 transition-colors ${open
          ? 'bg-zinc-800 text-zinc-100 ring-zinc-600' : 'text-zinc-300 ring-zinc-700 hover:bg-zinc-800'}`}>
        {Icon && <Icon className="h-3 w-3 text-violet-600 dark:text-violet-300" />}
        <span className={compact ? 'hidden md:inline' : ''}>{label ?? cur?.label}</span>
        <ChevronDown className={`h-3 w-3 text-zinc-500 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div role="menu"
          className={`fd-fade absolute ${align === 'left' ? 'left-0' : 'right-0'} z-30 w-[min(18rem,calc(100vw-3rem))] rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-1.5 shadow-2xl shadow-black/25 ${up ? 'bottom-full mb-1.5' : 'top-full mt-1.5'}`}>
          {USAGE_ORDER.map((u) => {
            const look = USAGE_LOOKS[u]
            const UIcon = look.icon
            const on = value === u
            return (
              <button key={u} role="menuitemradio" aria-checked={on} onClick={() => { onPick(u); setOpen(false) }}
                className={`flex w-full items-start gap-2.5 rounded-xl px-2.5 py-2 text-left transition-colors ${on ? 'bg-violet-500/10' : 'hover:bg-[var(--fd-hover)]'}`}>
                <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-violet-500/10 text-violet-600 dark:text-violet-300">
                  <UIcon className="h-3.5 w-3.5" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block text-xs font-medium text-zinc-100">{look.label}</span>
                  <span className="block text-[11px] leading-snug text-zinc-500">{look.blurb}</span>
                </span>
                {on && <Check className="mt-1 h-3.5 w-3.5 shrink-0 text-violet-600 dark:text-violet-300" />}
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}

const DocRow = memo(function DocRow({ doc, agentName, stepTokens, budgeted, picked, open, onPick, onOpen, onPatch, onRemove }: {
  doc: Doc
  agentName: string
  stepTokens: number
  budgeted: boolean
  picked: boolean
  open: boolean
  onPick: (key: string, run: boolean) => void
  onOpen: (key: string) => void
  onPatch: (keys: string[], patch: Partial<Doc>) => void
  onRemove: (keys: string[]) => void
}) {
  const look = fileLook(doc.name)
  const Icon = look.icon
  const st = doc.staged
  const ready = doc.status === 'ready'
  const steps = st && stepTokens ? Math.max(1, Math.ceil(st.tokens / stepTokens)) : 0
  const cost = !doc.read ? 'no tokens' : budgeted ? 'its key sections, within your budget'
    : st ? `~${kTokens(st.tokens)} tokens${steps > 1 ? ` · ${steps} steps` : ''}` : ''
  return (
    <li className={`group relative first:rounded-t-[var(--fd-radius-card)] last:rounded-b-[var(--fd-radius-card)] transition-colors ${picked ? 'bg-violet-500/[0.07]' : open ? 'bg-[var(--fd-hover)]' : 'hover:bg-[var(--fd-hover)]'}`}>
      {doc.status === 'error' && <span className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-red-500" aria-hidden />}
      <div className="flex items-center gap-2.5 px-3.5 py-2.5">
        <Box state={picked} onClick={(e) => onPick(doc.key, e.shiftKey)} label={`Pick ${doc.name}`} />
        <span className={`relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${look.tone}`} title={look.tag}>
          <Icon className="h-4 w-4" />
          {doc.status === 'staging' && (
            <span className="absolute -bottom-0.5 -right-0.5 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-[var(--fd-surface-raised)] shadow-sm">
              <Loader2 className="h-2.5 w-2.5 animate-spin text-violet-500" />
            </span>
          )}
        </span>
        <button onClick={() => onOpen(doc.key)} aria-expanded={open} className="min-w-0 flex-1 py-0.5 text-left">
          <span className="block truncate text-[13px] font-medium text-zinc-100" title={doc.name}>{doc.name}</span>
          <span className="flex min-w-0 items-center gap-1.5 text-[11px] text-zinc-500">
            {doc.status === 'staging' ? <span>Reading its pages…</span>
              : doc.status === 'error' ? <span className="truncate text-red-600 dark:text-red-400">{doc.error || 'It could not be read.'}</span>
                : (
                  <>
                    {doc.description
                      ? <span className="truncate text-zinc-400">{doc.description}</span>
                      : doc.known && st ? <span className="flex shrink-0 items-center gap-1"><BookOpen className="h-3 w-3" />{readLine(st.read)}</span>
                        : null}
                    {st && (
                      <span className="shrink-0 tabular-nums">
                        {(doc.description || doc.known) && '· '}
                        {doc.known ? `~${kTokens(st.tokens)} left` : `${st.pages_exact ? '' : '~'}${plural(st.pages, 'page')} · ${kTokens(st.tokens)} tokens`}
                      </span>
                    )}
                    {!doc.known && <span className="hidden shrink-0 tabular-nums sm:inline">· {fmtBytes(doc.size)}</span>}
                    {doc.pick && <Library className="h-3 w-3 shrink-0" aria-label="From your library" />}
                    {doc.folder && <Folder className="h-3 w-3 shrink-0" aria-label={`From your shared folder ${doc.folder.label}`} />}
                    {!!st?.tables && <Table2 className="h-3 w-3 shrink-0 text-emerald-600 dark:text-emerald-400" aria-label="Also tables" />}
                    {st && mapped(st) && <MapIcon className="h-3 w-3 shrink-0 text-sky-600 dark:text-sky-400" aria-label="With a section map" />}
                    {st?.truncated && <AlertCircle className="h-3 w-3 shrink-0 text-amber-500" aria-label="Only its start is kept" />}
                  </>
                )}
          </span>
        </button>
        {ready && (
          <>
            <UsageMenu value={doc.usage} compact onPick={(u) => onPatch([doc.key], { usage: u, read: u !== 'reference' })} />
            <button role="switch" aria-checked={doc.read} onClick={() => onPatch([doc.key], { read: !doc.read })}
              title={doc.read ? `Read for rules, skills and facts (${cost}) — click to keep it for search only` : 'Search only, no tokens — click to have it read'}
              className={`flex shrink-0 items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium ring-1 transition-colors ${doc.read
                ? 'bg-violet-500/10 text-violet-700 ring-violet-500/30 hover:bg-violet-500/20 dark:text-violet-200'
                : 'text-sky-700 ring-sky-500/25 hover:bg-sky-500/10 dark:text-sky-300'}`}>
              {doc.read ? <Sparkles className="h-3 w-3" /> : <Search className="h-3 w-3" />}
              <span className="hidden sm:inline">{doc.read ? 'Read' : 'Search only'}</span>
            </button>
          </>
        )}
        <button onClick={() => onOpen(doc.key)} aria-label={open ? 'Fewer details' : 'More details'} title={open ? 'Fewer details' : 'Say what it is'}
          className="hidden rounded-lg p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 sm:block">
          <ChevronDown className={`h-4 w-4 transition-transform ${open ? 'rotate-180' : ''}`} />
        </button>
        <button onClick={() => onRemove([doc.key])} aria-label={`Remove ${doc.name}`} title="Remove"
          className="rounded-lg p-1 text-zinc-600 opacity-70 transition-opacity hover:bg-zinc-800 hover:text-red-600 group-hover:opacity-100 dark:hover:text-red-400">
          <Trash2 className="h-3.5 w-3.5" />
        </button>
      </div>

      {open && (
        <div className="space-y-2.5 px-3.5 pb-3.5 pl-[3.5rem] wide:pl-[5.25rem]">
          {doc.status !== 'error' && (
            <label className="block">
              <span className="mb-1 block text-[11px] font-medium text-zinc-500">What is it?</span>
              <input value={doc.description} maxLength={500} autoFocus
                onChange={(e) => onPatch([doc.key], { description: e.target.value })}
                placeholder="e.g. Our refund policy for EU customers, updated March 2026"
                className="w-full rounded-xl border border-[var(--fd-line)] bg-[var(--fd-surface)] px-3 py-2 text-base text-zinc-200 placeholder:text-zinc-500 focus:border-violet-500/60 focus:outline-none focus:ring-4 focus:ring-violet-500/10 wide:text-sm" />
            </label>
          )}
          <ul className="space-y-1 text-[11px] leading-snug">
            {ready && (
              <li className="flex items-start gap-1.5 text-zinc-500">
                {(() => { const U = USAGE_LOOKS[doc.usage].icon; return <U className="mt-px h-3 w-3 shrink-0 text-violet-600 dark:text-violet-300" /> })()}
                <span><span className="text-zinc-300">{USAGE_LOOKS[doc.usage].label}.</span> {USAGE_LOOKS[doc.usage].blurb}</span>
              </li>
            )}
            {ready && (
              <li className="flex items-start gap-1.5 text-zinc-500">
                {doc.read ? <Sparkles className="mt-px h-3 w-3 shrink-0 text-violet-600 dark:text-violet-300" /> : <Search className="mt-px h-3 w-3 shrink-0 text-sky-600 dark:text-sky-400" />}
                <span>
                  <span className="text-zinc-300">{doc.read ? (doc.known ? 'Read the rest for rules, skills and facts' : 'Read for rules, skills and facts') : 'Search only'}</span>
                  {' '}({cost}).{' '}
                  {doc.read && doc.known ? 'Only what wasn’t read before is read; the rest of its setup stays as it is.'
                    : doc.read ? `${agentName} also keeps the whole document to look things up in.`
                      : `Nothing is read now: ${agentName} keeps the whole document and finds any part of it by search${st && mapped(st) ? ' and its section map' : ''}.`}
                </span>
              </li>
            )}
            {st && (
              <li className="flex items-start gap-1.5 text-zinc-500">
                <BookOpen className="mt-px h-3 w-3 shrink-0" />
                <span>
                  {doc.known ? `In ${agentName}'s knowledge — ${readLine(st.read).toLowerCase()}`
                    : doc.pick ? `From your library · ${doc.pick.agent_name}`
                      : doc.folder ? `From your shared folders · ${[doc.folder.label, ...doc.folder.path.split('/').slice(0, -1)].join(' / ')}`
                        : 'Uploaded'}
                  {' · '}{st.pages_exact ? plural(st.pages, 'page') : `about ${plural(st.pages, 'page')}`}
                  {mapped(st) && ` · a map of its ${st.sections!.toLocaleString()} sections`}
                </span>
              </li>
            )}
            {!!st?.tables && (
              <li className="flex items-start gap-1.5 text-emerald-700 dark:text-emerald-400">
                <Table2 className="mt-px h-3 w-3 shrink-0" />
                <span>{st.tables === 1 ? `Also a table ${agentName} can query` : `Also ${st.tables} tables ${agentName} can query, one per sheet`} — exact values, no tokens.</span>
              </li>
            )}
            {st?.truncated && (
              <li className="flex items-start gap-1.5 text-amber-600 dark:text-amber-400">
                <AlertCircle className="mt-px h-3 w-3 shrink-0" />
                <span>Only its first {kTokens(st.chars)} characters are kept.</span>
              </li>
            )}
            {doc.status === 'error' && (
              <li className="flex items-start gap-1.5 text-red-600 dark:text-red-400">
                <AlertCircle className="mt-px h-3 w-3 shrink-0" /><span>{doc.error || 'It could not be read.'} Remove it, or add it again.</span>
              </li>
            )}
          </ul>
        </div>
      )}
    </li>
  )
})
