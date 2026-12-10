import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { MouseEvent as ReactMouseEvent } from 'react'
import {
  AlertCircle, BookOpen, Check, ChevronDown, FolderOpen, Library, Loader2, Map as MapIcon, Minus, Plus, Search, Sparkles,
  Table2, Trash2, Upload, X,
} from 'lucide-react'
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

export function DocList({ docs, maxFiles, agentName, stepTokens, budgeted, notice, onUpload, onLibrary, onPatch, onRemove }: {
  docs: Doc[]
  maxFiles: number
  /** The agent being set up. */
  agentName: string
  /** How much one reading step takes (0 until known). */
  stepTokens: number
  /** The documents to read are more than the budget: their best sections are read. */
  budgeted: boolean
  notice: string
  onUpload: () => void
  /** Pick from the File library (not when an admin sets up for someone). */
  onLibrary?: () => void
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

  const FILTERS: { id: Filter; label: string }[] = [
    { id: 'all', label: 'All' }, { id: 'read', label: 'To read' }, { id: 'search', label: 'Search only' },
    ...(counts.problems ? [{ id: 'problems' as Filter, label: 'Problems' }] : []),
  ]

  return (
    <>
      {/* Head: what's here, adding, finding, picking — stays in view as the list scrolls. */}
      <div className="sticky top-0 z-20 -mx-4 -mt-4 border-b border-transparent bg-zinc-900/95 px-4 pt-4 pb-3 backdrop-blur wide:-mx-6 wide:px-6">
        <div className="flex items-start gap-3">
          <div className="min-w-0 flex-1">
            <h4 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              Documents
              {docs.length > 0 && (
                <span className={`rounded-full px-2 py-0.5 text-[11px] font-medium tabular-nums ${full
                  ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300' : 'bg-zinc-800 text-zinc-400'}`}
                  title={`Up to ${maxFiles} documents in one setup`}>
                  {docs.length} / {maxFiles}
                </span>
              )}
            </h4>
            <p className="mt-0.5 text-xs text-zinc-500">Policies, FAQs, procedures, price lists, templates — whatever {agentName} should go by.</p>
          </div>
          <div className="flex shrink-0 gap-1.5">
            <button onClick={onUpload} disabled={full}
              className="flex items-center gap-1.5 rounded-lg bg-violet-600 px-2.5 py-1.5 text-xs font-medium text-white shadow-sm hover:bg-violet-500 disabled:opacity-50">
              <Upload className="h-3.5 w-3.5" /> Upload
            </button>
            {onLibrary && (
              <button onClick={onLibrary} disabled={full}
                className="flex items-center gap-1.5 rounded-lg border border-zinc-700 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 disabled:opacity-50">
                <Library className="h-3.5 w-3.5" /> <span className="hidden sm:inline">From your library</span><span className="sm:hidden">Library</span>
              </button>
            )}
          </div>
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
                <div className="mt-1 h-1 overflow-hidden rounded-full bg-zinc-800">
                  <span className="block h-full rounded-full bg-violet-500 transition-[width] duration-300"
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
                        className="w-full rounded-lg border border-zinc-800 bg-zinc-950 py-1.5 pl-8 pr-7 text-base text-zinc-200 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none wide:text-xs" />
                      {query && (
                        <button onClick={() => setQuery('')} aria-label="Clear the search"
                          className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-zinc-500 hover:text-zinc-300">
                          <X className="h-3 w-3" />
                        </button>
                      )}
                    </label>
                    <div className="hidden shrink-0 gap-0.5 rounded-lg bg-zinc-800/60 p-0.5 sm:flex" role="radiogroup" aria-label="Show">
                      {FILTERS.map((f) => (
                        <button key={f.id} role="radio" aria-checked={activeFilter === f.id} onClick={() => setFilter(f.id)}
                          disabled={f.id !== 'all' && counts[f.id] === 0}
                          className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors disabled:pointer-events-none disabled:opacity-40 ${activeFilter === f.id
                            ? 'bg-zinc-900 text-zinc-100 shadow-sm ring-1 ring-zinc-700' : 'text-zinc-500 hover:text-zinc-300'}`}>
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
        <button onClick={onUpload}
          className="group mt-1 flex w-full flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed border-zinc-700 bg-zinc-950/40 px-6 py-12 text-center transition-colors hover:border-violet-500/50 hover:bg-zinc-900">
          <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-600 transition-transform group-hover:scale-105 dark:text-violet-300">
            <FolderOpen className="h-6 w-6" />
          </span>
          <span className="text-sm font-medium text-zinc-200">Drop your documents here, or choose them</span>
          <span className="text-xs text-zinc-500">PDF, Word, Excel, PowerPoint, text, Markdown, CSV, HTML · up to 25 MB each · up to {maxFiles}</span>
          <span className="mt-1 text-[11px] text-zinc-600">A whole folder’s worth is fine — say what they are and how {agentName} should use them after.</span>
        </button>
      ) : (
        <>
          {shown.length > 0 ? (
            <ul className="mt-1 divide-y divide-zinc-800/80 rounded-2xl border border-zinc-800 bg-zinc-900/40">
              {shown.map((d) => (
                <DocRow key={d.key} doc={d} agentName={agentName} stepTokens={stepTokens} budgeted={budgeted}
                  picked={picked.has(d.key)} open={open === d.key}
                  onPick={pick} onOpen={toggleOpen} onPatch={onPatch} onRemove={removeOne} />
              ))}
            </ul>
          ) : (
            <p className="mt-1 rounded-2xl border border-dashed border-zinc-800 px-4 py-8 text-center text-xs text-zinc-500">
              No document {query ? <>matches “{query}”</> : 'here'}.
            </p>
          )}
          {!full && (
            <button onClick={onUpload}
              className="mt-2.5 flex w-full items-center justify-center gap-1.5 rounded-xl border border-dashed border-zinc-700 px-3 py-2.5 text-xs text-zinc-500 transition-colors hover:border-violet-500/50 hover:text-zinc-300">
              <Plus className="h-3.5 w-3.5" /> Drop more files anywhere here, or click to add
            </button>
          )}
        </>
      )}
      {notice && <p className="mt-2 text-[11px] text-amber-600 dark:text-amber-400">{notice}</p>}
    </>
  )
}

/** A check box: on, off, or some of them ('some'). */
function Box({ state, onClick, label }: { state: boolean | 'some'; onClick: (e: ReactMouseEvent) => void; label: string }) {
  return (
    <button role="checkbox" aria-checked={state === 'some' ? 'mixed' : state} aria-label={label} title={label} onClick={onClick}
      className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-[5px] border transition-colors ${state
        ? 'border-violet-500 bg-violet-600 text-white' : 'border-zinc-600 bg-zinc-950 hover:border-zinc-400'}`}>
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
          className={`absolute ${align === 'left' ? 'left-0' : 'right-0'} z-30 w-[min(18rem,calc(100vw-3rem))] rounded-xl border border-zinc-700 bg-zinc-900 p-1 shadow-2xl shadow-black/30 ${up ? 'bottom-full mb-1.5' : 'top-full mt-1.5'}`}>
          {USAGE_ORDER.map((u) => {
            const look = USAGE_LOOKS[u]
            const UIcon = look.icon
            const on = value === u
            return (
              <button key={u} role="menuitemradio" aria-checked={on} onClick={() => { onPick(u); setOpen(false) }}
                className={`flex w-full items-start gap-2.5 rounded-lg px-2.5 py-2 text-left transition-colors ${on ? 'bg-violet-500/10' : 'hover:bg-zinc-800'}`}>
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
    <li className={`group relative first:rounded-t-2xl last:rounded-b-2xl ${picked ? 'bg-violet-500/[0.07]' : open ? 'bg-zinc-800/20' : 'hover:bg-zinc-800/25'}`}>
      {doc.status === 'error' && <span className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-red-500" aria-hidden />}
      <div className="flex items-center gap-2.5 px-3 py-2">
        <Box state={picked} onClick={(e) => onPick(doc.key, e.shiftKey)} label={`Pick ${doc.name}`} />
        <span className={`relative flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${look.tone}`} title={look.tag}>
          <Icon className="h-4 w-4" />
          {doc.status === 'staging' && (
            <span className="absolute -bottom-0.5 -right-0.5 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-zinc-900">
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
        <div className="space-y-2.5 px-3 pb-3 pl-[3.25rem] wide:pl-[4.75rem]">
          {doc.status !== 'error' && (
            <label className="block">
              <span className="mb-1 block text-[11px] font-medium text-zinc-500">What is it?</span>
              <input value={doc.description} maxLength={500} autoFocus
                onChange={(e) => onPatch([doc.key], { description: e.target.value })}
                placeholder="e.g. Our refund policy for EU customers, updated March 2026"
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-base text-zinc-200 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none wide:text-sm" />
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
                    : doc.pick ? `From your library · ${doc.pick.agent_name}` : 'Uploaded'}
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
