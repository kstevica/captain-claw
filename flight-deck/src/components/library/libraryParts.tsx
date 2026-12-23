import { useContext, type ReactNode } from 'react'
import { AlertTriangle, Bot, Folder, Loader2, Maximize2, Minimize2, Moon, Sparkles } from 'lucide-react'
import { fmtRelative } from '../../services/schedulerApi'
import { isFolderSourceId, type Facet, type LibraryState } from '../../services/fileLibraryApi'
import { useProcessStore } from '../../stores/processStore'
import { groupByState, type SourceState } from './sourceGroups'
import { DialogFullscreen } from './dialogFullscreen'

// Pieces the File library and the Data library share: the scan's progress
// line, a filter list with counts, the agents-and-folders filter, where a
// file or table lives, search-term highlighting, and the fullscreen switch
// (Shared folders has it too).

export const libraryIconBtn = 'rounded-lg p-2 text-zinc-500 transition-colors hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-50'

/** Fills the window with the host dialog (DialogFullscreen), or back.
 *  Nothing without a host that can. */
export function FullscreenButton({ className = libraryIconBtn }: { className?: string }) {
  const host = useContext(DialogFullscreen)
  if (!host) return null
  const label = host.fullscreen ? 'Exit fullscreen' : 'Fullscreen'
  return (
    <button onClick={host.toggle} className={className} title={label} aria-label={label} aria-pressed={host.fullscreen}>
      {host.fullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
    </button>
  )
}

type Tone = 'violet' | 'emerald'
const TONE: Record<Tone, { icon: string; bar: string }> = {
  violet: { icon: 'text-violet-500 dark:text-violet-400', bar: 'bg-violet-500' },
  emerald: { icon: 'text-emerald-600 dark:text-emerald-400', bar: 'bg-emerald-500' },
}

/** Where a library's scan stands: looking, summarising n of m, why it
 *  stopped, or up to date. `noun` is what it holds ("file", "table"). */
export function ScanStatus({ state, noun, tone = 'violet' }: { state: LibraryState | null; noun: string; tone?: Tone }) {
  if (!state) return null
  const { job, counts } = state
  const t = TONE[tone]
  const many = (n: number) => `${n} ${noun}${n === 1 ? '' : 's'}`
  if (job.running) {
    const pct = job.total ? Math.round(((job.done + job.failed) / job.total) * 100) : 0
    return (
      <div className="flex min-w-0 items-center gap-2 text-xs text-zinc-400" title={job.current ? `Reading ${job.current}` : undefined}>
        <Loader2 className={`h-3.5 w-3.5 shrink-0 animate-spin ${t.icon}`} />
        {job.phase === 'summarizing' ? (
          <>
            <span className="shrink-0">Summarising {Math.min(job.done + job.failed + 1, job.total)} of {job.total}</span>
            <span className="h-1.5 w-20 shrink-0 overflow-hidden rounded-full bg-zinc-800">
              <span className={`block h-full rounded-full ${t.bar} transition-all`} style={{ width: `${pct}%` }} />
            </span>
          </>
        ) : <span>Looking for new {noun}s…</span>}
      </div>
    )
  }
  if (job.message) {
    return (
      <div className="flex min-w-0 items-center gap-1.5 text-xs text-amber-700 dark:text-amber-400" title={job.message}>
        <AlertTriangle className="h-3.5 w-3.5 shrink-0" /><span className="truncate">{job.message}</span>
      </div>
    )
  }
  return (
    <div className="flex min-w-0 items-center gap-1.5 text-xs text-zinc-500">
      <Sparkles className={`h-3.5 w-3.5 shrink-0 ${t.icon}`} />
      <span className="truncate">
        {counts.total === 0 ? `No ${noun}s yet`
          : counts.pending ? `${many(counts.pending)} waiting for a summary`
            : `Up to date · ${many(counts.total)}`}
        {job.finished_at && !counts.pending ? ` · checked ${fmtRelative(Math.min(job.finished_at, Date.now() / 1000))}` : ''}
      </span>
    </div>
  )
}

/** One filter: "All" plus each value with its count. A selected value that
 *  no longer has anything still shows (at 0), so it can be cleared. */
export function FacetGroup({ title, allLabel, facets, value, onChange, dot, labelOf }: {
  title: string; allLabel: string; facets: Facet[]; value: string
  onChange: (v: string) => void; dot?: (id: string) => ReactNode
  /** The label of a selected value missing from `facets`. */
  labelOf?: (id: string) => string
}) {
  const all = facets.reduce((n, f) => n + f.count, 0)
  const rows = value && !facets.some((f) => f.id === value)
    ? [...facets, { id: value, label: labelOf?.(value) || value, count: 0 }]
    : facets
  const row = (id: string, label: string, count: number, icon?: ReactNode) => (
    <li key={id || '_all'}>
      <FacetRow label={label} count={count} icon={icon} active={value === id} onClick={() => onChange(id === value ? '' : id)} />
    </li>
  )
  return (
    <div>
      <FacetTitle>{title}</FacetTitle>
      <ul className="flex flex-col gap-0.5">
        {row('', allLabel, all)}
        {rows.map((f) => row(f.id, f.label, f.count, dot?.(f.id)))}
      </ul>
    </div>
  )
}

/** A filter list's heading. */
export function FacetTitle({ children }: { children: ReactNode }) {
  return <div className="px-2.5 pb-1 text-[11px] font-medium uppercase tracking-wider text-zinc-500">{children}</div>
}

/** One row of a filter list: what it is, how many it holds, whether it is picked. */
export function FacetRow({ label, count, icon, active, onClick }: {
  label: string; count: number; icon?: ReactNode; active: boolean; onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      aria-pressed={active}
      className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[13px] transition-colors ${
        active ? 'bg-zinc-800 font-medium text-zinc-100' : 'text-zinc-400 hover:bg-zinc-800/50 hover:text-zinc-200'}`}
    >
      {icon}
      <span className="min-w-0 flex-1 truncate">{label}</span>
      <span className="shrink-0 text-[11px] tabular-nums text-zinc-500">{count}</span>
    </button>
  )
}

/** Where the files or tables are: the agents by what they are doing now —
 *  active, then sleeping, then offline — and below them the person's shared
 *  folders (vfs:<folder>), each folder marked as one. */
export function SourceFacetGroup({ agents, folders = [], value, onChange }: {
  agents: Facet[]; folders?: Facet[]; value: string; onChange: (v: string) => void
}) {
  const processes = useProcessStore((s) => s.processes)
  // A picked agent or folder that no longer has anything still shows (at 0),
  // in its group, so it can be cleared.
  const missing = value && ![...agents, ...folders].some((f) => f.id === value)
  const picked = isFolderSourceId(value)
  const label = picked ? value.slice(4) : processes.find((p) => p.slug === value)?.name || value
  const extra: Facet[] = missing ? [{ id: value, label, count: 0 }] : []
  const allAgents = picked ? agents : [...agents, ...extra]
  const allFolders = picked ? [...folders, ...extra] : folders
  const both = allFolders.length > 0
  const groups = groupByState(allAgents, processes)
  const rows = (facets: Facet[]) => facets.map((f) => (
    <li key={f.id}>
      <FacetRow
        label={f.label} count={f.count} active={value === f.id} onClick={() => onChange(f.id === value ? '' : f.id)}
        icon={both ? <SourceIcon folder={isFolderSourceId(f.id)} /> : undefined}
      />
    </li>
  ))
  return (
    <div>
      <FacetTitle>{both ? 'Agents & folders' : 'Agents'}</FacetTitle>
      <ul className="flex flex-col gap-0.5">
        <li>
          <FacetRow
            label={both ? 'Everywhere' : 'All agents'} active={!value} onClick={() => onChange('')}
            count={[...agents, ...folders].reduce((n, f) => n + f.count, 0)}
          />
        </li>
        {!groups && rows([...allAgents, ...allFolders])}
      </ul>
      {groups?.map((g) => (
        <SourceSection key={g.id} label={g.label} mark={<StateMark state={g.id} />}>{rows(g.facets)}</SourceSection>
      ))}
      {groups && both && (
        <SourceSection label="Shared folders" mark={<Folder className="h-3 w-3 text-sky-600 dark:text-sky-400" />}>{rows(allFolders)}</SourceSection>
      )}
    </div>
  )
}

/** One part of the agents-and-folders filter, under a small heading. */
function SourceSection({ label, mark, children }: { label: string; mark: ReactNode; children: ReactNode }) {
  return (
    <section aria-label={label} className="mt-2.5">
      <div className="flex items-center gap-2 px-2.5 pb-1 text-[11px] font-medium text-zinc-500">
        <span className="flex w-3.5 shrink-0 justify-center" aria-hidden>{mark}</span>{label}
      </div>
      <ul className="flex flex-col gap-0.5">{children}</ul>
    </section>
  )
}

/** The states' marks, as the agent lists draw them. */
function StateMark({ state }: { state: SourceState }) {
  if (state === 'sleeping') return <Moon className="h-3 w-3 text-indigo-500 dark:text-indigo-400" />
  return <span className={`h-2 w-2 rounded-full ${state === 'active' ? 'bg-emerald-500 dark:bg-emerald-400' : 'bg-zinc-600'}`} />
}

export function SourceIcon({ folder, className = 'h-3.5 w-3.5' }: { folder: boolean; className?: string }) {
  return folder
    ? <Folder className={`${className} shrink-0 text-sky-600 dark:text-sky-400`} aria-label="Shared folder" />
    : <Bot className={`${className} shrink-0 text-zinc-500`} aria-label="Agent" />
}

/** A file's or table's agent — or its shared folder, marked as one. */
export function SourceName({ name, folder }: { name: string; folder: boolean }) {
  if (!folder) return <>{name}</>
  return (
    <span className="inline-flex min-w-0 items-center gap-1 align-bottom" title={`Shared folder ${name}`}>
      <Folder className="h-3 w-3 shrink-0 text-sky-600 dark:text-sky-400" />
      <span className="truncate">{name}</span>
    </span>
  )
}

export function Highlight({ text, terms }: { text: string; terms: string[] }) {
  if (!terms.length || !text) return <>{text}</>
  const re = new RegExp(`(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'gi')
  const parts = text.split(re)
  return (
    <>
      {parts.map((p, i) => (i % 2 === 1
        ? <mark key={i} className="rounded-sm bg-amber-400/30 px-0.5 text-inherit">{p}</mark>
        : <span key={i}>{p}</span>))}
    </>
  )
}
