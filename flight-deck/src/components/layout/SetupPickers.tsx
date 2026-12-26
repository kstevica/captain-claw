import { useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import {
  ArrowLeft, BookMarked, Check, ChevronRight, Cloud, Folder, FolderCheck, FolderSymlink, Layers, Library, Loader2, Plus, Search, Share2, X,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { folderDocs, type FolderPick } from '../../services/agentPreset'
import { fileLibraryApi, type LibraryItem } from '../../services/fileLibraryApi'
import {
  groupReached, kbApi, kbGroupsApi, suggestedTotal, type KbGroup, type KbSuggestions, type KnowledgeBase,
} from '../../services/knowledgeBases'
import { GroupSuggestOffer } from '../library/KbGroups'
import { KbSuggestionsDialog, SuggestOffer } from '../library/KbSuggestions'
import { vfsApi, type FolderRef } from '../../services/vfsApi'
import type { VFSEntry, VFSProject } from '../../stores/vfsStore'
import { SETUP_EXTS, extOf, fileLook, fmtBytes, folderKey, plural } from './agentSetup'

// ── Where the setup's documents come from, besides an upload ─────────
//
// Two pickers over the setup dialog, in the same frame: the File library
// (what the person's agents made or were given, searchable) and the shared
// folders (the tree the agents work in — the person's own folders, linked
// and mounted ones, and those shared with them), where a file or a whole
// folder can be picked. A folder is opened up into its documents only when
// it's added (GET /fd/agent-preset/folder-docs), so picking one is instant.
//
// A third, for an agent, attaches knowledge bases (KbPicker): documents read
// once and kept by the person, which the agent then searches with its own —
// and their groups of them, each attached as one. It is also the agent's
// Materials' way to attach one.

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** A file in the shared folders on its way to the setup: where it is, its name, and its folder as shown. */
export interface FolderFile extends FolderPick { name: string; size: number; label: string }

const PRIMARY = 'inline-flex h-10 items-center justify-center gap-2 rounded-full bg-violet-600 px-5 text-sm font-semibold text-white shadow-sm shadow-violet-900/20 transition-colors hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-50'
const QUIET = 'inline-flex h-10 items-center justify-center gap-2 rounded-full border border-[var(--fd-line)] px-5 text-sm font-medium text-zinc-300 transition-colors hover:bg-[var(--fd-hover)] hover:text-zinc-100 disabled:opacity-50'
const FIELD = 'w-full rounded-full border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] py-2.5 pl-10 pr-9 text-base text-zinc-200 shadow-sm placeholder:text-zinc-500 focus:border-violet-500/60 focus:outline-none focus:ring-4 focus:ring-violet-500/10 wide:py-2 wide:text-sm'

/** The frame both pickers share: a header with the way back, a search, the list, the footer. */
export function PickerShell({ icon: Icon, title, hint, onBack, search, children, footer }: {
  icon: LucideIcon
  title: string
  hint: ReactNode
  onBack: () => void
  search?: ReactNode
  children: ReactNode
  footer: ReactNode
}) {
  return (
    <div className="fd-fade absolute inset-0 z-30 flex flex-col bg-[var(--fd-surface)]">
      <div className="flex shrink-0 items-center gap-3 border-b border-[var(--fd-line)] px-4 py-3.5 wide:px-6">
        <button onClick={onBack} aria-label="Back to your material" title="Back (Esc)"
          className="-ml-1.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-zinc-400 transition-colors hover:bg-[var(--fd-hover)] hover:text-zinc-100">
          <ArrowLeft className="h-[18px] w-[18px]" />
        </button>
        <span className="hidden h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)] sm:flex">
          <Icon className="h-5 w-5" />
        </span>
        <div className="min-w-0">
          <h3 className="truncate text-base font-semibold tracking-tight text-zinc-100">{title}</h3>
          <p className="truncate text-xs text-zinc-500">{hint}</p>
        </div>
      </div>
      {search && <div className="shrink-0 px-4 pt-4 wide:px-6">{search}</div>}
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4 wide:px-6">{children}</div>
      <div className="shrink-0 border-t border-[var(--fd-line)] bg-[var(--fd-shell)]/50 px-4 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] wide:px-6">
        {footer}
      </div>
    </div>
  )
}

function SearchField({ value, onChange, placeholder, label }: {
  value: string; onChange: (v: string) => void; placeholder: string; label: string
}) {
  return (
    <label className="relative block">
      <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
      <input autoFocus value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} aria-label={label} className={FIELD} />
      {value && (
        <button onClick={() => onChange('')} aria-label="Clear the search"
          className="absolute right-2 top-1/2 flex h-6 w-6 -translate-y-1/2 items-center justify-center rounded-full text-zinc-500 hover:bg-[var(--fd-hover)] hover:text-zinc-200">
          <X className="h-3.5 w-3.5" />
        </button>
      )}
    </label>
  )
}

function Waiting({ text = 'Loading…' }: { text?: string }) {
  return <p className="flex items-center justify-center gap-2 py-16 text-sm text-zinc-500"><Loader2 className="h-4 w-4 animate-spin" /> {text}</p>
}

function Nothing({ icon: Icon, title, children }: { icon: LucideIcon; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center px-6 py-16 text-center">
      <span className="fd-empty-mark"><Icon className="h-6 w-6" /></span>
      <p className="fd-empty-title mt-4 text-[15px]">{title}</p>
      {children && <p className="fd-empty-text mt-1 max-w-sm text-xs leading-relaxed">{children}</p>}
    </div>
  )
}

/** A round tick: on, off, or on because a folder around it is picked (`covered`). */
function Tick({ on, covered = false, disabled = false, onClick, label }: {
  on: boolean; covered?: boolean; disabled?: boolean; onClick: () => void; label: string
}) {
  return (
    <button role="checkbox" aria-checked={on || covered} aria-label={label} title={covered ? 'In a folder you picked' : label}
      disabled={disabled || covered} onClick={(e) => { e.stopPropagation(); onClick() }}
      className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border transition-all ${on
        ? 'border-violet-500 bg-violet-600 text-white shadow-sm shadow-violet-900/30'
        : covered ? 'border-violet-500/40 bg-violet-500/20 text-violet-700 dark:text-violet-200'
          : 'border-zinc-600 bg-[var(--fd-surface-raised)] text-transparent hover:border-violet-500/70 disabled:opacity-40'}`}>
      <Check className="h-3 w-3" strokeWidth={3} />
    </button>
  )
}

/** The tick of a card that is itself the button. */
function TickMark({ on }: { on: boolean }) {
  return (
    <span aria-hidden className={`ml-auto flex h-5 w-5 shrink-0 items-center justify-center rounded-full border transition-all ${on
      ? 'border-violet-500 bg-violet-600 text-white shadow-sm shadow-violet-900/30'
      : 'border-zinc-600 bg-[var(--fd-surface-raised)] text-transparent group-hover:border-violet-500/70'}`}>
      <Check className="h-3 w-3" strokeWidth={3} />
    </span>
  )
}

// ── The File library ─────────────────────────────────────────────────

/** Documents already on the deck: what the person's agents made or were
 *  given, from the File library. */
export function LibraryPicker({ have, room, onCancel, onAdd }: {
  have: Set<string>
  room: number
  onCancel: () => void
  onAdd: (items: LibraryItem[]) => void
}) {
  const [q, setQ] = useState('')
  const [items, setItems] = useState<LibraryItem[] | null>(null)
  const [err, setErr] = useState('')
  const [sel, setSel] = useState<Map<string, LibraryItem>>(() => new Map())

  useEffect(() => {
    let live = true
    const t = setTimeout(() => {
      fileLibraryApi.files({ q: q.trim(), limit: 300, sort: 'recent' })
        .then((page) => { if (live) { setItems(page.items.filter((i) => SETUP_EXTS.has(extOf(i.filename)))); setErr('') } })
        .catch((e) => { if (live) setErr(message(e)) })
    }, q ? 250 : 0)
    return () => { live = false; clearTimeout(t) }
  }, [q])

  const toggle = (item: LibraryItem) => {
    const next = new Map(sel)
    if (next.has(item.id)) next.delete(item.id)
    else if (next.size < room) next.set(item.id, item)
    setSel(next)
  }

  return (
    <PickerShell icon={Library} title="From your library" hint={`Documents your agents made or were given · up to ${room} more`}
      onBack={onCancel}
      search={<SearchField value={q} onChange={setQ} placeholder="Search by name, title or what's in it…" label="Search your library" />}
      footer={(
        <div className="flex flex-col-reverse gap-2 wide:flex-row wide:items-center">
          <span className="text-xs text-zinc-500 wide:mr-auto">{sel.size ? `${plural(sel.size, 'document')} picked` : 'Pick the documents to add'}</span>
          <button onClick={onCancel} className={QUIET}>Cancel</button>
          <button onClick={() => onAdd([...sel.values()])} disabled={sel.size === 0} className={PRIMARY}>
            <Plus className="h-4 w-4" /> {sel.size ? `Add ${plural(sel.size, 'document')}` : 'Add documents'}
          </button>
        </div>
      )}>
      {err && <p className="py-16 text-center text-sm text-red-600 dark:text-red-400">Couldn't load your library: {err}</p>}
      {!err && items === null && <Waiting />}
      {items && items.length === 0 && (
        q.trim()
          ? <Nothing icon={Search} title={`No documents match “${q.trim()}”`}>Try another word, or a part of its name.</Nothing>
          : <Nothing icon={Library} title="Nothing in your library yet">Files your agents make or are given show up here once the Library has looked at them.</Nothing>
      )}
      {items && items.length > 0 && (
        <ul className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
          {items.map((item) => {
            const added = have.has(item.id)
            const on = sel.has(item.id)
            const full = !on && sel.size >= room
            const look = fileLook(item.filename)
            const Icon = look.icon
            return (
              <li key={item.id}>
                <button onClick={() => toggle(item)} disabled={added || full} aria-pressed={on}
                  className={`group flex h-full w-full gap-3 rounded-2xl border p-3.5 text-left transition-all disabled:opacity-50 ${on
                    ? 'border-violet-500/60 bg-violet-500/10 shadow-sm ring-1 ring-violet-500/30'
                    : 'border-[var(--fd-line)] bg-[var(--fd-surface-raised)] hover:-translate-y-px hover:border-violet-500/35 hover:shadow-sm'}`}>
                  <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${look.tone}`}><Icon className="h-[18px] w-[18px]" /></span>
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="flex items-center gap-2">
                      <span className="truncate text-sm font-medium text-zinc-100">{item.title || item.filename}</span>
                      <TickMark on={on || added} />
                    </span>
                    <span className="truncate text-[11px] text-zinc-500">
                      {item.title ? `${item.filename} · ` : ''}{item.agent_name} · {fmtBytes(item.size)}
                    </span>
                    {item.summary && <span className="mt-1.5 line-clamp-2 text-xs leading-snug text-zinc-500">{item.summary}</span>}
                    {added && <span className="mt-1.5 text-[11px] font-medium text-violet-700 dark:text-violet-300">Already added</span>}
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </PickerShell>
  )
}

// ── The shared folders ───────────────────────────────────────────────

type Pick =
  | { kind: 'file'; ref: FolderRef; path: string; name: string; size: number; label: string }
  | { kind: 'dir'; ref: FolderRef; path: string; name: string; label: string }

const refOf = (p: VFSProject): FolderRef => ({ project: p.name, owner: p.shared ? p.owner_id || '' : '' })
const labelOf = (p: VFSProject) => p.title || p.name
const pickKey = (ref: FolderRef, path: string) => `${ref.owner}\u0000${ref.project}\u0000${path}`
const inMount = (p: VFSProject) => p.kind === 'gdrive' || p.kind === 'onedrive' || !!p.drive

function folderIcon(p: VFSProject): LucideIcon {
  if (p.shared) return Share2
  if (inMount(p)) return Cloud
  if (p.kind === 'link' || p.link_path) return FolderSymlink
  return Folder
}

/** What a folder card says under its name. */
function folderLine(p: VFSProject): string {
  return [
    p.shared && `from ${p.owner_name || p.owner_email || 'someone'}`,
    inMount(p) && (p.kind === 'onedrive' ? 'OneDrive' : 'Google Drive'),
    (p.kind === 'link' || p.link_path) && !inMount(p) && 'linked',
    plural(p.files, 'file'),
    p.bytes ? fmtBytes(p.bytes) : '',
  ].filter(Boolean).join(' · ')
}

/** Files and whole folders from the shared folders. */
export function FolderPicker({ have, room, onCancel, onAdd }: {
  /** Files already among the material (folderKey). */
  have: Set<string>
  /** How many more documents the material takes. */
  room: number
  onCancel: () => void
  /** The documents picked, folders opened up; `notice`: what was left out, and why. */
  onAdd: (files: FolderFile[], notice: string) => void
}) {
  const [folders, setFolders] = useState<VFSProject[] | null>(null)
  const [err, setErr] = useState('')
  const [at, setAt] = useState<{ folder: VFSProject; path: string } | null>(null)
  const [entries, setEntries] = useState<VFSEntry[] | null>(null)
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<{ path: string; name: string; size: number }[] | null>(null)
  const [sel, setSel] = useState<Map<string, Pick>>(() => new Map())
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    vfsApi.projects().then((list) => setFolders(list.filter((p) => !p.missing))).catch((e) => setErr(message(e)))
  }, [])

  // One level of the folder that's open.
  useEffect(() => {
    if (!at) return
    let live = true
    setEntries(null)
    setErr('')
    vfsApi.list(refOf(at.folder), at.path)
      .then((got) => { if (live) setEntries(got) })
      .catch((e) => { if (live) setErr(message(e)) })
    return () => { live = false }
  }, [at])

  // In a folder, the search finds files by name in all of it.
  useEffect(() => {
    if (!at || !q.trim()) { setHits(null); return }
    let live = true
    const t = setTimeout(() => {
      vfsApi.search(q.trim(), refOf(at.folder), 300)
        .then((got) => { if (live) setHits(got.files.map((f) => ({ path: f.path, name: f.name, size: f.size }))) })
        .catch((e) => { if (live) setErr(message(e)) })
    }, 250)
    return () => { live = false; clearTimeout(t) }
  }, [at, q])

  const open = (folder: VFSProject, path = '') => { setAt({ folder, path }); setQ('') }
  const readable = (name: string) => SETUP_EXTS.has(extOf(name)) || (!!at && inMount(at.folder) && !extOf(name))

  const picks = [...sel.values()]
  const pickedFiles = picks.filter((p) => p.kind === 'file').length
  const pickedDirs = picks.length - pickedFiles
  /** A folder around this path, in the same shared folder, is picked. */
  const covered = (ref: FolderRef, path: string) => picks.some((p) => p.kind === 'dir'
    && p.ref.project === ref.project && p.ref.owner === ref.owner && p.path !== path
    && (p.path === '' || path.startsWith(`${p.path}/`)))

  const toggle = (pick: Pick) => setSel((prev) => {
    const next = new Map(prev)
    const k = pickKey(pick.ref, pick.path)
    if (next.has(k)) next.delete(k)
    else {
      next.set(k, pick)
      // A folder takes in what was picked inside it.
      if (pick.kind === 'dir') {
        for (const [key, p] of next) {
          if (key !== k && p.ref.project === pick.ref.project && p.ref.owner === pick.ref.owner
            && (pick.path === '' || p.path.startsWith(`${pick.path}/`))) next.delete(key)
        }
      }
    }
    return next
  })

  const add = async () => {
    if (!picks.length || busy) return
    setBusy(true)
    setErr('')
    const out = new Map<string, FolderFile>()
    const put = (f: FolderFile) => { const k = folderKey(f); if (!have.has(k)) out.set(k, f) }
    let skipped = 0
    let tooBig = 0
    let cut = false
    const failed: string[] = []
    const empty: string[] = []
    const dirs = picks.filter((p): p is Extract<Pick, { kind: 'dir' }> => p.kind === 'dir')
    const got = await Promise.allSettled(dirs.map((d) => folderDocs(d.ref, d.path)))
    got.forEach((r, i) => {
      const d = dirs[i]
      if (r.status === 'rejected') { failed.push(d.name); return }
      skipped += r.value.skipped
      tooBig += r.value.too_big
      cut ||= r.value.truncated
      if (!r.value.files.length) empty.push(d.name)
      for (const f of r.value.files) put({ ...d.ref, path: f.path, name: f.name, size: f.size, label: d.label })
    })
    for (const p of picks) if (p.kind === 'file') put({ ...p.ref, path: p.path, name: p.name, size: p.size, label: p.label })
    const list = [...out.values()]
    const notice = [
      list.length > room ? `Only the first ${room} were added: a setup reads up to that many more.` : '',
      empty.length ? `No documents it reads in ${empty.join(', ')}.` : '',
      skipped ? `Left out ${plural(skipped, 'file')} that ${skipped === 1 ? "isn't a document" : "aren't documents"} it reads (pictures, code…).` : '',
      tooBig ? `Left out ${plural(tooBig, 'document')} over 25 MB.` : '',
      cut ? 'A folder was too big to list all of it.' : '',
      failed.length ? `Couldn't open ${failed.join(', ')}.` : '',
    ].filter(Boolean).join(' ')
    setBusy(false)
    onAdd(list.slice(0, Math.max(0, room)), notice)
  }

  const shownFolders = useMemo(() => {
    const words = q.trim().toLowerCase()
    const list = folders ?? []
    return words && !at ? list.filter((p) => `${p.name} ${p.title ?? ''} ${p.owner_name ?? ''}`.toLowerCase().includes(words)) : list
  }, [folders, q, at])

  const crumbs = at ? at.path.split('/').filter(Boolean) : []
  const ref = at ? refOf(at.folder) : null
  const label = at ? labelOf(at.folder) : ''
  const hereCovered = !!ref && covered(ref, at!.path)
  const hereOn = !!ref && sel.has(pickKey(ref, at!.path))

  const row = (e: { type: 'dir' | 'file'; path: string; name: string; size: number }, where?: string) => {
    if (!ref || !at) return null
    const k = pickKey(ref, e.path)
    const on = sel.has(k)
    const inPicked = covered(ref, e.path)
    if (e.type === 'dir') {
      return (
        <li key={`d:${e.path}`} className="group flex items-center gap-3 px-3.5 py-2.5 transition-colors hover:bg-[var(--fd-hover)]">
          <Tick on={on} covered={inPicked} onClick={() => toggle({ kind: 'dir', ref, path: e.path, name: e.name, label })} label={`Pick the folder ${e.name}`} />
          <button onClick={() => open(at.folder, e.path)} className="flex min-w-0 flex-1 items-center gap-3 text-left">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-amber-500/10 text-amber-600 dark:text-amber-400">
              {on ? <FolderCheck className="h-[18px] w-[18px]" /> : <Folder className="h-[18px] w-[18px]" />}
            </span>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[13px] font-medium text-zinc-100">{e.name}</span>
              <span className="block text-[11px] text-zinc-500">{on ? 'Every document in it, and in its folders' : 'Folder'}</span>
            </span>
            <ChevronRight className="h-4 w-4 shrink-0 text-zinc-500 transition-transform group-hover:translate-x-0.5" />
          </button>
        </li>
      )
    }
    const ok = readable(e.name)
    const added = have.has(folderKey({ ...ref, path: e.path }))
    const look = fileLook(e.name)
    const Icon = look.icon
    const pick = () => toggle({ kind: 'file', ref, path: e.path, name: e.name, size: e.size, label })
    return (
      <li key={`f:${e.path}`}>
        <div role={ok && !added && !inPicked ? 'button' : undefined} tabIndex={ok && !added && !inPicked ? 0 : undefined}
          onClick={ok && !added && !inPicked ? pick : undefined}
          onKeyDown={(ev) => { if (ok && !added && !inPicked && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); pick() } }}
          className={`flex items-center gap-3 px-3.5 py-2.5 transition-colors ${ok && !added && !inPicked ? 'cursor-pointer hover:bg-[var(--fd-hover)]' : ''} ${on ? 'bg-violet-500/[0.06]' : ''}`}>
          <Tick on={on || added} covered={inPicked} disabled={!ok || added} onClick={pick} label={`Pick ${e.name}`} />
          <span className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${ok ? look.tone : 'bg-zinc-800/60 text-zinc-600'}`}>
            <Icon className="h-4 w-4" />
          </span>
          <span className={`min-w-0 flex-1 ${ok ? '' : 'opacity-60'}`}>
            <span className="block truncate text-[13px] font-medium text-zinc-100" title={e.path}>{e.name}</span>
            <span className="block truncate text-[11px] text-zinc-500">
              {[where, ok ? fmtBytes(e.size) : 'Not a document it reads', added && 'Already added'].filter(Boolean).join(' · ')}
            </span>
          </span>
        </div>
      </li>
    )
  }

  const dirs = (entries ?? []).filter((e) => e.type === 'dir' && !e.name.startsWith('.'))
  const files = (entries ?? []).filter((e) => e.type === 'file' && !e.name.startsWith('.'))
  const readableHere = files.filter((f) => readable(f.name)).length

  return (
    <PickerShell icon={Folder} title="From shared folders"
      hint={`Files, or whole folders, from the folders your agents work in · up to ${room} more`}
      onBack={at ? () => { setAt(null); setQ(''); setErr('') } : onCancel}
      search={folders && folders.length > 0 ? (
        <div className="space-y-3">
          {at && (
            <nav aria-label="Where you are" className="flex min-w-0 flex-wrap items-center gap-1 text-xs">
              <button onClick={() => { setAt(null); setQ('') }} className="rounded-full px-2 py-1 text-zinc-500 hover:bg-[var(--fd-hover)] hover:text-zinc-200">All folders</button>
              {[label, ...crumbs].map((c, i) => {
                const last = i === crumbs.length
                return (
                  <span key={`${i}:${c}`} className="flex min-w-0 items-center gap-1">
                    <ChevronRight className="h-3 w-3 shrink-0 text-zinc-600" />
                    <button onClick={() => open(at.folder, crumbs.slice(0, i).join('/'))} disabled={last}
                      className={`max-w-[14rem] truncate rounded-full px-2 py-1 ${last ? 'bg-[var(--fd-selected)] font-medium text-zinc-100' : 'text-zinc-500 hover:bg-[var(--fd-hover)] hover:text-zinc-200'}`}>
                      {c}
                    </button>
                  </span>
                )
              })}
            </nav>
          )}
          <SearchField value={q} onChange={setQ} placeholder={at ? `Find a file in ${label}` : 'Find a folder'}
            label={at ? `Find a file in ${label}` : 'Find a folder'} />
        </div>
      ) : undefined}
      footer={(
        <div className="flex flex-col-reverse gap-2 wide:flex-row wide:items-center">
          <span className="text-xs text-zinc-500 wide:mr-auto">
            {picks.length
              ? [pickedFiles && plural(pickedFiles, 'document'), pickedDirs && plural(pickedDirs, 'folder')].filter(Boolean).join(' and ') + ' picked'
              : 'Tick documents, or whole folders — every document in a folder is added'}
          </span>
          <button onClick={onCancel} disabled={busy} className={QUIET}>Cancel</button>
          <button onClick={() => void add()} disabled={!picks.length || busy || room <= 0} className={PRIMARY}>
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
            {busy ? 'Finding the documents…' : pickedDirs ? 'Add them' : pickedFiles ? `Add ${plural(pickedFiles, 'document')}` : 'Add documents'}
          </button>
        </div>
      )}>
      {err && <p className="pb-4 text-center text-sm text-red-600 dark:text-red-400">{err}</p>}

      {!at && (
        <>
          {folders === null && !err && <Waiting />}
          {folders?.length === 0 && (
            <Nothing icon={Folder} title="No shared folders yet">
              Folders your agents and you make — and ones linked, mounted from Google Drive or OneDrive, or shared with you — show up here.
            </Nothing>
          )}
          {!!folders?.length && (
            shownFolders.length ? (
              <ul className="grid grid-cols-1 gap-2.5 md:grid-cols-2" aria-label="Folders">
                {shownFolders.map((p) => {
                  const r = refOf(p)
                  const on = sel.has(pickKey(r, ''))
                  const Icon = folderIcon(p)
                  return (
                    <li key={`${r.owner}/${p.name}`}
                      className={`group flex items-center gap-3 rounded-2xl border p-3 transition-all ${on
                        ? 'border-violet-500/60 bg-violet-500/10 shadow-sm ring-1 ring-violet-500/30'
                        : 'border-[var(--fd-line)] bg-[var(--fd-surface-raised)] hover:-translate-y-px hover:border-violet-500/35 hover:shadow-sm'}`}>
                      <Tick on={on} onClick={() => toggle({ kind: 'dir', ref: r, path: '', name: labelOf(p), label: labelOf(p) })} label={`Pick all of ${labelOf(p)}`} />
                      <button onClick={() => open(p)} className="flex min-w-0 flex-1 items-center gap-3 text-left">
                        <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl transition-colors ${on
                          ? 'bg-violet-600 text-white' : 'bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)]'}`}>
                          <Icon className="h-[18px] w-[18px]" />
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-sm font-medium text-zinc-100">{labelOf(p)}</span>
                          <span className="block truncate text-[11px] text-zinc-500">{on ? 'All of it — every document in it' : folderLine(p)}</span>
                        </span>
                        <ChevronRight className="h-4 w-4 shrink-0 text-zinc-500 transition-transform group-hover:translate-x-0.5" />
                      </button>
                    </li>
                  )
                })}
              </ul>
            ) : <Nothing icon={Search} title={`No folder matches “${q.trim()}”`} />
          )}
        </>
      )}

      {at && ref && (
        hits ? (
          hits.length ? (
            <ul className="divide-y divide-[var(--fd-line)] overflow-hidden rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)]" aria-label="Files found">
              {hits.map((h) => row({ type: 'file', path: h.path, name: h.name, size: h.size },
                h.path.includes('/') ? h.path.slice(0, h.path.lastIndexOf('/')) : label))}
            </ul>
          ) : <Nothing icon={Search} title={`Nothing in ${label} matches “${q.trim()}”`} />
        ) : entries === null ? (!err && <Waiting />) : (
          <>
            <div className={`mb-3 flex items-center gap-3 rounded-2xl border px-3.5 py-3 transition-colors ${hereOn
              ? 'border-violet-500/50 bg-violet-500/10' : 'border-dashed border-[var(--fd-line)] bg-[var(--fd-shell)]/40'}`}>
              <Tick on={hereOn} covered={hereCovered}
                onClick={() => toggle({ kind: 'dir', ref, path: at.path, name: crumbs[crumbs.length - 1] || label, label })}
                label={`Pick all of ${crumbs[crumbs.length - 1] || label}`} />
              <span className="min-w-0 flex-1">
                <span className="block text-[13px] font-medium text-zinc-100">
                  {hereOn || hereCovered ? 'This whole folder is picked' : 'Pick this whole folder'}
                </span>
                <span className="block text-[11px] text-zinc-500">
                  {readableHere || dirs.length
                    ? `${readableHere ? plural(readableHere, 'document') : 'No documents'} here${dirs.length ? `, and what's in ${plural(dirs.length, 'folder')}` : ''}`
                    : 'Nothing in it to read'}
                </span>
              </span>
            </div>
            {dirs.length + files.length ? (
              <ul className="divide-y divide-[var(--fd-line)] overflow-hidden rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)]" aria-label={`In ${label}`}>
                {dirs.map((d) => row(d))}
                {files.map((f) => row(f))}
              </ul>
            ) : <Nothing icon={Folder} title="This folder is empty" />}
          </>
        )
      )}
    </PickerShell>
  )
}


// ── Knowledge bases, attached to an agent ─────────────────────────────

const ago = (epoch: number) => {
  const s = Math.max(0, Date.now() / 1000 - epoch)
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`
  if (s < 86400) return `${Math.round(s / 3600)} h ago`
  return `${plural(Math.round(s / 86400), 'day')} ago`
}

/** The person's knowledge bases, each attached to the agent with a click (and detached again):
 *  it searches them from its next reply; groups above them, each attached as one.
 *  ``onChanged``: the names attached now (a group's as “the group …”). */
export function KbPicker({ agent, onBack, onChanged }: {
  agent: { slug: string; name: string }
  onBack: () => void
  onChanged?: (attached: string[]) => void
}) {
  const [bases, setBases] = useState<KnowledgeBase[] | null>(null)
  const [groups, setGroups] = useState<KbGroup[]>([])
  const [on, setOn] = useState<Set<string>>(new Set())
  // Groups attached to it, and how many bases it searches in all (at most ``most``).
  const [onGroups, setOnGroups] = useState<Set<string>>(new Set())
  const [searched, setSearched] = useState(0)
  const [most, setMost] = useState(12)
  // Past ``most`` (a group shared with the person grew): the ones it doesn't search.
  const [leftOut, setLeftOut] = useState<string[]>([])
  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const [q, setQ] = useState('')
  // Just attached, and it suggests how to work: offered. ``review``: its list, open.
  const [offer, setOffer] = useState<{ id: string; name: string; suggestions: KbSuggestions } | null>(null)
  const [groupOffer, setGroupOffer] = useState<{ id: string; bases: { id: string; name: string; count: number }[] } | null>(null)
  const [review, setReview] = useState<{ id: string; name: string } | null>(null)

  const mine = () => kbApi.forAgent(agent.slug).then((r) => {
    setOn(new Set(r.bases.map((b) => b.id)))
    setOnGroups(new Set((r.groups ?? []).map((g) => g.id)))
    setSearched(r.searched ?? r.bases.length)
    setMost(r.max_bases ?? 12)
    setLeftOut(r.left_out ?? [])
  })
  useEffect(() => {
    let live = true
    Promise.all([kbApi.list(), kbGroupsApi.list().catch(() => ({ groups: [] as KbGroup[] })), mine()])
      .then(([all, g]) => { if (live) { setBases(all.bases); setGroups(g.groups) } })
      .catch((e) => { if (live) setErr(message(e)) })
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [agent.slug])

  const said = (bs: Set<string>, gs: Set<string>) => onChanged?.([
    ...groups.filter((g) => gs.has(g.id)).map((g) => `the group ${g.name}`),
    ...(bases ?? []).filter((x) => bs.has(x.id)).map((x) => x.name),
  ])

  const toggle = async (b: KnowledgeBase) => {
    if (busy) return
    setBusy(b.id)
    setErr('')
    try {
      const next = new Set(on)
      if (on.has(b.id)) {
        await kbApi.detach(b.id, agent.slug)
        next.delete(b.id)
        if (offer?.id === b.id) setOffer(null)
      } else {
        const res = await kbApi.attach(b.id, agent.slug)
        next.add(b.id)
        if (res.attached && res.kb.suggestions && suggestedTotal(res.kb.suggestions) > 0) {
          setOffer({ id: b.id, name: b.name, suggestions: res.kb.suggestions })
        }
      }
      setOn(next)
      said(next, onGroups)
      await mine()
    } catch (e) {
      setErr(message(e))
    } finally {
      setBusy('')
    }
  }

  const toggleGroup = async (g: KbGroup) => {
    if (busy) return
    setBusy(g.id)
    setErr('')
    try {
      const next = new Set(onGroups)
      if (onGroups.has(g.id)) {
        await kbGroupsApi.detach(g.id, agent.slug)
        next.delete(g.id)
        if (groupOffer?.id === g.id) setGroupOffer(null)
      } else {
        const res = await kbGroupsApi.attach(g.id, agent.slug)
        next.add(g.id)
        if (res.attached && res.suggestions.length) setGroupOffer({ id: g.id, bases: res.suggestions })
      }
      setOnGroups(next)
      said(on, next)
      await mine()
    } catch (e) {
      setErr(message(e))
    } finally {
      setBusy('')
    }
  }

  // A base it searches through an attached group: which ones.
  const via = useMemo(() => {
    const out = new Map<string, string[]>()
    for (const g of groups) {
      if (!onGroups.has(g.id)) continue
      for (const b of groupReached(g)) out.set(b.id, [...(out.get(b.id) ?? []), g.name])
    }
    return out
  }, [groups, onGroups])

  const shown = useMemo(() => {
    const words = q.trim().toLowerCase()
    return (bases ?? []).filter((b) => !words || b.name.toLowerCase().includes(words))
  }, [bases, q])

  return (
    <PickerShell icon={BookMarked} title="Knowledge bases" onBack={onBack}
      hint={`Documents read once, kept for many agents — ${agent.name} searches the ones attached with its own`}
      search={bases && bases.length > 6 ? <SearchField value={q} onChange={setQ} placeholder="Find a knowledge base…" label="Find a knowledge base" /> : undefined}
      footer={(
        <div className="flex flex-col-reverse gap-2 wide:flex-row wide:items-center">
          <span className="text-xs text-zinc-500 wide:mr-auto">
            {searched ? `${agent.name} searches ${plural(searched, 'knowledge base')} — at most ${most}` : 'Make one in Library → Knowledge bases'}
            {leftOut.length > 0 && ` · not searched: ${leftOut.join(', ')}`}
          </span>
          <button onClick={onBack} className={PRIMARY}><Check className="h-4 w-4" /> Done</button>
        </div>
      )}>
      {err && <p role="alert" className="mb-3 rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{err}</p>}
      {offer && (
        <div className="mb-3">
          <SuggestOffer kbName={offer.name} agentName={agent.name} suggestions={offer.suggestions}
            onReview={() => { setReview(offer); setOffer(null) }} onDismiss={() => setOffer(null)} />
        </div>
      )}
      {groupOffer && (
        <div className="mb-3">
          <GroupSuggestOffer agentName={agent.name} bases={groupOffer.bases}
            onReview={(b) => setReview(b)} onDismiss={() => setGroupOffer(null)} />
        </div>
      )}
      {review && <KbSuggestionsDialog kb={review} agent={agent} onClose={() => setReview(null)} />}
      {groups.length > 0 && !q.trim() && (
        <>
          <p className="fd-section-label mb-2 flex items-center gap-1.5"><Layers className="h-3.5 w-3.5" /> Groups</p>
          <ul className="mb-5 grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {groups.map((g) => {
              const attached = onGroups.has(g.id)
              return (
                <li key={g.id}>
                  <button onClick={() => void toggleGroup(g)} disabled={!!busy} aria-pressed={attached}
                    className={`group flex h-full w-full gap-3 rounded-2xl border p-3.5 text-left transition-all disabled:opacity-60 ${attached
                      ? 'border-violet-500/60 bg-violet-500/[0.07] shadow-sm' : 'border-[var(--fd-line)] bg-[var(--fd-surface-raised)] hover:-translate-y-0.5 hover:border-violet-500/40 hover:shadow-md'}`}>
                    <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${attached
                      ? 'bg-violet-600 text-white' : 'bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)]'}`}>
                      {busy === g.id ? <Loader2 className="h-[18px] w-[18px] animate-spin" /> : attached ? <Check className="h-[18px] w-[18px]" /> : <Layers className="h-[18px] w-[18px]" />}
                    </span>
                    <span className="flex min-w-0 flex-1 flex-col">
                      <span className="truncate text-sm font-medium text-zinc-100">{g.name}</span>
                      <span className="truncate text-[11px] text-zinc-500">
                        {[g.access === 'view' ? `${g.owner_name || 'Shared'}'s` : '',
                          groupReached(g).length ? groupReached(g).map((b) => b.name).join(', ') : 'Nothing in it yet'].filter(Boolean).join(' · ')}
                      </span>
                      <span className={`mt-1.5 text-[11px] font-medium ${attached ? 'text-violet-700 dark:text-violet-300' : 'text-zinc-500'}`}>
                        {attached ? 'Attached — click to detach' : `${plural(groupReached(g).length, 'knowledge base')} · click to attach`}
                      </span>
                    </span>
                  </button>
                </li>
              )
            })}
          </ul>
          {shown.length > 0 && <p className="fd-section-label mb-2 flex items-center gap-1.5"><BookMarked className="h-3.5 w-3.5" /> Knowledge bases</p>}
        </>
      )}
      {!err && bases === null && <Waiting />}
      {bases && bases.length === 0 && (
        <div className="flex flex-col items-center py-16 text-center">
          <span className="fd-empty-mark"><BookMarked className="h-6 w-6" /></span>
          <p className="fd-empty-title mt-4 text-base">No knowledge bases yet</p>
          <p className="fd-empty-text mt-1 max-w-sm text-xs leading-relaxed">
            A knowledge base keeps documents read once — a data room, your policies — for every agent you attach it to.
            Make one in Library → Knowledge bases.
          </p>
        </div>
      )}
      {shown.length > 0 && (
        <ul className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
          {shown.map((b) => {
            const attached = on.has(b.id)
            return (
              <li key={b.id}>
                <button onClick={() => void toggle(b)} disabled={!!busy} aria-pressed={attached}
                  className={`group flex h-full w-full gap-3 rounded-2xl border p-3.5 text-left transition-all disabled:opacity-60 ${attached
                    ? 'border-violet-500/60 bg-violet-500/[0.07] shadow-sm' : 'border-[var(--fd-line)] bg-[var(--fd-surface-raised)] hover:-translate-y-0.5 hover:border-violet-500/40 hover:shadow-md'}`}>
                  <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${attached
                    ? 'bg-violet-600 text-white' : 'bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)]'}`}>
                    {busy === b.id ? <Loader2 className="h-[18px] w-[18px] animate-spin" /> : attached ? <Check className="h-[18px] w-[18px]" /> : <BookMarked className="h-[18px] w-[18px]" />}
                  </span>
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="truncate text-sm font-medium text-zinc-100">{b.name}</span>
                    <span className="truncate text-[11px] text-zinc-500">
                      {[b.access && b.access !== 'owner' ? `${b.owner_name || 'Shared'}'s` : '', plural(b.docs, 'document'),
                        b.facts ? plural(b.facts, 'fact') : '', b.bytes ? fmtBytes(b.bytes) : '', `updated ${ago(b.updated)}`].filter(Boolean).join(' · ')}
                    </span>
                    <span className={`mt-1.5 text-[11px] font-medium ${attached ? 'text-violet-700 dark:text-violet-300' : 'text-zinc-500'}`}>
                      {attached ? 'Attached — click to detach'
                        : via.has(b.id) ? `Searched through ${via.get(b.id)!.map((n) => `“${n}”`).join(', ')} · click to attach it too`
                          : b.users ? `Used by ${plural(b.users, 'agent')} · click to attach` : 'Click to attach'}
                    </span>
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </PickerShell>
  )
}
