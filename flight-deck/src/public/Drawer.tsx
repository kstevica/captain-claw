// The side panel: the visitor's three conversations, today's allowance,
// their files and tables, Captain for Chrome, their name, the page's look,
// and signing out.

import { useEffect, useRef, useState, type ReactNode } from 'react'
import {
  Check, ChevronRight, Download, FileText, Image as ImageIcon, LogOut, Monitor, Moon, Pencil, Plus, Sun, Table2, Trash2,
  Video, X,
} from 'lucide-react'
import { AgentList } from './Agents'
import { BrowserSection } from './browsers'
import { deleteFile, type Theme, type VisitorFile } from './api'
import { downloadFile, fileKind, openFile } from './fileActions'
import { setThemeChoice, themeChoice, useLook } from './look'
import { compact, level, meters, spentLine } from './quota'
import {
  LANES, flash, forgetDevice, freshToken, loadFiles, loadTables, newChat, renameMe, switchLane, useStore, type Lane,
} from './store'
import { openTable, tableTitle } from './tableActions'
import { formatBytes, resetsWhen, toMs, uploadName } from './text'
import { Avatar, Spinner } from './ui'

function ago(at: number): string {
  if (!at) return ''
  const s = Math.max(0, (Date.now() - at) / 1000)
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  const d = Math.floor(s / 86400)
  return d === 1 ? 'yesterday' : `${d} days ago`
}

function Section({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) {
  return (
    <section className="px-5 py-4">
      <div className="mb-2.5 flex items-center justify-between">
        <h2 className="text-xs font-semibold uppercase tracking-[0.08em] text-pub-faint">{title}</h2>
        {action}
      </div>
      {children}
    </section>
  )
}

function Conversations({ onPick }: { onPick: () => void }) {
  const lane = useStore((s) => s.lane)
  const lanes = useStore((s) => s.lanes)
  const busy = useStore((s) => s.busy)
  return (
    <Section
      title="Conversations"
      action={
        <button type="button" onClick={() => { newChat(); onPick() }}
          className="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold text-pub-accent-text hover:bg-pub-accent-soft">
          <Plus size={14} aria-hidden="true" /> New chat
        </button>
      }
    >
      <div className="space-y-1.5">
        {LANES.map((l: Lane, i) => {
          const info = lanes[l]
          const active = l === lane
          return (
            <button
              key={l}
              type="button"
              onClick={() => { if (!active) { switchLane(l); onPick() } }}
              disabled={busy && !active}
              aria-current={active || undefined}
              className={`w-full rounded-2xl px-3.5 py-2.5 text-left transition ${active ? 'bg-pub-accent-soft ring-1 ring-pub-accent/30' : 'hover:bg-pub-hover disabled:opacity-50'}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className={`text-sm font-semibold ${active ? 'text-pub-accent-text' : 'text-pub-ink'}`}>Conversation {i + 1}</span>
                <span className="shrink-0 text-[11px] text-pub-faint">{ago(info.at)}</span>
              </div>
              <div className="mt-0.5 truncate text-[13px] text-pub-soft">
                {info.preview || <span className="text-pub-faint">{active ? 'Nothing yet' : 'Empty — start something new'}</span>}
              </div>
            </button>
          )
        })}
      </div>
    </Section>
  )
}

function Allowance() {
  const quota = useStore((s) => s.quota)
  const ms = meters(quota)
  if (!quota || !ms.length) return null
  const lvl = level(quota)
  const spent = spentLine(quota)
  return (
    <Section title="Today’s allowance">
      <div className="space-y-3">
        {ms.map((m) => {
          const full = lvl === 'spent' || m.fraction >= 1
          const warn = !full && m.fraction >= 0.8
          return (
            <div key={m.key}>
              <div className="mb-1.5 flex items-baseline justify-between text-[13px]">
                <span className="text-pub-ink">{m.label}</span>
                <span className={`tabular-nums ${full ? 'text-pub-danger' : warn ? 'text-pub-warn' : 'text-pub-soft'}`}>
                  {compact(m.used)} of {compact(m.limit)}
                </span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-pub-raised" role="progressbar"
                aria-label={m.label} aria-valuemin={0} aria-valuemax={m.limit} aria-valuenow={m.used}>
                <div className={`h-full rounded-full transition-[width] duration-500 ${full ? 'bg-pub-danger' : warn ? 'bg-pub-warn' : 'bg-pub-accent'}`}
                  style={{ width: `${Math.max(2, m.fraction * 100)}%` }} />
              </div>
            </div>
          )
        })}
        <p className={`text-xs ${spent ? 'text-pub-warn' : 'text-pub-faint'}`}>
          {spent || `Resets ${resetsWhen(quota.resets_at)}.`}
        </p>
      </div>
    </Section>
  )
}

function FileIcon({ name }: { name: string }) {
  const kind = fileKind(name)
  const Icon = kind === 'image' ? ImageIcon : kind === 'video' ? Video : FileText
  return (
    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-pub-raised text-pub-accent-text">
      <Icon size={17} aria-hidden="true" />
    </span>
  )
}

function FileRow({ f }: { f: VisitorFile }) {
  const [confirm, setConfirm] = useState(false)
  const [working, setWorking] = useState(false)
  const name = uploadName(f.filename || f.id)
  const remove = async () => {
    if (!confirm) { setConfirm(true); setTimeout(() => setConfirm(false), 3000); return }
    setWorking(true)
    try {
      await deleteFile(await freshToken(), f.id)
      await loadFiles()
    } catch (e) {
      flash((e as Error).message || 'Couldn’t delete that file.')
      setWorking(false)
    }
  }
  return (
    <li className="group flex items-center gap-3 rounded-2xl px-2 py-1.5 hover:bg-pub-hover">
      <FileIcon name={f.filename || f.id} />
      <button type="button" onClick={() => void openFile(f.id, name)} className="min-w-0 flex-1 text-left">
        <div className="truncate text-[13px] font-medium text-pub-ink">{name}</div>
        <div className="text-[11px] text-pub-faint">{formatBytes(f.size)}{f.modified ? ` · ${ago(toMs(f.modified))}` : ''}</div>
      </button>
      <button type="button" onClick={() => void downloadFile(f.id, name)}
        className="pub-icon-btn h-8 w-8 text-pub-faint hover:bg-pub-raised hover:text-pub-ink" aria-label={`Download ${name}`}>
        <Download size={15} />
      </button>
      {f.can_delete && (
        <button type="button" onClick={() => void remove()} disabled={working}
          className={`pub-icon-btn h-8 w-8 ${confirm ? 'bg-pub-danger/12 text-pub-danger' : 'text-pub-faint hover:bg-pub-raised hover:text-pub-ink'}`}
          aria-label={confirm ? `Confirm: delete ${name}` : `Delete ${name}`} title={confirm ? 'Click again to delete' : 'Delete'}>
          {working ? <Spinner size={14} /> : <Trash2 size={15} />}
        </button>
      )}
    </li>
  )
}

function Files() {
  const on = useStore((s) => !!s.page?.files)
  const files = useStore((s) => s.files)
  useEffect(() => { if (on) void loadFiles() }, [on])
  if (!on) return null
  return (
    <Section title="Your files">
      {!files && <div className="space-y-2">{[0, 1].map((i) => <div key={i} className="pub-skeleton h-10" />)}</div>}
      {files && !files.files.length && (
        <p className="rounded-2xl bg-pub-raised px-4 py-3 text-[13px] text-pub-soft">
          Files you send, and files the agent makes for you, show up here.
        </p>
      )}
      {files && files.files.length > 0 && (
        <ul className="-mx-2 space-y-0.5">
          {files.files.map((f) => <FileRow key={f.id} f={f} />)}
        </ul>
      )}
    </Section>
  )
}

// The visitor's own tables in the agent's datastore (read-only: the agent
// keeps them in the chat). Shown only once there is one.
function Tables({ onOpen }: { onOpen: () => void }) {
  const on = useStore((s) => !!s.page?.files)
  const tables = useStore((s) => s.tables)
  useEffect(() => { if (on) void loadTables() }, [on])
  if (!on || !tables?.length) return null
  return (
    <Section title="Your tables">
      <ul className="-mx-2 space-y-0.5">
        {tables.map((t) => {
          const rows = Number(t.row_count) || 0
          const at = toMs(t.updated_at || t.created_at || '')
          return (
            <li key={t.name}>
              <button type="button" onClick={() => { onOpen(); void openTable(t.name) }} title={t.name}
                className="flex w-full items-center gap-3 rounded-2xl px-2 py-1.5 text-left hover:bg-pub-hover">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-pub-raised text-pub-accent-text">
                  <Table2 size={17} aria-hidden="true" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-[13px] font-medium text-pub-ink">{tableTitle(t.name)}</span>
                  <span className="block text-[11px] text-pub-faint">
                    {rows.toLocaleString()} {rows === 1 ? 'row' : 'rows'}{at ? ` · ${ago(at)}` : ''}
                  </span>
                </span>
                <ChevronRight size={16} className="text-pub-faint" aria-hidden="true" />
              </button>
            </li>
          )
        })}
      </ul>
    </Section>
  )
}

function You() {
  const name = useStore((s) => s.me?.name || '')
  const [editing, setEditing] = useState(false)
  const [value, setValue] = useState(name)
  const [busy, setBusy] = useState(false)
  const save = async () => {
    const clean = value.trim()
    if (!clean || clean === name) { setEditing(false); return }
    setBusy(true)
    try {
      await renameMe(clean)
      setEditing(false)
    } catch (e) {
      flash((e as Error).message || 'Couldn’t save that.')
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="flex items-center gap-3 px-5 pt-1 pb-3">
      <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-pub-raised text-sm font-semibold text-pub-soft" aria-hidden="true">
        {(name || '?').slice(0, 1).toUpperCase()}
      </span>
      {editing ? (
        <form className="flex min-w-0 flex-1 items-center gap-1.5" onSubmit={(e) => { e.preventDefault(); void save() }}>
          <input autoFocus value={value} onChange={(e) => setValue(e.target.value)} maxLength={60} aria-label="Your name"
            onKeyDown={(e) => { if (e.key === 'Escape') { e.stopPropagation(); setEditing(false) } }}
            className="h-9 min-w-0 flex-1 rounded-xl bg-pub-raised px-3 text-sm text-pub-ink outline-none ring-1 ring-pub-line focus:ring-2 focus:ring-pub-accent" />
          <button type="submit" disabled={busy} className="pub-icon-btn h-9 w-9 bg-pub-accent text-pub-accent-ink" aria-label="Save name">
            {busy ? <Spinner size={14} /> : <Check size={16} />}
          </button>
        </form>
      ) : (
        <>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[15px] font-semibold text-pub-ink">{name}</div>
            <div className="text-xs text-pub-faint">Signed in with an access code</div>
          </div>
          <button type="button" onClick={() => { setValue(name); setEditing(true) }}
            className="pub-icon-btn h-9 w-9 text-pub-faint hover:bg-pub-hover hover:text-pub-ink" aria-label="Change your name" title="Change your name">
            <Pencil size={15} />
          </button>
        </>
      )}
    </div>
  )
}

const THEMES: { value: Theme; label: string; icon: typeof Sun }[] = [
  { value: 'auto', label: 'Auto', icon: Monitor },
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'dark', label: 'Dark', icon: Moon },
]

function Appearance() {
  useLook((s) => s.choice ?? s.owner)
  const current = themeChoice()
  return (
    <Section title="Appearance">
      <div className="grid grid-cols-3 gap-1 rounded-2xl bg-pub-raised p-1" role="radiogroup" aria-label="Theme">
        {THEMES.map(({ value, label, icon: Icon }) => (
          <button key={value} type="button" role="radio" aria-checked={current === value} onClick={() => setThemeChoice(value)}
            className={`flex items-center justify-center gap-1.5 rounded-xl py-2 text-[13px] font-medium transition ${current === value ? 'bg-pub-surface text-pub-ink shadow-sm' : 'text-pub-soft hover:text-pub-ink'}`}>
            <Icon size={14} aria-hidden="true" /> {label}
          </button>
        ))}
      </div>
    </Section>
  )
}

export function Drawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const title = useStore((s) => s.page?.title || 'Assistant')
  const panel = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!open) return
    const prev = document.activeElement as HTMLElement | null
    panel.current?.focus()
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); onClose() } }
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('keydown', onKey); prev?.focus?.() }
  }, [open, onClose])

  if (!open) return null
  return (
    <div className="fixed inset-0 z-40 flex justify-end" role="dialog" aria-modal="true" aria-label="Menu">
      <div className="pub-fade absolute inset-0 bg-black/30 backdrop-blur-[2px]" onClick={onClose} />
      <div ref={panel} tabIndex={-1}
        className="pub-sheet pub-scroll relative flex h-full w-[min(100vw,384px)] flex-col overflow-y-auto bg-pub-surface shadow-2xl outline-none sm:rounded-l-[28px]">
        <div className="sticky top-0 z-10 flex items-center gap-3 bg-pub-surface/90 px-5 pt-[max(1rem,env(safe-area-inset-top))] pb-3 backdrop-blur">
          <Avatar name={title} size={32} />
          <div className="min-w-0 flex-1 truncate text-[15px] font-semibold">{title}</div>
          <button type="button" onClick={onClose} className="pub-icon-btn text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="Close menu">
            <X size={20} />
          </button>
        </div>
        <You />
        <div className="divide-y divide-pub-line border-t border-pub-line">
          <AgentList onPick={onClose} />
          <Conversations onPick={onClose} />
          <Allowance />
          <Files />
          <Tables onOpen={onClose} />
          <BrowserSection />
          <Appearance />
        </div>
        <div className="mt-auto border-t border-pub-line px-5 pt-3 pb-[max(1rem,env(safe-area-inset-bottom))]">
          <button type="button" onClick={() => void forgetDevice()}
            className="flex w-full items-center gap-2.5 rounded-2xl px-3 py-2.5 text-sm font-medium text-pub-soft hover:bg-pub-hover hover:text-pub-ink">
            <LogOut size={16} aria-hidden="true" /> Sign out on this device
          </button>
          <p className="mt-2 px-3 text-[11px] leading-relaxed text-pub-faint">
            The agent’s owner can see your conversations.
          </p>
        </div>
      </div>
    </div>
  )
}
