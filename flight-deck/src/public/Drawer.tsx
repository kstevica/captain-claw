// The side panel: the visitor's agents, three conversations, their memory,
// their scheduled tasks, notifications on this device, today's allowance, their files and tables,
// their own accounts on the systems the agent uses (when the owner chose that), Captain for Chrome,
// their own AI assistant (MCP, when the owner lets agents in), their name, the page's look, and signing out.

import { useEffect, useRef, useState, type ReactNode } from 'react'
import {
  Bell, Bot, Brain, Check, ChevronRight, Clock, Copy, Download, ExternalLink, FileText, Flag, Image as ImageIcon, KeyRound, LogOut, MessageCircleQuestion, Monitor, Moon, Pause, Pencil, Play,
  Plus, RotateCw, Send, Sun, Table2, Trash2, UserX, Video, X,
} from 'lucide-react'
import { AccountsSection } from './accounts'
import { AppsList, useApps } from './apps'
import { AgentList } from './Agents'
import { BrowserSection } from './browsers'
import { EMBED, SLUG, deleteFile, PREVIEW, PREVIEW_MESSAGE, telegramLink, timeZone, type Theme, type VisitorFile, type VisitorNote, type VisitorTask } from './api'
import { downloadFile, fileKind, openFile } from './fileActions'
import { FileShareButton } from './files'
import { setThemeChoice, themeChoice, useLook } from './look'
import { compact, level, meters, spentLine } from './quota'
import {
  LANES, deleteMyData, deleteTask, editNote, flash, forgetAllNotes, forgetDevice, forgetNote, freshToken, loadFiles, loadNotes, loadTables,
  loadTasks, newChat, notifyOff, notifyOn, notifyState, pauseTask, rememberNote, renameMe, reportAgent, resumeTask, runTask, setCheckins, switchLane,
  useStore, type Lane,
} from './store'
import type { NotifyState } from './notify'
import { SHARE } from './share'
import { openTable, tableTitle } from './tableActions'
import { formatBytes, resetsWhen, toMs, uploadName, watcher } from './text'
import { Avatar, GhostButton, PrimaryButton, Spinner } from './ui'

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

const NOTE_MAX = 280

function NoteRow({ n }: { n: VisitorNote }) {
  const [editing, setEditing] = useState(false)
  const [value, setValue] = useState(n.text)
  const [confirm, setConfirm] = useState(false)
  const [busy, setBusy] = useState(false)
  const save = async () => {
    const clean = value.trim()
    if (!clean || clean === n.text) { setEditing(false); return }
    setBusy(true)
    try {
      await editNote(n.id, clean)
      setEditing(false)
    } catch (e) {
      flash((e as Error).message || 'Couldn’t save that.')
    } finally {
      setBusy(false)
    }
  }
  const remove = async () => {
    if (!confirm) { setConfirm(true); setTimeout(() => setConfirm(false), 3000); return }
    setBusy(true)
    try {
      await forgetNote(n.id)
    } catch (e) {
      flash((e as Error).message || 'Couldn’t forget that.')
      setBusy(false)
    }
  }
  if (editing) {
    return (
      <li className="rounded-2xl bg-pub-raised p-2">
        <form onSubmit={(e) => { e.preventDefault(); void save() }}>
          <textarea autoFocus value={value} maxLength={NOTE_MAX} rows={2} aria-label="Change this note"
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') { e.stopPropagation(); setEditing(false) }
              if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void save() }
            }}
            className="block w-full resize-none rounded-xl bg-pub-surface px-3 py-2 text-[13px] leading-snug text-pub-ink outline-none ring-1 ring-pub-line focus:ring-2 focus:ring-pub-accent" />
          <div className="mt-1.5 flex justify-end gap-1">
            <button type="button" onClick={() => setEditing(false)}
              className="rounded-full px-3 py-1 text-xs font-semibold text-pub-soft hover:bg-pub-hover">Cancel</button>
            <button type="submit" disabled={busy}
              className="inline-flex items-center gap-1 rounded-full bg-pub-accent px-3 py-1 text-xs font-semibold text-pub-accent-ink">
              {busy ? <Spinner size={12} /> : <Check size={13} />} Save
            </button>
          </div>
        </form>
      </li>
    )
  }
  return (
    <li className="group flex items-start gap-2 rounded-2xl px-2 py-1.5 hover:bg-pub-hover">
      <span className={`mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full ${n.agent ? 'bg-pub-accent' : 'bg-pub-faint'}`} aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <p className="text-[13px] leading-snug break-words text-pub-ink">{n.text}</p>
        <p className="mt-0.5 text-[11px] text-pub-faint">{n.by}{n.at ? ` · ${ago(toMs(n.at))}` : ''}</p>
      </div>
      <button type="button" onClick={() => { setValue(n.text); setEditing(true) }}
        className="pub-icon-btn h-7 w-7 shrink-0 text-pub-faint opacity-70 hover:bg-pub-raised hover:text-pub-ink group-hover:opacity-100"
        aria-label={`Change: ${n.text}`} title="Change">
        <Pencil size={13} />
      </button>
      <button type="button" onClick={() => void remove()} disabled={busy}
        className={`pub-icon-btn h-7 w-7 shrink-0 ${confirm ? 'bg-pub-danger/12 text-pub-danger' : 'text-pub-faint opacity-70 hover:bg-pub-raised hover:text-pub-ink group-hover:opacity-100'}`}
        aria-label={confirm ? `Confirm: forget ${n.text}` : `Forget: ${n.text}`} title={confirm ? 'Click again to forget' : 'Forget'}>
        {busy ? <Spinner size={12} /> : <Trash2 size={13} />}
      </button>
    </li>
  )
}

/** What every agent the visitor talks to here keeps in mind about them: what
 *  an agent remembered, and what they add themselves. */
function Memory() {
  const notes = useStore((s) => s.notes)
  const max = useStore((s) => s.notesMax)
  const [value, setValue] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirmAll, setConfirmAll] = useState(false)
  useEffect(() => { void loadNotes() }, [])
  const full = !!notes && notes.length >= max
  const add = async () => {
    const clean = value.trim()
    if (!clean) return
    setBusy(true)
    try {
      await rememberNote(clean)
      setValue('')
    } catch (e) {
      flash((e as Error).message || 'Couldn’t add that.')
    } finally {
      setBusy(false)
    }
  }
  const clearAll = async () => {
    if (!confirmAll) { setConfirmAll(true); setTimeout(() => setConfirmAll(false), 3000); return }
    setConfirmAll(false)
    try {
      await forgetAllNotes()
      flash('Your agents forgot all of it.')
    } catch (e) {
      flash((e as Error).message || 'Couldn’t do that.')
    }
  }
  return (
    <Section
      title="Memory"
      action={notes && notes.length > 0
        ? <span className="text-[11px] tabular-nums text-pub-faint">{notes.length} of {max}</span>
        : undefined}
    >
      <p className="mb-2.5 text-[12px] leading-snug text-pub-soft">
        What your agents here keep in mind about you, so you don’t have to say it again. Every agent you talk to on this site reads it; change or delete anything.
      </p>
      {!notes && <div className="space-y-2">{[0, 1].map((i) => <div key={i} className="pub-skeleton h-9" />)}</div>}
      {notes && !notes.length && (
        <div className="flex items-start gap-3 rounded-2xl bg-pub-raised px-3.5 py-3">
          <Brain size={16} className="mt-0.5 shrink-0 text-pub-accent-text" aria-hidden="true" />
          <p className="text-[13px] leading-snug text-pub-soft">
            Nothing yet. Agents note what’s worth keeping as you talk — how you like answers, what you’re working on. You can add things here too.
          </p>
        </div>
      )}
      {notes && notes.length > 0 && (
        <ul className="-mx-2 space-y-0.5">
          {notes.map((n) => <NoteRow key={`${n.id}:${n.text}`} n={n} />)}
        </ul>
      )}
      {notes && (
        <form className="mt-2.5 flex items-center gap-1.5" onSubmit={(e) => { e.preventDefault(); void add() }}>
          <input value={value} onChange={(e) => setValue(e.target.value)} maxLength={NOTE_MAX} disabled={full}
            placeholder={full ? 'Memory is full — forget something first' : 'Add something to remember…'}
            aria-label="Add something to remember"
            className="h-9 min-w-0 flex-1 rounded-xl bg-pub-raised px-3 text-[13px] text-pub-ink outline-none ring-1 ring-pub-line placeholder:text-pub-faint focus:ring-2 focus:ring-pub-accent disabled:opacity-60" />
          <button type="submit" disabled={busy || full || !value.trim()}
            className="pub-icon-btn h-9 w-9 bg-pub-accent text-pub-accent-ink disabled:opacity-40" aria-label="Remember this">
            {busy ? <Spinner size={14} /> : <Plus size={16} />}
          </button>
        </form>
      )}
      {notes && notes.length > 1 && (
        <button type="button" onClick={() => void clearAll()}
          className={`mt-2 rounded-full px-2 py-1 text-[11px] font-medium ${confirmAll ? 'bg-pub-danger/12 text-pub-danger' : 'text-pub-faint hover:text-pub-ink'}`}>
          {confirmAll ? 'Click again to forget everything' : 'Forget everything'}
        </button>
      )}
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
      {SHARE && (
        <FileShareButton rel={f.id} name={name}
          className="pub-icon-btn h-8 w-8 text-pub-faint hover:bg-pub-raised hover:text-pub-ink data-[ready]:bg-pub-accent data-[ready]:text-pub-accent-ink" />
      )}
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

// The apps the agent's owner made for visitors. Shown only when there are some.
function Apps({ onOpen }: { onOpen: () => void }) {
  const some = useApps((s) => !!s.apps?.length)
  if (!some) return null
  return (
    <Section title="Apps">
      <AppsList onOpen={onOpen} />
    </Section>
  )
}

/** The visitor's own code under their name, to keep: it brings them back on
 *  another device, or after they sign out. */
function MyCode({ code }: { code: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      flash(code)
    }
  }
  return (
    <div className="flex items-center gap-1.5" title="Your access code: keep it to come back on another device, or after you sign out">
      <KeyRound size={12} className="shrink-0 text-pub-accent-text" aria-hidden="true" />
      <span className="sr-only">Your access code</span>
      <code className="select-all truncate font-mono text-[13px] font-semibold tracking-[0.08em] text-pub-ink" data-testid="my-code">{code}</code>
      <button type="button" onClick={() => void copy()} aria-label="Copy your access code" title="Copy"
        className="pub-icon-btn h-7 w-7 shrink-0 text-pub-faint hover:bg-pub-hover hover:text-pub-ink">
        {copied ? <Check size={13} /> : <Copy size={13} />}
      </button>
      <span className="sr-only" aria-live="polite">{copied ? 'Copied' : ''}</span>
    </div>
  )
}

function You() {
  const name = useStore((s) => s.me?.name || '')
  const code = useStore((s) => s.me?.code || '')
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
            {code ? <MyCode code={code} /> : <div className="text-xs text-pub-faint">Signed in with an access code</div>}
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

// ── Scheduled tasks ──

/** A time to come, in the visitor's words: "today 08:00", "tomorrow 08:00",
 *  "Fri 12 Dec, 08:00". */
function soon(iso: string): string {
  const at = iso ? new Date(iso) : null
  if (!at || Number.isNaN(at.getTime())) return ''
  const hm = at.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  const day = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
  const diff = Math.round((day(at) - day(new Date())) / 86_400_000)
  if (diff === 0) return `today ${hm}`
  if (diff === 1) return `tomorrow ${hm}`
  return `${at.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' })}, ${hm}`
}

const OUTCOME_DOT: Record<string, string> = {
  ok: 'bg-pub-accent', failed: 'bg-pub-danger', skipped: 'bg-pub-warn', '': 'bg-pub-faint',
}

function TaskRow({ t, here }: { t: VisitorTask; here: string }) {
  const [busy, setBusy] = useState('')
  const [confirm, setConfirm] = useState(false)
  const act = async (what: 'pause' | 'resume' | 'run' | 'delete') => {
    if (what === 'delete' && !confirm) { setConfirm(true); setTimeout(() => setConfirm(false), 3000); return }
    setBusy(what)
    try {
      if (what === 'pause') await pauseTask(t.id)
      else if (what === 'resume') await resumeTask(t.id)
      else if (what === 'delete') await deleteTask(t.id)
      else {
        await runTask(t.id)
        flash('Done — the reply is in its conversation.')
      }
    } catch (e) {
      flash((e as Error).message || 'Couldn’t do that.')
    } finally {
      setBusy('')
    }
  }
  const lane = LANES.indexOf(t.lane as Lane)
  const where = [t.agent && t.agent !== here ? t.agent : '', lane >= 0 ? `Conversation ${lane + 1}` : '']
    .filter(Boolean).join(' · ')
  const tz = t.tz && t.tz !== timeZone() ? ` (${t.tz.split('/').pop()?.replace(/_/g, ' ')})` : ''
  const next = t.on ? soon(t.next) : ''
  const last = t.last ? ago(toMs(t.last)) : ''
  return (
    <li className={`group rounded-2xl px-2 py-2 hover:bg-pub-hover ${t.on ? '' : 'opacity-75'}`} data-testid="task-row">
      <div className="flex items-start gap-2">
        <Clock size={15} className={`mt-0.5 shrink-0 ${t.on ? 'text-pub-accent-text' : 'text-pub-faint'}`} aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <p className="truncate text-[13px] font-semibold text-pub-ink" title={t.prompt}>{t.name || 'Task'}</p>
          <p className="text-[12px] leading-snug text-pub-soft">
            {t.when}{tz}{t.on ? (next ? ` · next ${next}` : '') : ' · paused'}
          </p>
          {where && <p className="text-[11px] text-pub-faint">{where}</p>}
          {(last || t.note) && (
            <p className="mt-0.5 flex items-center gap-1.5 text-[11px] text-pub-faint">
              <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${OUTCOME_DOT[t.outcome] || 'bg-pub-faint'}`} aria-hidden="true" />
              <span className="min-w-0">{t.note || (t.outcome === 'ok' ? 'Ran' : 'Last run')}{last ? ` · ${last}` : ''}</span>
            </p>
          )}
        </div>
      </div>
      <div className="mt-1 flex justify-end gap-0.5 pl-6">
        {t.on ? (
          <button type="button" onClick={() => void act('pause')} disabled={!!busy}
            className="pub-icon-btn h-7 w-7 text-pub-faint hover:bg-pub-raised hover:text-pub-ink"
            aria-label={`Pause: ${t.name}`} title="Pause">
            {busy === 'pause' ? <Spinner size={12} /> : <Pause size={13} />}
          </button>
        ) : (
          <button type="button" onClick={() => void act('resume')} disabled={!!busy}
            className="pub-icon-btn h-7 w-7 text-pub-faint hover:bg-pub-raised hover:text-pub-ink"
            aria-label={`Resume: ${t.name}`} title="Resume">
            {busy === 'resume' ? <Spinner size={12} /> : <Play size={13} />}
          </button>
        )}
        <button type="button" onClick={() => void act('run')} disabled={!!busy}
          className="pub-icon-btn h-7 w-7 text-pub-faint hover:bg-pub-raised hover:text-pub-ink"
          aria-label={`Run now: ${t.name}`} title="Run now">
          {busy === 'run' ? <Spinner size={12} /> : <RotateCw size={13} />}
        </button>
        <button type="button" onClick={() => void act('delete')} disabled={!!busy}
          className={`pub-icon-btn h-7 w-7 ${confirm ? 'bg-pub-danger/12 text-pub-danger' : 'text-pub-faint hover:bg-pub-raised hover:text-pub-ink'}`}
          aria-label={confirm ? `Confirm: delete ${t.name}` : `Delete: ${t.name}`} title={confirm ? 'Click again to delete' : 'Delete'}>
          {busy === 'delete' ? <Spinner size={12} /> : <Trash2 size={13} />}
        </button>
      </div>
    </li>
  )
}

/** What the visitor asked their agents to do later or again: when each runs
 *  next, how the last run went; pause, run now or delete. */
function Scheduled() {
  const tasks = useStore((s) => s.tasks)
  const max = useStore((s) => s.tasksMax)
  const allowed = useStore((s) => s.tasksAllowed)
  const here = useStore((s) => s.page?.title || '')
  useEffect(() => { void loadTasks() }, [])
  if (tasks && !tasks.length && !allowed) return null
  return (
    <Section
      title="Scheduled"
      action={tasks && tasks.length > 0
        ? <span className="text-[11px] tabular-nums text-pub-faint">{tasks.length} of {max}</span>
        : undefined}
    >
      {!tasks && <div className="pub-skeleton h-9" />}
      {tasks && !tasks.length && (
        <div className="flex items-start gap-3 rounded-2xl bg-pub-raised px-3.5 py-3">
          <Clock size={16} className="mt-0.5 shrink-0 text-pub-accent-text" aria-hidden="true" />
          <p className="text-[13px] leading-snug text-pub-soft">
            Nothing scheduled. Ask in the chat — “every weekday at 8, give me…”, “remind me tomorrow at 9…” — and it runs then, here in the chat.
          </p>
        </div>
      )}
      {tasks && tasks.length > 0 && (
        <>
          <ul className="-mx-2 space-y-0.5">
            {tasks.map((t) => <TaskRow key={t.id} t={t} here={here} />)}
          </ul>
          <p className="mt-2 text-[11px] leading-snug text-pub-faint">
            {allowed
              ? 'Each run counts as one of your messages for the day. Ask in the chat to add or change one.'
              : 'Scheduled tasks are turned off on this page for now: these won’t run.'}
          </p>
        </>
      )}
    </Section>
  )
}

// ── Notifications ──

function Notifications() {
  const [state, setState] = useState<NotifyState | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => { void notifyState().then(setState) }, [])
  if (!state || state === 'unsupported') return null
  const on = state === 'on'
  const toggle = async () => {
    if (busy || state === 'blocked') return
    setBusy(true)
    try {
      const next = on ? await notifyOff() : await notifyOn()
      setState(next)
      if (next === 'on') flash('Notifications are on for this device.')
    } catch {
      flash(on ? 'Couldn’t turn notifications off. Try again.' : 'Couldn’t turn notifications on. Try again.')
      setState(await notifyState())
    } finally {
      setBusy(false)
    }
  }
  return (
    <Section title="Notifications">
      {state === 'install' ? (
        <div className="flex items-start gap-3 rounded-2xl bg-pub-raised px-3.5 py-3">
          <Bell size={16} className="mt-0.5 shrink-0 text-pub-accent-text" aria-hidden="true" />
          <p className="text-[13px] leading-snug text-pub-soft">
            To get notifications on iPhone or iPad, add this page to your Home Screen (Share, then “Add to Home Screen”) and open it from there.
          </p>
        </div>
      ) : (
        <>
          <div className="flex items-center gap-3 rounded-2xl bg-pub-raised px-3.5 py-3">
            <Bell size={16} className="shrink-0 text-pub-accent-text" aria-hidden="true" />
            <div className="min-w-0 flex-1">
              <p className="text-[13px] font-semibold text-pub-ink">Notify me on this device</p>
              <p className="text-[12px] leading-snug text-pub-soft">When a reply or a scheduled task comes in while you’re away from this page.</p>
            </div>
            {busy ? <Spinner /> : (
              <button type="button" role="switch" aria-checked={on} aria-label="Notify me on this device"
                disabled={state === 'blocked'} onClick={() => void toggle()}
                className={`relative h-6 w-10 shrink-0 rounded-full transition-colors disabled:opacity-50 ${on ? 'bg-pub-accent' : 'bg-pub-line'}`}>
                <span className={`absolute top-0.5 left-0.5 h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${on ? 'translate-x-4' : ''}`} />
              </button>
            )}
          </div>
          {state === 'blocked' && (
            <p className="mt-2 text-[11px] leading-snug text-pub-faint">
              Notifications are blocked for this page. Allow them in your browser’s settings for this site, then come back.
            </p>
          )}
        </>
      )}
    </Section>
  )
}

/** The agent may write to them first now and then (its owner turned
 *  check-ins on): their switch, kept with them for this page. */
function Checkins() {
  const offered = useStore((s) => !!s.page?.checkins)
  const on = useStore((s) => s.me?.checkins !== false)
  const title = useStore((s) => s.page?.title || 'The agent')
  const [busy, setBusy] = useState(false)
  if (!offered) return null
  const toggle = async () => {
    if (busy) return
    if (PREVIEW) { flash(PREVIEW_MESSAGE); return }
    setBusy(true)
    try {
      await setCheckins(!on)
    } catch {
      flash('Couldn’t change that. Try again.')
    } finally {
      setBusy(false)
    }
  }
  return (
    <Section title="Check-ins">
      <div className="flex items-center gap-3 rounded-2xl bg-pub-raised px-3.5 py-3">
        <MessageCircleQuestion size={16} className="shrink-0 text-pub-accent-text" aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <p className="text-[13px] font-semibold text-pub-ink">Let {title} write first</p>
          <p className="text-[12px] leading-snug text-pub-soft">Now and then, a quick question or something it looked into from your chats. Never at night.</p>
        </div>
        {busy ? <Spinner /> : (
          <button type="button" role="switch" aria-checked={on} aria-label="Check-ins" data-testid="checkins-switch"
            onClick={() => void toggle()}
            className={`relative h-6 w-10 shrink-0 rounded-full transition-colors ${on ? 'bg-pub-accent' : 'bg-pub-line'}`}>
            <span className={`absolute top-0.5 left-0.5 h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${on ? 'translate-x-4' : ''}`} />
          </button>
        )}
      </div>
    </Section>
  )
}

/** Their own AI assistant (Claude, ChatGPT…) can chat here for them over
 *  MCP, with their code: shown when the owner lets agents in. */
function Assistant() {
  const title = useStore((s) => s.page?.title || 'the agent')
  const path = useStore((s) => s.page?.mcp || '')
  if (!path) return null
  const url = `${window.location.origin}${path}`
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(url)
      flash('Address copied — add it to your assistant as a connector.')
    } catch {
      flash(url)
    }
  }
  return (
    <Section title="Your AI assistant">
      <p className="text-[13px] leading-relaxed text-pub-soft">
        Let Claude, ChatGPT or another assistant chat with {title} for you. Add this address as a custom
        connector (MCP server); it asks for your code. What it sends shows in your chats as your agent’s, and
        counts toward your allowance.
      </p>
      <div className="mt-3 flex items-center gap-2 rounded-2xl bg-pub-raised py-1.5 pr-1.5 pl-3.5">
        <Bot size={16} className="shrink-0 text-pub-accent-text" aria-hidden="true" />
        <code className="min-w-0 flex-1 truncate text-[12.5px] text-pub-ink" data-testid="mcp-address">{url}</code>
        <button type="button" onClick={() => void copy()} aria-label="Copy the address" title="Copy"
          className="pub-icon-btn h-8 w-8 shrink-0 text-pub-soft hover:bg-pub-hover hover:text-pub-ink">
          <Copy size={15} />
        </button>
      </div>
    </Section>
  )
}

/** Report this agent to the deck's admins (C6): what's wrong, and a copy of
 *  this conversation only if they tick the box. */
function ReportSheet({ onClose }: { onClose: () => void }) {
  const title = useStore((s) => s.page?.title || 'this agent')
  const deck = useStore((s) => s.page?.made_by?.deck || '')
  const hasChat = useStore((s) => s.messages.length > 0)
  const [reason, setReason] = useState('')
  const [withChat, setWithChat] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [sent, setSent] = useState<{ conversation: boolean } | null>(null)
  const admins = deck ? `the admins of ${deck}` : 'this site’s admins'

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) { e.preventDefault(); onClose() } }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, onClose])

  const send = async () => {
    setBusy(true); setError('')
    try {
      setSent(await reportAgent(reason, withChat && hasChat))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="pub-fade fixed inset-0 z-50 flex items-end justify-center bg-black/40 p-4 backdrop-blur-[2px] sm:items-center"
      role="dialog" aria-modal="true" aria-labelledby="report-title" data-testid="report-sheet">
      <div className="pub-rise w-full max-w-sm rounded-[28px] bg-pub-surface p-6 shadow-2xl">
        <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-pub-accent-soft text-pub-accent-text">
          {sent ? <Check size={22} aria-hidden="true" /> : <Flag size={22} aria-hidden="true" />}
        </span>
        {sent ? (
          <>
            <h2 id="report-title" className="mt-4 text-lg font-semibold text-pub-ink">Thanks, your report was sent</h2>
            <p className="mt-1.5 text-[14px] leading-relaxed text-pub-soft">
              {admins[0].toUpperCase() + admins.slice(1)} will look at it.
              {sent.conversation ? ' Your conversation went with it.' : ''}
            </p>
            <div className="mt-5 flex flex-col gap-2">
              <PrimaryButton onClick={onClose} autoFocus>Done</PrimaryButton>
            </div>
          </>
        ) : (
          <>
            <h2 id="report-title" className="mt-4 text-lg font-semibold text-pub-ink">Report {title}</h2>
            <p className="mt-1.5 text-[14px] leading-relaxed text-pub-soft">
              Tell {admins} what’s wrong. Your report goes to them, not to the agent’s owner.
            </p>
            <label htmlFor="report-reason" className="mt-4 block text-[13px] font-medium text-pub-ink">What’s wrong?</label>
            <textarea id="report-reason" value={reason} onChange={(e) => setReason(e.target.value)} rows={4} maxLength={2000} autoFocus
              placeholder="For example: it gave harmful advice, or it asked for my card number."
              className="mt-1.5 w-full resize-none rounded-2xl bg-pub-raised px-3.5 py-2.5 text-[14px] text-pub-ink outline-none ring-1 ring-pub-line placeholder:text-pub-faint focus:ring-pub-accent" />
            {hasChat && (
              <label className="mt-3 flex cursor-pointer items-start gap-2.5 text-[13px] leading-snug text-pub-ink">
                <input type="checkbox" checked={withChat} onChange={(e) => setWithChat(e.target.checked)}
                  className="mt-0.5 h-4 w-4 shrink-0 accent-[var(--pub-accent)]" />
                <span>
                  Include this conversation
                  <span className="block text-[12px] text-pub-soft">So they can see what happened. Without it, they get only what you write.</span>
                </span>
              </label>
            )}
            {error && <p role="alert" className="mt-3 text-[13px] text-pub-warn">{error}</p>}
            <div className="mt-5 flex flex-col gap-2">
              <PrimaryButton busy={busy} disabled={!reason.trim()} onClick={() => void send()}>Send report</PrimaryButton>
              <GhostButton disabled={busy} onClick={onClose}>Cancel</GhostButton>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

/** Delete my data (C7): what goes, on which agents, and that it can't be
 *  undone; then the code screen. */
function DeleteSheet({ onClose }: { onClose: () => void }) {
  const title = useStore((s) => s.page?.title || 'this agent')
  const others = useStore((s) => (s.me?.agents || []).filter((a) => !a.current).length)
  const madeBy = useStore((s) => s.page?.made_by)
  const deck = madeBy?.deck || ''
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) { e.preventDefault(); onClose() } }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, onClose])

  const go = async () => {
    setBusy(true); setError('')
    try {
      await deleteMyData()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong.')
      setBusy(false)
    }
  }

  const where = others ? `${title} and the ${others === 1 ? 'other agent' : `${others} other agents`} your code opens` : title
  return (
    <div className="pub-fade fixed inset-0 z-50 flex items-end justify-center bg-black/40 p-4 backdrop-blur-[2px] sm:items-center"
      role="alertdialog" aria-modal="true" aria-labelledby="delete-title" aria-describedby="delete-what" data-testid="delete-sheet">
      <div className="pub-rise w-full max-w-sm rounded-[28px] bg-pub-surface p-6 shadow-2xl">
        <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-pub-danger/15 text-pub-danger">
          <UserX size={22} aria-hidden="true" />
        </span>
        <h2 id="delete-title" className="mt-4 text-lg font-semibold text-pub-ink">Delete your data?</h2>
        <div id="delete-what" className="mt-1.5 space-y-2 text-[14px] leading-relaxed text-pub-soft">
          <p>
            Your conversations, files, tables, memory notes and scheduled tasks with {where} are deleted, and your code
            stops working. {watcher(madeBy)} won’t see them anymore.
          </p>
          <p className="font-medium text-pub-ink">This can’t be undone.</p>
          <p className="text-[12.5px]">
            If you reported this agent, {deck ? `the admins of ${deck}` : 'the admins'} keep what you wrote, but not your
            conversation.
          </p>
        </div>
        {error && <p role="alert" className="mt-3 text-[13px] text-pub-warn">{error}</p>}
        <div className="mt-5 flex flex-col gap-2">
          <PrimaryButton busy={busy} onClick={() => void go()} data-testid="delete-confirm"
            className="!bg-pub-danger !text-pub-danger-ink !shadow-none">
            Delete my data
          </PrimaryButton>
          <GhostButton disabled={busy} onClick={onClose} autoFocus>Cancel</GhostButton>
        </div>
      </div>
    </div>
  )
}

/** In a bubble on another website: the same chat on its own page, with
 *  what a frame can't do there (notifications, apps, account sign-ins). The
 *  visitor's code goes in the link, so the page signs them in. */
function FullPage() {
  const code = useStore((s) => s.me?.code || '')
  const href = `/a/${encodeURIComponent(SLUG)}${code ? `#c=${encodeURIComponent(code)}` : ''}`
  return (
    <a href={href} target="_blank" rel="noopener"
      className="flex w-full items-center gap-2.5 rounded-2xl px-3 py-2.5 text-sm font-medium text-pub-soft hover:bg-pub-hover hover:text-pub-ink">
      <ExternalLink size={16} aria-hidden="true" /> Open in a full page
    </a>
  )
}

/** The page's own Telegram bot: the same visitor, the same conversation, in
 *  Telegram. Its one-time link is fetched ahead (a tab opened after a wait is
 *  a blocked popup on phones) and again after each use or ten minutes. */
function ContinueInTelegram() {
  const bot = useStore((s) => s.page?.telegram || '')
  const linked = useStore((s) => !!s.me?.telegram)
  const [link, setLink] = useState('')
  const [round, setRound] = useState(0)
  useEffect(() => {
    if (!bot || linked || PREVIEW) return
    let gone = false
    setLink('')
    freshToken().then(telegramLink).then((r) => { if (!gone) setLink(r.link) }).catch(() => { /* no button then */ })
    const renew = window.setTimeout(() => setRound((n) => n + 1), 10 * 60 * 1000)
    return () => { gone = true; window.clearTimeout(renew) }
  }, [bot, linked, round])
  if (!bot) return null
  const href = linked ? `https://t.me/${encodeURIComponent(bot)}` : link
  return (
    <a href={href || undefined} target="_blank" rel="noopener noreferrer" aria-disabled={!href && !PREVIEW}
      data-testid="continue-telegram"
      onClick={(e) => {
        if (PREVIEW) { e.preventDefault(); flash(PREVIEW_MESSAGE); return }
        if (!href) { e.preventDefault(); return }
        if (!linked) window.setTimeout(() => setRound((n) => n + 1), 1000)   // that one is used now
      }}
      className={`flex w-full items-center gap-2.5 rounded-2xl px-3 py-2.5 text-sm font-medium text-pub-soft hover:bg-pub-hover hover:text-pub-ink ${href || PREVIEW ? '' : 'pointer-events-none opacity-50'}`}>
      <Send size={16} aria-hidden="true" /> {linked ? 'Open in Telegram' : 'Continue in Telegram'}
    </a>
  )
}

export function Drawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const title = useStore((s) => s.page?.title || 'Agent')
  const madeBy = useStore((s) => s.page?.made_by)
  // The owner's own note under the chat folds away after a while; it stays here.
  const disclaimer = useStore((s) => s.page?.disclaimer || '')
  const panel = useRef<HTMLDivElement | null>(null)
  const [reporting, setReporting] = useState(false)
  const [deleting, setDeleting] = useState(false)
  // A sheet over the menu (report, delete): read by Escape, so opening one
  // doesn't re-run the effect below and take the focus from the sheet.
  const sheet = useRef(false)
  useEffect(() => { sheet.current = reporting || deleting }, [reporting, deleting])

  useEffect(() => {
    if (!open) return
    const prev = document.activeElement as HTMLElement | null
    panel.current?.focus()
    // Escape closes the report or delete sheet first, not the menu under it.
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !sheet.current) { e.preventDefault(); onClose() } }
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
          {!EMBED && <Apps onOpen={onClose} />}
          <Memory />
          <Scheduled />
          {!EMBED && <Notifications />}
          <Checkins />
          <Allowance />
          <Files />
          <Tables onOpen={onClose} />
          {!EMBED && <AccountsSection />}
          {!EMBED && <BrowserSection />}
          <Assistant />
          <Appearance />
        </div>
        <div className="mt-auto border-t border-pub-line px-5 pt-3 pb-[max(1rem,env(safe-area-inset-bottom))]">
          {EMBED && <FullPage />}
          <ContinueInTelegram />
          <button type="button" onClick={() => (PREVIEW ? flash(PREVIEW_MESSAGE) : setReporting(true))}
            className="flex w-full items-center gap-2.5 rounded-2xl px-3 py-2.5 text-sm font-medium text-pub-soft hover:bg-pub-hover hover:text-pub-ink">
            <Flag size={16} aria-hidden="true" /> Report this agent
          </button>
          <button type="button" onClick={() => void forgetDevice()}
            className="flex w-full items-center gap-2.5 rounded-2xl px-3 py-2.5 text-sm font-medium text-pub-soft hover:bg-pub-hover hover:text-pub-ink">
            <LogOut size={16} aria-hidden="true" /> Sign out on this device
          </button>
          <button type="button" onClick={() => (PREVIEW ? flash(PREVIEW_MESSAGE) : setDeleting(true))} data-testid="delete-my-data"
            className="flex w-full items-center gap-2.5 rounded-2xl px-3 py-2.5 text-sm font-medium text-pub-danger hover:bg-pub-danger/10">
            <Trash2 size={16} aria-hidden="true" /> Delete my data
          </button>
          <p className="mt-2 px-3 text-[11px] leading-relaxed text-pub-faint">
            {watcher(madeBy)} can see your conversations.{disclaimer && <> {disclaimer}</>}
          </p>
        </div>
      </div>
      {reporting && <ReportSheet onClose={() => { setReporting(false); panel.current?.focus() }} />}
      {deleting && <DeleteSheet onClose={() => { setDeleting(false); panel.current?.focus() }} />}
    </div>
  )
}
