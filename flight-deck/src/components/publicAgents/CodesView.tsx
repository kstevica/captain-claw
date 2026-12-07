// The Public side's code list: each code is one visitor. Copy a code or its
// link (the code in it), show it as a QR, see who used it and how much today;
// change, revoke, restore or delete it. Codes show masked until revealed, so a
// shared screen doesn't give them away.

import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Ban, Bot, Download, Eye, EyeOff, KeyRound, Link2, MessagesSquare, MoreHorizontal, Pencil, Plus, QrCode, RotateCcw, Search,
  Sparkles, Trash2, UserRound,
} from 'lucide-react'
import {
  deleteCode, downloadCodesCsv, pageUrl, updateCode, type PublicCode, type PublicState,
} from '../../services/publicAgents'
import { Button, inputCls, labelCls, Pill } from '../console/parts'
import { CopyButton, InnerDialog, Meter } from './bits'
import { CreateCodes } from './CreateCodes'
import { QrDialog } from './QrCode'
import { EXPIRY_CHOICES, compact, dateValue, expiryIso, seen, shortDate, tomorrowValue, type ExpiryChoice } from './when'

type Filter = 'all' | 'active' | 'off' | 'auto'

function masked(code: string): string {
  return code ? `${code.slice(0, 4)}-••••-••••` : '—'
}

function StatusPill({ c }: { c: PublicCode }) {
  if (c.status === 'revoked') return <Pill tone="zinc" icon={Ban}>Revoked</Pill>
  if (c.status === 'expired') return <Pill tone="amber">Expired</Pill>
  if (!c.last_seen_at) return <Pill tone="sky">Not used yet</Pill>
  return <Pill tone="emerald">Active</Pill>
}

/** ⋯ on a row: its own small menu. Escape and a click elsewhere close it,
 *  and the Share dialog stays open (data-share-layer). */
function RowMenu({ items }: { items: { icon: typeof Pencil; label: string; onClick: () => void; danger?: boolean }[] }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement | null>(null)
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopImmediatePropagation()
      setOpen(false)
    }
    const onDown = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false) }
    window.addEventListener('keydown', onKey, true)
    window.addEventListener('pointerdown', onDown)
    return () => { window.removeEventListener('keydown', onKey, true); window.removeEventListener('pointerdown', onDown) }
  }, [open])
  return (
    <div ref={box} className="relative" {...(open ? { 'data-share-layer': '' } : {})}>
      <button type="button" onClick={() => setOpen((v) => !v)} aria-haspopup="menu" aria-expanded={open} aria-label="More"
        className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
        <MoreHorizontal className="h-4 w-4" />
      </button>
      {open && (
        <div role="menu" className="absolute right-0 top-full z-20 mt-1 w-44 overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950 py-1 shadow-xl">
          {items.map((it) => (
            <button key={it.label} type="button" role="menuitem" onClick={() => { setOpen(false); it.onClick() }}
              className={`flex w-full items-center gap-2 px-3 py-2 text-left text-sm transition-colors ${it.danger
                ? 'text-red-600 hover:bg-red-500/10 dark:text-red-400' : 'text-zinc-300 hover:bg-zinc-800'}`}>
              <it.icon className="h-3.5 w-3.5" />{it.label}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

// Holds a compact icon button's place in a revoked or expired row, so its
// columns line up with the live codes above it.
function Gap() {
  return <span aria-hidden="true" className="hidden h-[26px] w-[26px] shrink-0 sm:block" />
}

function CodeRow({ c, st, onEdit, onQr, onToggle, onDelete, onConversations, busy }: {
  c: PublicCode
  st: PublicState
  onConversations?: () => void
  onEdit: () => void
  onQr: () => void
  onToggle: () => void
  onDelete: () => void
  busy: boolean
}) {
  const [shown, setShown] = useState(false)
  const off = c.status !== 'active'
  const others = c.agents.filter((a) => a.ref !== st.agent_ref)
  const link = pageUrl(c.link)
  return (
    <li className={`group flex flex-col gap-3 px-4 py-3 transition-colors hover:bg-zinc-900/40 sm:flex-row sm:items-center ${busy ? 'opacity-50' : ''}`}>
      <div className="min-w-0 flex-1">
        <div className="flex min-w-0 items-center gap-2">
          <span className={`truncate text-sm font-medium ${off ? 'text-zinc-500' : 'text-zinc-100'}`}>
            {c.label || (c.origin === 'auto' ? (c.kind === 'agent' ? 'New AI agent' : 'New visitor') : 'Code')}
          </span>
          <StatusPill c={c} />
          {c.kind === 'agent' && (
            <Pill tone="sky" icon={Bot} title="Made for software that connects over MCP">AI agent</Pill>
          )}
          {c.origin === 'auto' && (
            <Pill tone="violet" icon={Sparkles} title="The visitor got this code from the page: no one made it">Automatic</Pill>
          )}
        </div>
        <div className="mt-0.5 flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] text-zinc-500">
          {c.name && <span className="inline-flex items-center gap-1 text-zinc-400"><UserRound className="h-3 w-3" />{c.name}</span>}
          {c.last_seen_at && <span>Seen {seen(c.last_seen_at)}</span>}
          {c.expires_at && c.status !== 'expired' && <span>Expires {shortDate(c.expires_at)}</span>}
          {others.length > 0 && (
            <span title={c.agents.map((a) => a.title).join(', ')}>
              Also opens {others.map((a) => a.title).join(', ')}
            </span>
          )}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1 sm:w-[212px]">
        <span className={`min-w-0 flex-1 font-mono text-[13px] tracking-wide ${off ? 'text-zinc-600 line-through decoration-zinc-700' : 'text-zinc-200'}`}>
          {shown ? c.code : masked(c.code)}
        </span>
        <button type="button" onClick={() => setShown((v) => !v)} aria-label={shown ? 'Hide the code' : 'Show the code'}
          title={shown ? 'Hide' : 'Show'} className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
          {shown ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
        </button>
        {off ? <Gap /> : <CopyButton text={c.code} compact label="Copy code" />}
      </div>

      <div className="w-full shrink-0 sm:w-[92px]" title={c.messages_per_day ? `${c.messages_today} of ${c.messages_per_day} messages today` : `${c.messages_today} messages today`}>
        <div className="text-[11px] tabular-nums text-zinc-400">
          {c.messages_today}{c.messages_per_day ? <span className="text-zinc-600">/{c.messages_per_day}</span> : null}
          <span className="text-zinc-600"> today</span>
        </div>
        <Meter used={c.messages_today} limit={c.messages_per_day} className="mt-1" />
      </div>

      <div className="flex shrink-0 items-center justify-end gap-0.5">
        {onConversations && (
          <button type="button" onClick={onConversations} aria-label="Their conversations" title="Their conversations"
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <MessagesSquare className="h-3.5 w-3.5" />
          </button>
        )}
        {off ? <><Gap /><Gap /></> : (
          <>
            <CopyButton text={link} compact icon={Link2} label="Copy link with the code" />
            <button type="button" onClick={onQr} aria-label="QR code" title="QR code"
              className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
              <QrCode className="h-3.5 w-3.5" />
            </button>
          </>
        )}
        <RowMenu items={[
          { icon: Pencil, label: 'Edit…', onClick: onEdit },
          c.status === 'revoked'
            ? { icon: RotateCcw, label: 'Restore', onClick: onToggle }
            : { icon: Ban, label: 'Revoke', onClick: onToggle },
          { icon: Trash2, label: 'Delete…', onClick: onDelete, danger: true },
        ]} />
      </div>
    </li>
  )
}

function EditCode({ c, st, onClose, onSaved }: { c: PublicCode; st: PublicState; onClose: () => void; onSaved: () => void }) {
  const [label, setLabel] = useState(c.label)
  const [msgs, setMsgs] = useState(String(c.messages_per_day))
  const [toks, setToks] = useState(String(c.tokens_per_day))
  const [expiry, setExpiry] = useState<ExpiryChoice>(c.expires_at ? 'date' : 'never')
  const [date, setDate] = useState(dateValue(c.expires_at) || tomorrowValue())
  const [agents, setAgents] = useState<string[]>(c.agents.map((a) => a.ref))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const choices = [{ ref: st.agent_ref, title: st.public?.settings.title || st.name, slug: st.public?.slug || '' },
    ...st.others.map((o) => ({ ref: o.ref, title: o.title, slug: o.slug }))]

  const save = async () => {
    setBusy(true)
    setError('')
    try {
      const change: Parameters<typeof updateCode>[1] = {
        label: label.trim(), messages_per_day: Number(msgs) || 0, tokens_per_day: Number(toks) || 0, ref: st.agent_ref,
      }
      // Only a changed expiry is sent (an unchanged past one would be refused).
      const was = c.expires_at ? dateValue(c.expires_at) : ''
      const is = expiry === 'date' ? date : ''
      if (is !== was) change.expires_at = expiryIso(expiry, date)
      const sameAgents = agents.length === c.agents.length && agents.every((r) => c.agents.some((a) => a.ref === r))
      if (!sameAgents) change.agents = agents
      await updateCode(c.id, change)
      onSaved()
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t save')
    } finally {
      setBusy(false)
    }
  }

  return (
    <InnerDialog title={c.label || 'Code'} icon={Pencil} onClose={onClose} footer={(
      <>
        <Button variant="ghost" onClick={onClose}>Cancel</Button>
        <Button variant="primary" busy={busy} disabled={!agents.length || (expiry === 'date' && !date)} onClick={save}>Save</Button>
      </>
    )}>
      <div className="space-y-4">
        <div>
          <label htmlFor="ec-label" className={labelCls}>Label</label>
          <input id="ec-label" className={inputCls} value={label} maxLength={80} onChange={(e) => setLabel(e.target.value)} />
          {c.name && <p className="mt-1 text-[11px] text-zinc-500">The visitor calls themselves {c.name}.</p>}
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label htmlFor="ec-msgs" className={labelCls}>Messages a day</label>
            <input id="ec-msgs" className={inputCls} inputMode="numeric" value={msgs}
              onChange={(e) => setMsgs(e.target.value.replace(/[^\d]/g, '').slice(0, 10))} />
          </div>
          <div>
            <label htmlFor="ec-toks" className={labelCls}>Tokens a day</label>
            <input id="ec-toks" className={inputCls} inputMode="numeric" value={toks}
              onChange={(e) => setToks(e.target.value.replace(/[^\d]/g, '').slice(0, 10))} />
          </div>
        </div>
        <p className="-mt-2 text-[11px] text-zinc-500">0 for no limit. Today so far: {c.messages_today} messages, {compact(c.tokens_today)} tokens.</p>
        <div>
          <span className={labelCls}>Expires</span>
          <div className="flex flex-wrap items-center gap-1.5">
            {EXPIRY_CHOICES.filter((x) => x.value === 'never' || x.value === 'date').map((x) => (
              <button key={x.value} type="button" onClick={() => setExpiry(x.value)} aria-pressed={expiry === x.value}
                className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${expiry === x.value
                  ? 'border-violet-500/50 bg-violet-500/15 text-violet-700 dark:text-violet-200'
                  : 'border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200'}`}>{x.label}</button>
            ))}
            {expiry === 'date' && (
              <input type="date" aria-label="Expiry date" value={date} min={tomorrowValue()} onChange={(e) => setDate(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-violet-500/60 focus:outline-none dark:[color-scheme:dark]" />
            )}
          </div>
        </div>
        {choices.length > 1 && (
          <div>
            <span className={labelCls}>Opens</span>
            <div className="space-y-1.5">
              {choices.map((o) => {
                const on = agents.includes(o.ref)
                return (
                  <label key={o.ref} className={`flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2 transition-colors ${on
                    ? 'border-violet-500/50 bg-violet-500/10' : 'border-zinc-800 hover:border-zinc-600'}`}>
                    <input type="checkbox" checked={on} className="accent-violet-600"
                      onChange={() => setAgents(on ? agents.filter((r) => r !== o.ref) : [...agents, o.ref])} />
                    <span className="min-w-0 flex-1 truncate text-sm text-zinc-200">{o.title}</span>
                    <span className="font-mono text-[11px] text-zinc-500">/a/{o.slug}</span>
                  </label>
                )
              })}
            </div>
            {!agents.includes(st.agent_ref) && agents.length > 0 && (
              <p className="mt-1.5 text-[11px] text-amber-600 dark:text-amber-400">It won’t open this agent any more, and leaves this list.</p>
            )}
          </div>
        )}
        {error && <p role="alert" className="text-sm text-red-600 dark:text-red-400">{error}</p>}
      </div>
    </InnerDialog>
  )
}

export function CodesView({ st, reload, onError, onConversations }: {
  st: PublicState
  reload: () => Promise<void>
  onError: (message: string) => void
  /** Opens a code's visitor's conversations. */
  onConversations?: (codeId: string) => void
}) {
  const [filter, setFilter] = useState<Filter>('all')
  const [q, setQ] = useState('')
  const [creating, setCreating] = useState(false)
  const [editing, setEditing] = useState<PublicCode | null>(null)
  const [qr, setQr] = useState<PublicCode | null>(null)
  const [busyId, setBusyId] = useState('')
  const [csvBusy, setCsvBusy] = useState(false)

  const counts = useMemo(() => ({
    all: st.codes.length,
    active: st.codes.filter((c) => c.status === 'active').length,
    off: st.codes.filter((c) => c.status !== 'active').length,
    auto: st.codes.filter((c) => c.origin === 'auto').length,
  }), [st.codes])
  const visitorsToday = st.codes.filter((c) => c.messages_today > 0).length

  const shown = st.codes.filter((c) => {
    if (filter === 'active' && c.status !== 'active') return false
    if (filter === 'off' && c.status === 'active') return false
    if (filter === 'auto' && c.origin !== 'auto') return false
    const s = q.trim().toLowerCase()
    if (!s) return true
    return c.label.toLowerCase().includes(s) || c.name.toLowerCase().includes(s)
      || c.code.toLowerCase().replace(/-/g, '').includes(s.replace(/-/g, ''))
  })

  const run = async (id: string, work: () => Promise<unknown>) => {
    setBusyId(id)
    try {
      await work()
      await reload()
    } catch (e) {
      onError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setBusyId('')
    }
  }
  const toggle = (c: PublicCode) => {
    if (c.status !== 'revoked' && !window.confirm(`Revoke ${c.label || 'this code'}? ${c.name || 'The visitor'} is signed out at once and can’t use it again until you restore it.`)) return
    void run(c.id, () => updateCode(c.id, { active: c.status === 'revoked', ref: st.agent_ref }))
  }
  const remove = (c: PublicCode) => {
    if (!window.confirm(`Delete ${c.label || 'this code'} for good? ${c.name || 'Its visitor'} is signed out and the code can’t be restored.`)) return
    void run(c.id, () => deleteCode(c.id))
  }
  const csv = async () => {
    setCsvBusy(true)
    try { await downloadCodesCsv(st.agent_ref, st.public?.slug || 'public') } catch (e) {
      onError(e instanceof Error ? e.message : 'Couldn’t download the codes')
    } finally { setCsvBusy(false) }
  }

  const caps = st.public
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-2.5">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 px-3.5 py-2.5">
          <div className="text-[11px] text-zinc-500">Active codes</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-zinc-100">{counts.active}</div>
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 px-3.5 py-2.5">
          <div className="text-[11px] text-zinc-500">Visitors today</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-zinc-100">{visitorsToday}</div>
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 px-3.5 py-2.5">
          <div className="text-[11px] text-zinc-500">Messages today</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-zinc-100">
            {st.today.messages}
            {caps?.daily_message_cap ? <span className="text-sm font-normal text-zinc-500"> / {caps.daily_message_cap}</span> : null}
          </div>
          <Meter used={st.today.messages} limit={caps?.daily_message_cap || 0} className="mt-1.5" />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <div role="radiogroup" aria-label="Show" className="inline-flex rounded-xl border border-zinc-800 bg-zinc-950/60 p-0.5 text-xs">
          {([['all', 'All'], ['active', 'Active'], ['off', 'Revoked or expired'], ['auto', 'New visitors']] as const)
            .filter(([v]) => v !== 'auto' || counts.auto > 0 || filter === 'auto').map(([v, l]) => (
            <button key={v} type="button" role="radio" aria-checked={filter === v} onClick={() => setFilter(v)}
              className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium transition-colors ${filter === v ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-200'}`}>
              {l}<span className="tabular-nums text-zinc-500">{counts[v]}</span>
            </button>
          ))}
        </div>
        <div className="relative min-w-[10rem] flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-600" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Label, name or code"
            aria-label="Search codes"
            className="w-full rounded-xl border border-zinc-700 bg-zinc-950 py-1.5 pl-8 pr-2.5 text-xs text-zinc-200 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none" />
        </div>
        <Button icon={Download} onClick={csv} busy={csvBusy} disabled={!counts.active} title="The active codes, with their links">CSV</Button>
        <Button icon={Plus} variant="primary" onClick={() => setCreating(true)}>New codes</Button>
      </div>

      {st.codes.length === 0 ? (
        <div className="flex flex-col items-center rounded-2xl border border-dashed border-zinc-800 px-6 py-10 text-center">
          <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
            <KeyRound className="h-5 w-5" />
          </span>
          <div className="mt-3 text-sm font-medium text-zinc-200">No codes yet</div>
          <p className="mt-1 max-w-sm text-xs leading-relaxed text-zinc-500">
            {st.public?.auto_codes.on
              ? 'New visitors get a code of their own from the page, and show up here. You can also make codes to invite people.'
              : 'A code lets one person in. Make one for each person you want to invite, and send them the code or a link with it.'}
          </p>
          <Button className="mt-4" icon={Plus} variant="primary" onClick={() => setCreating(true)}>Make the first code</Button>
        </div>
      ) : shown.length === 0 ? (
        <p className="py-8 text-center text-xs text-zinc-500">No codes match.</p>
      ) : (
        <ul className="divide-y divide-zinc-800/80 overflow-visible rounded-2xl border border-zinc-800">
          {shown.map((c) => (
            <CodeRow key={c.id} c={c} st={st} busy={busyId === c.id}
              onEdit={() => setEditing(c)} onQr={() => setQr(c)} onToggle={() => toggle(c)} onDelete={() => remove(c)}
              onConversations={onConversations ? () => onConversations(c.id) : undefined} />
          ))}
        </ul>
      )}

      {creating && <CreateCodes st={st} onClose={() => setCreating(false)} onMade={() => { void reload() }} />}
      {editing && <EditCode c={editing} st={st} onClose={() => setEditing(null)} onSaved={() => { void reload() }} />}
      {qr && (
        <QrDialog
          text={pageUrl(qr.link)}
          title={qr.label || 'Code'}
          hint="Scanning it opens the page with this code already in: the visitor only types their name."
          filename={`${st.public?.slug || 'public'}-${(qr.label || qr.code).replace(/[^\w-]+/g, '-').toLowerCase()}`}
          onClose={() => setQr(null)}
        />
      )}
    </div>
  )
}
