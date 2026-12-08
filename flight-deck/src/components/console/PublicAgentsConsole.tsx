import { useCallback, useEffect, useState } from 'react'
import { Ban, ExternalLink, Flag, Globe, KeyRound, Loader2, MessageSquare, Pause, PauseCircle, Play, RefreshCw, RotateCcw, Save, Sparkles, Star, Undo2, Users } from 'lucide-react'
import {
  adminPublicAgent, closeReport, getLine, getReport, listAllPublicAgents, pageUrl, setCreatorSuspended, setLine,
  type ConsoleAgent, type CreatorSuspension, type LineNow, type LineSettings, type PublicReport, type TakenDownPage,
} from '../../services/publicAgents'
import { TranscriptTurns } from '../publicAgents/ConversationsView'
import { Button, Card, Dialog, EmptyState, Field, inputCls, Notice, Page, PageHeader, Pill, SettingRow, StatTile, type Tone } from './parts'
import { fmtNumber, whenAgo } from './format'
import { initials } from '../../utils/initials'
import { AuditCard } from './AuditLog'

// Public agents: every agent on this deck with a page of its own (/a/<address>)
// that anyone with one of its access codes can use — whose it is, its codes,
// today's use. Any admin can pause or close one; its owner manages the codes
// and the look from the agent's Share dialog (Public). An admin can also
// suspend a creator (creators.py): all their pages pause and they can't
// publish, with a reason they read, until an admin lifts it. Someone else's
// page made private is taken down: its owner reads why and can't make it
// public again until an admin allows it (the Taken down card). Visitors'
// reports land here too (Reports): read one, then take its page down,
// suspend its creator or close it (?report=<id> opens one).

// Why the deck holds a page (creators.py held): the hover text on its pill.
function heldHint(a: ConsoleAgent): string {
  if (a.held === 'suspended') {
    const why = a.owner.suspended?.reason
    return `Its owner is suspended as a creator: the deck paused the page until an admin lifts it${why ? ` — “${why}”` : ''}`
  }
  return 'Its owner is no longer a creator: the deck paused the page until they are again'
}

const STATUS: Record<ConsoleAgent['status'], { label: string; tone: Tone; hint: string }> = {
  open: { label: 'Live', tone: 'emerald', hint: 'Visitors can chat now' },
  asleep: { label: 'Live · asleep', tone: 'emerald', hint: 'It wakes up when a visitor starts' },
  stopped: { label: 'Offline', tone: 'amber', hint: 'The agent isn’t running' },
  paused: { label: 'Paused', tone: 'amber', hint: 'Visitors see “taking a break”' },
  gone: { label: 'Unavailable', tone: 'red', hint: 'The agent can’t be reached through Flight Deck' },
}

function Usage({ used, cap, unit }: { used: number; cap: number; unit: string }) {
  const f = cap ? Math.min(1, used / cap) : 0
  return (
    <div className="w-28">
      <div className="text-xs tabular-nums text-zinc-300">
        {fmtNumber(used)}{cap ? <span className="text-zinc-600"> / {fmtNumber(cap)}</span> : null}
        <span className="text-zinc-600"> {unit}</span>
      </div>
      {cap > 0 && (
        <span className="mt-1 block h-1 overflow-hidden rounded-full bg-zinc-800">
          <span className={`block h-full rounded-full ${f >= 1 ? 'bg-red-500' : f >= 0.8 ? 'bg-amber-500' : 'bg-violet-500'}`}
            style={{ width: `${Math.max(f * 100, used ? 4 : 0)}%` }} />
        </span>
      )}
    </div>
  )
}

// ── The visitor line ──

const LINE_FIELDS: { key: keyof LineSettings; title: string; hint: string; min: number; max: number }[] = [
  { key: 'max_running', title: 'Replies at once', min: 0, max: 500,
    hint: 'All public agents together. More visitors than this wait their turn. 0 turns the line off (no limit).' },
  { key: 'per_agent', title: 'Most for one agent', min: 0, max: 500,
    hint: 'Keeps one busy page from taking every place. An agent’s own “Replies at once” (its Share → Public → Settings) replaces it. 0 = no limit.' },
  { key: 'per_owner', title: 'Most for one admin’s agents', min: 0, max: 500,
    hint: 'All public agents of one admin together. Creators get their plan’s “Visitor replies at once” instead (Usage & limits). 0 = no limit.' },
  { key: 'max_waiting', title: 'Line length', min: 1, max: 10000,
    hint: 'How many may wait. Past it, new messages are turned away with “the line is full” and nothing is counted.' },
]

function waitText(s: number): string {
  if (s < 60) return `${s} s`
  const m = Math.round(s / 60)
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`
}

function LineCard({ line, onSaved }: { line: LineNow; onSaved: (l: LineNow) => void }) {
  const [draft, setDraft] = useState<Record<keyof LineSettings, string> | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const values = draft || {
    max_running: String(line.settings.max_running),
    per_agent: String(line.settings.per_agent),
    per_owner: String(line.settings.per_owner ?? 0),
    max_waiting: String(line.settings.max_waiting),
  }
  const changed = !!draft && LINE_FIELDS.some((f) => Number(draft[f.key]) !== (line.settings[f.key] ?? 0))
  const bad = LINE_FIELDS.find((f) => {
    const n = Number(values[f.key])
    return values[f.key].trim() === '' || !Number.isInteger(n) || n < f.min || n > f.max
  })
  const save = async () => {
    if (!draft || bad) return
    setSaving(true)
    try {
      onSaved(await setLine({
        max_running: Number(draft.max_running), per_agent: Number(draft.per_agent), per_owner: Number(draft.per_owner),
        max_waiting: Number(draft.max_waiting),
      }))
      setDraft(null)
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t save the line')
    } finally {
      setSaving(false)
    }
  }
  const cap = line.settings.max_running
  const now = cap === 0
    ? <Pill tone="zinc" title="No limit: every visitor’s reply runs at once">Off · {line.running} running</Pill>
    : (
      <>
        <Pill tone={line.running >= cap ? 'amber' : 'emerald'} title="Visitors’ replies running now, of the limit">
          {line.running} / {cap} running
        </Pill>
        <Pill tone={line.waiting ? 'amber' : 'zinc'} title={line.waiting ? `The longest has waited ${waitText(line.longest_wait_s)}` : 'Nobody is waiting'}>
          {line.waiting} waiting{line.waiting ? ` · longest ${waitText(line.longest_wait_s)}` : ''}
        </Pill>
      </>
    )
  return (
    <Card icon={Users} title="Visitor line"
      hint="One line for the visitors of every public agent on this deck: first come, first served, and nobody holds more than one running reply. A visitor who waits sees their place in it. Members and owners never wait."
      action={now}>
      <div className="divide-y divide-zinc-800/80">
        {LINE_FIELDS.map((f) => (
          <SettingRow key={f.key} title={f.title} hint={f.hint}>
            <input type="number" inputMode="numeric" min={f.min} max={f.max} step={1}
              aria-label={f.title} value={values[f.key]}
              onChange={(e) => setDraft({ ...values, [f.key]: e.target.value })}
              className={`${inputCls} !w-28 text-right tabular-nums`} />
          </SettingRow>
        ))}
      </div>
      {!!line.owners?.length && (
        <div className="mt-4 border-t border-zinc-800/80 pt-3" data-testid="line-owners">
          <div className="mb-1.5 text-xs font-medium text-zinc-400">By owner, now</div>
          <ul className="space-y-1">
            {line.owners.map((o) => (
              <li key={o.owner} className="flex items-center justify-between gap-3 text-xs">
                <span className="min-w-0 truncate text-zinc-300">{o.name || 'Someone'}<span className="text-zinc-500">{o.admin ? ' · admin' : ' · creator'}</span></span>
                <span className="flex shrink-0 items-center gap-1.5 tabular-nums">
                  <Pill tone={o.cap > 0 && o.running >= o.cap ? 'amber' : 'emerald'}
                    title={o.cap > 0 ? `Their visitors’ replies running now, of ${o.admin ? 'the deck’s number for one admin' : 'their plan’s number'}` : 'Their visitors’ replies running now (no number of their own)'}>
                    {o.running}{o.cap > 0 ? ` / ${o.cap}` : ''} running
                  </Pill>
                  {o.waiting > 0 && <Pill tone="amber">{o.waiting} waiting</Pill>}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {(changed || error) && (
        <div className="mt-4 flex flex-wrap items-center justify-end gap-3">
          {error ? <span className="text-xs text-red-600 dark:text-red-400">{error}</span>
            : bad ? <span className="text-xs text-amber-600 dark:text-amber-400">{bad.title}: a whole number from {bad.min} to {bad.max}</span> : null}
          <Button variant="secondary" onClick={() => { setDraft(null); setError('') }} className="!px-3 !py-1.5 !text-xs">Cancel</Button>
          <Button variant="primary" icon={Save} busy={saving} disabled={!!bad || !changed} onClick={() => void save()} className="!px-3 !py-1.5 !text-xs">Save</Button>
        </div>
      )}
    </Card>
  )
}

// Suspend a creator, or lift it: acts on every page of theirs at once. From a
// page, ``title`` names it; from Creators there's none.
export type SuspendTarget = { title?: string; owner: { id: string; name: string; email: string; suspended?: CreatorSuspension | null } }

export function SuspendDialog({ a, onClose, onDone }: { a: SuspendTarget; onClose: () => void; onDone: () => void }) {
  const who = a.owner.name || a.owner.email || 'This creator'
  const suspended = a.owner.suspended
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const apply = async () => {
    setBusy(true); setError('')
    try {
      await setCreatorSuspended(a.owner.id, !suspended, suspended ? '' : reason)
      onDone()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
      setBusy(false)
    }
  }
  return (
    <Dialog title={suspended ? `Lift ${who}’s suspension` : `Suspend ${who} as a creator`} icon={PauseCircle}
      onClose={onClose} keepOpen={!!reason}
      footer={<>
        {error && <span className="mr-auto text-xs text-red-600 dark:text-red-400">{error}</span>}
        <Button variant="secondary" onClick={onClose} className="!px-3 !py-1.5 !text-xs">Cancel</Button>
        <Button variant={suspended ? 'primary' : 'danger'} busy={busy} onClick={() => void apply()} className="!px-3 !py-1.5 !text-xs">
          {suspended ? 'Lift suspension' : 'Suspend'}
        </Button>
      </>}>
      {suspended ? (
        <div className="space-y-3 text-sm text-zinc-300">
          <p>Suspended {whenAgo(suspended.at)}{suspended.reason ? <>, with the reason <span className="text-zinc-100">“{suspended.reason}”</span></> : ', with no reason given'}.</p>
          <p className="text-xs text-zinc-500">Lifted, their public pages open to visitors again if they’re still a creator, and they can make agents public. They’re told on their Line.</p>
        </div>
      ) : (
        <div className="space-y-4">
          <p className="text-sm text-zinc-300">
            Every public page of {who}’s pauses for visitors at once{a.title ? <>, not only “{a.title}”</> : null}, and they can’t make agents public or make new codes until an admin lifts it.
            They can still read their pages and conversations.
          </p>
          <Field label="Reason" hint="They read it in their agent’s Public panel and on their Line. At most 500 characters.">
            <textarea value={reason} onChange={(e) => setReason(e.target.value)} rows={3} maxLength={500}
              placeholder="What they should know, and what to change" className={inputCls} />
          </Field>
        </div>
      )}
    </Dialog>
  )
}

// Take down someone else's page, with the reason its owner reads.
function TakeDownDialog({ a, onClose, onDone }: { a: ConsoleAgent; onClose: () => void; onDone: (r: Awaited<ReturnType<typeof adminPublicAgent>>) => void }) {
  const who = a.owner.name || a.owner.email || 'Its owner'
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const apply = async () => {
    setBusy(true); setError('')
    try {
      onDone(await adminPublicAgent(a.ref, { on: false, reason }))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
      setBusy(false)
    }
  }
  return (
    <Dialog title={`Take down “${a.title}”`} icon={Ban} onClose={onClose} keepOpen={!!reason}
      footer={<>
        {error && <span className="mr-auto text-xs text-red-600 dark:text-red-400">{error}</span>}
        <Button variant="secondary" onClick={onClose} className="!px-3 !py-1.5 !text-xs">Cancel</Button>
        <Button variant="danger" busy={busy} onClick={() => void apply()} className="!px-3 !py-1.5 !text-xs">Take down</Button>
      </>}>
      <div className="space-y-4">
        <p className="text-sm text-zinc-300">
          The page goes private at once and its codes stop working. {who} can’t make it public again until an admin
          allows it, from Taken down on this page. Their other pages aren’t touched.
        </p>
        <Field label="Reason" hint="They read it in the agent’s Public panel and on their Line. At most 500 characters.">
          <textarea value={reason} onChange={(e) => setReason(e.target.value)} rows={3} maxLength={500}
            placeholder="What’s wrong with the page, and what to change" className={inputCls} />
        </Field>
      </div>
    </Dialog>
  )
}

// Pages admins took down: why, when, by whom, and "Allow again".
function TakenDownCard({ pages, busy, onAllow }: { pages: TakenDownPage[]; busy: string; onAllow: (p: TakenDownPage) => void }) {
  return (
    <Card title="Taken down" hint="Pages an admin took down. Their owners can’t make them public again until an admin allows it; allowed, the page stays private until its owner publishes it." bodyClassName="p-0">
      <ul className="divide-y divide-zinc-800/80" data-testid="taken-down">
        {pages.map((p) => {
          const owner = p.mine ? 'You' : p.owner.name || p.owner.email || 'Someone'
          const by = p.taken_down.by_name
          return (
            <li key={p.ref} className="flex flex-col gap-3 px-5 py-4 sm:flex-row sm:items-center">
              <div className="min-w-0 flex-1">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="truncate text-sm font-semibold text-zinc-100">{p.title}</span>
                  <Pill tone="red">Taken down</Pill>
                </div>
                <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-xs text-zinc-500">
                  <span className="font-mono">/a/{p.slug}</span>
                  <span title={p.owner.email}>· {owner}</span>
                  <span>· {whenAgo(p.taken_down.at)}{by ? ` by ${by}` : ''}</span>
                </div>
                <p className="mt-1 text-xs text-zinc-400">
                  {p.taken_down.reason ? <>“{p.taken_down.reason}”</> : <span className="text-zinc-500">No reason given.</span>}
                </p>
              </div>
              <Button icon={RotateCcw} busy={busy === p.ref} onClick={() => onAllow(p)} className="whitespace-nowrap !px-2.5 !py-1 !text-xs">
                Allow again
              </Button>
            </li>
          )
        })}
      </ul>
    </Card>
  )
}

const PAGE_STATE: Record<PublicReport['page'], { label: string; tone: Tone }> = {
  live: { label: 'Live', tone: 'emerald' },
  paused: { label: 'Paused', tone: 'amber' },
  held: { label: 'Held', tone: 'amber' },
  private: { label: 'Private', tone: 'zinc' },
  taken_down: { label: 'Taken down', tone: 'red' },
  gone: { label: 'Gone', tone: 'zinc' },
}

function reportOwner(r: PublicReport): string {
  return r.owner.name || r.owner.email || 'Someone'
}

// Visitors' open reports, newest first.
function ReportsCard({ reports, onRead }: { reports: PublicReport[]; onRead: (id: string) => void }) {
  return (
    <Card title="Reports" hint="Visitors told the deck’s admins about these pages. Their owners aren’t told. Read one to take its page down, suspend its creator, or close it." bodyClassName="p-0">
      <ul className="divide-y divide-zinc-800/80" data-testid="reports">
        {reports.map((r) => {
          const state = PAGE_STATE[r.page] || PAGE_STATE.gone
          return (
            <li key={r.id} className="flex flex-col gap-3 px-5 py-4 sm:flex-row sm:items-center">
              <div className="min-w-0 flex-1">
                <div className="flex min-w-0 items-center gap-2">
                  <Flag className="h-3.5 w-3.5 shrink-0 text-red-600 dark:text-red-400" />
                  <span className="truncate text-sm font-semibold text-zinc-100">{r.title}</span>
                  <Pill tone={state.tone}>{state.label}</Pill>
                  {r.owner.suspended && <Pill tone="amber">Creator suspended</Pill>}
                </div>
                <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-xs text-zinc-500">
                  <span className="font-mono">/a/{r.slug}</span>
                  <span title={r.owner.email}>· {reportOwner(r)}</span>
                  <span>· from {r.visitor || 'a visitor'}, {whenAgo(r.created_at)}</span>
                  {r.conversation && <span className="text-sky-700 dark:text-sky-300">· conversation included</span>}
                  {r.visitor_deleted && <span data-testid="report-visitor-deleted">· the visitor deleted their data</span>}
                </div>
                <p className="mt-1 line-clamp-2 whitespace-pre-wrap text-xs text-zinc-400">“{r.reason}”</p>
              </div>
              <Button icon={Flag} onClick={() => onRead(r.id)} className="whitespace-nowrap !px-2.5 !py-1 !text-xs">Read</Button>
            </li>
          )
        })}
      </ul>
    </Card>
  )
}

// One report: the visitor's words, their conversation if they included it,
// and what an admin can do about it.
function ReportDialog({ id, tick, pages, covered, onClose, onTakeDown, onSuspend, onClosed }: {
  id: string
  /** Changes after a take-down or a suspension, to read it again. */
  tick: number
  /** The live pages: its own, when it's one of them, can be taken down. */
  pages: ConsoleAgent[]
  /** Another dialog is on top: Escape is that one's. */
  covered: boolean
  onClose: () => void
  onTakeDown: (a: ConsoleAgent) => void
  onSuspend: (t: SuspendTarget) => void
  onClosed: (c: Awaited<ReturnType<typeof closeReport>>) => void
}) {
  const [r, setR] = useState<PublicReport | null>(null)
  const [error, setError] = useState('')
  const [closing, setClosing] = useState(false)
  useEffect(() => {
    let live = true
    getReport(id)
      .then((x) => { if (live) { setR(x); setError('') } })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : 'Couldn’t open the report') })
    return () => { live = false }
  }, [id, tick])
  const close = async () => {
    setClosing(true); setError('')
    try {
      onClosed(await closeReport(id))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
      setClosing(false)
    }
  }
  const state = r ? PAGE_STATE[r.page] || PAGE_STATE.gone : null
  const open = r?.status === 'open'
  const page = (r && pages.find((a) => a.ref === r.ref && a.owner.id === r.owner.id)) || null
  return (
    <Dialog title={r ? `Report on “${r.title}”` : 'Report'} icon={Flag} onClose={onClose} large keepOpen={covered}
      footer={r && <>
        {error && <span className="mr-auto text-xs text-red-600 dark:text-red-400">{error}</span>}
        {!r.owner.admin && (
          <Button icon={PauseCircle} onClick={() => onSuspend({ title: r.title, owner: r.owner })} className="!px-3 !py-1.5 !text-xs">
            {r.owner.suspended ? 'Lift suspension…' : 'Suspend creator…'}
          </Button>
        )}
        {page && !page.mine && (
          <Button variant="danger" icon={Ban} onClick={() => onTakeDown(page)} className="!px-3 !py-1.5 !text-xs">Take down…</Button>
        )}
        {open && (
          <Button variant="primary" busy={closing} onClick={() => void close()} className="!px-3 !py-1.5 !text-xs"
            title={r.conversation ? 'Closing it deletes the copy of their conversation' : undefined}>
            Close report
          </Button>
        )}
      </>}>
      {!r ? (
        <div className="flex flex-1 items-center justify-center text-sm text-zinc-500">
          {error ? <span className="text-red-600 dark:text-red-400">{error}</span> : <Loader2 className="h-5 w-5 animate-spin" />}
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col gap-4" data-testid="report">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-zinc-500">
            {state && <Pill tone={state.tone}>{state.label}</Pill>}
            <span className="font-mono">/a/{r.slug}</span>
            <span title={r.owner.email}>· {reportOwner(r)}{r.owner.admin ? ' (admin)' : r.owner.suspended ? ' · suspended creator' : ''}</span>
            <span>· from {r.visitor || 'a visitor'}, {whenAgo(r.created_at)}</span>
            {!open && <span>· closed {whenAgo(r.closed_at)}</span>}
          </div>
          {r.visitor_deleted && (
            <p className="rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-2.5 text-xs leading-relaxed text-zinc-400" data-testid="report-deleted-note">
              The visitor deleted their data {whenAgo(r.visitor_deleted)}: their name and any copy of their conversation went with it. What they wrote stays.
            </p>
          )}
          <div className="rounded-xl border border-red-500/25 bg-red-500/5 px-4 py-3">
            <p className="mb-1 text-xs font-medium text-red-700 dark:text-red-300">What they wrote</p>
            <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-zinc-200">{r.reason}</p>
          </div>
          {r.transcript ? (
            <div className="min-h-0 flex-1 overflow-y-auto rounded-xl border border-zinc-800">
              <p className="border-b border-zinc-800 px-4 py-2 text-xs text-zinc-500">
                Their conversation, as they sent it{r.transcript.cut > 0 ? ` (the last part; ${r.transcript.cut} earlier items left out)` : ''}. Closing the report deletes this copy.
              </p>
              <TranscriptTurns items={r.transcript.items} ownerLabel="Its owner wrote to them" agent={{
                name: r.title,
                picture: <span className="flex h-7 w-7 items-center justify-center rounded-full bg-violet-500/15 text-[10px] font-semibold text-violet-700 dark:text-violet-300">{initials(r.title)}</span>,
              }} />
            </div>
          ) : (
            <p className="text-xs text-zinc-500">
              {r.visitor_deleted ? 'No conversation: the visitor deleted their data.'
                : r.conversation ? 'Their conversation couldn’t be read.' : open ? 'They didn’t include their conversation.' : 'Closed: any conversation copy was deleted.'}
            </p>
          )}
        </div>
      )}
    </Dialog>
  )
}

function Row({ a, busy, onPause, onClose, onSuspend, onFeature }: {
  a: ConsoleAgent; busy: string; onPause: () => void; onClose: () => void; onSuspend: () => void; onFeature: () => void
}) {
  const status = STATUS[a.status] || STATUS.gone
  const owner = a.mine ? 'You' : a.owner.name || a.owner.email || 'Someone'
  const line = a.line || { running: 0, waiting: 0 }
  return (
    <li className="flex flex-col gap-4 px-5 py-4 xl:flex-row xl:items-center">
      <div className="flex min-w-0 flex-1 items-center gap-3.5">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[13px] text-xs font-semibold text-white shadow-sm"
          style={{ background: a.accent }} aria-hidden="true">{initials(a.title)}</span>
        <div className="min-w-0">
          {/* The pills wrap under the title rather than squeeze it. */}
          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
            <span className="max-w-full truncate text-sm font-semibold text-zinc-100">{a.title}</span>
            <Pill tone={status.tone} title={status.hint}>{status.label}</Pill>
            {a.held && <Pill tone="amber" title={heldHint(a)}>Held</Pill>}
            {a.featured && (
              <Pill tone="violet" title={a.listed ? 'On the deck’s sign-in page' : 'Featured, but its owner keeps it off their page, so the sign-in page doesn’t show it'}>
                Featured{!a.listed && ' · not listed'}
              </Pill>
            )}
            {!!a.reports && <Pill tone="red" title="Visitors’ open reports of this page (Reports, above)">{a.reports} {a.reports === 1 ? 'report' : 'reports'}</Pill>}
          </div>
          <div className="mt-0.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-zinc-500">
            <a href={pageUrl(a.path)} target="_blank" rel="noreferrer"
              className="inline-flex items-center gap-1 font-mono hover:text-violet-600 hover:underline dark:hover:text-violet-300">
              /a/{a.slug}<ExternalLink className="h-3 w-3" />
            </a>
            {a.title !== a.name && <span>· {a.name}</span>}
            <span title={a.owner.email}>· {owner}{!a.mine && a.owner.admin === false && !a.owner.suspended && (a.owner.trusted ? ' · trusted creator' : ' · creator')}</span>
            {a.owner.admin === false && a.owner.suspended && (
              <span className="text-amber-600 dark:text-amber-400" title={a.owner.suspended.reason ? `“${a.owner.suspended.reason}”` : undefined}>· suspended creator</span>
            )}
            {a.owner.admin === false && (
              <button type="button" onClick={onSuspend} data-testid="suspend-owner"
                className="text-zinc-500 underline-offset-2 hover:text-amber-600 hover:underline dark:hover:text-amber-300">
                {a.owner.suspended ? 'Lift suspension' : 'Suspend creator…'}
              </button>
            )}
            {(a.line_limit > 0 || line.running > 0 || line.waiting > 0) && (
              <span className="tabular-nums" title={a.line_limit > 0
                ? `Its visitors’ replies running now, of its own limit of ${a.line_limit} at once, and how many wait in the line`
                : 'Its visitors’ replies running now, and how many wait in the line'}>
                · {line.running}{a.line_limit > 0 && ` / ${a.line_limit}`} running
                {line.waiting > 0 && <span className="text-amber-600 dark:text-amber-400"> · {line.waiting} waiting</span>}
              </span>
            )}
          </div>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3 xl:flex-nowrap">
        <div className="w-28 whitespace-nowrap text-xs tabular-nums text-zinc-300" title={`${a.codes.active} active of ${a.codes.total} codes`}>
          <span className="inline-flex items-center gap-1"><KeyRound className="h-3 w-3 text-zinc-500" />{a.codes.active}</span>
          <span className="text-zinc-600"> / {a.codes.total} codes</span>
        </div>
        <Usage used={a.today.messages} cap={a.daily_message_cap} unit="msgs" />
        <Usage used={a.today.tokens} cap={a.daily_token_cap} unit="tokens" />
        <div className="flex items-center gap-2 xl:w-[17rem] xl:justify-end">
          {a.owner.admin === false && (
            // A creator's page on the deck's sign-in page, beside admins' agents (C5).
            <button type="button" onClick={onFeature} disabled={busy === 'feature'} data-testid="feature-page"
              aria-pressed={!!a.featured} aria-label={a.featured ? 'Unfeature' : 'Feature'}
              title={a.featured ? 'Featured on the deck’s sign-in page: take it off' : 'Feature it on the deck’s sign-in page, beside admins’ agents'}
              className={`inline-flex h-[30px] w-[30px] shrink-0 items-center justify-center rounded-xl border transition-colors disabled:opacity-50 ${a.featured
                ? 'border-violet-500/40 bg-violet-500/10 text-violet-600 hover:bg-violet-500/20 dark:text-violet-300'
                : 'border-zinc-700 text-zinc-500 hover:border-zinc-600 hover:bg-zinc-800 hover:text-zinc-200'}`}>
              {busy === 'feature' ? <Loader2 className="h-3.5 w-3.5 animate-spin" />
                : <Star className="h-3.5 w-3.5" fill={a.featured ? 'currentColor' : 'none'} />}
            </button>
          )}
          <Button icon={a.paused ? Play : Pause} busy={busy === 'pause'} onClick={onPause} className="whitespace-nowrap !px-2.5 !py-1 !text-xs">
            {a.paused ? 'Resume' : 'Pause'}
          </Button>
          <Button variant="danger" icon={a.mine ? Undo2 : Ban} busy={busy === 'close'} onClick={onClose} className="whitespace-nowrap !px-2.5 !py-1 !text-xs">
            {a.mine ? 'Make private' : 'Take down…'}
          </Button>
        </div>
      </div>
    </li>
  )
}

export function PublicAgentsConsole() {
  const [agents, setAgents] = useState<ConsoleAgent[] | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState<{ ref: string; what: string } | null>(null)
  const [line, setLineNow] = useState<LineNow | null>(null)
  const [suspending, setSuspending] = useState<SuspendTarget | null>(null)
  const [takingDown, setTakingDown] = useState<ConsoleAgent | null>(null)
  const [takenDown, setTakenDown] = useState<TakenDownPage[]>([])
  const [allowing, setAllowing] = useState('')
  const [reports, setReports] = useState<PublicReport[]>([])
  // The report being read: from Reports, or from an admin's Line (?report=<id>).
  const [reading, setReading] = useState(() => new URLSearchParams(window.location.search).get('report') || '')
  const [readTick, setReadTick] = useState(0)
  // Bumped by each change made here (and Refresh): the audit log reads again.
  const [auditTick, setAuditTick] = useState(0)
  const changed = () => setAuditTick((n) => n + 1)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const r = await listAllPublicAgents()
      setAgents(r.agents)
      setLineNow(r.line)
      setTakenDown(r.taken_down || [])
      setReports(r.reports || [])
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load public agents')
    } finally {
      setLoading(false)
    }
  }, [])
  useEffect(() => { void load() }, [load])
  // The line moves by the second: its numbers (and each page's) follow it.
  useEffect(() => {
    const t = setInterval(() => {
      if (document.hidden) return
      getLine().then(setLineNow).catch(() => { /* the next tick tries again */ })
    }, 5000)
    return () => clearInterval(t)
  }, [])

  const show = (r: Awaited<ReturnType<typeof adminPublicAgent>>) => {
    setAgents(r.agents)
    setLineNow(r.line)
    setTakenDown(r.taken_down || [])
    setReports(r.reports || [])
    setError('')
    changed()
  }

  const stopReading = () => {
    setReading('')
    const url = new URL(window.location.href)
    if (url.searchParams.has('report')) {
      url.searchParams.delete('report')
      window.history.replaceState(window.history.state, '', url.toString())
    }
  }

  const act = async (a: ConsoleAgent, what: 'pause' | 'close' | 'feature') => {
    if (what === 'close') {
      // Someone else's page is taken down, with a reason: the dialog asks for it.
      if (!a.mine) { setTakingDown(a); return }
      if (!window.confirm(`Make “${a.title}” private? Its page goes offline and its codes stop working.`)) return
    }
    setBusy({ ref: a.ref, what })
    try {
      show(await adminPublicAgent(a.ref, what === 'close' ? { on: false }
        : what === 'feature' ? { featured: !a.featured } : { paused: !a.paused }))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setBusy(null)
    }
  }

  const allow = async (p: TakenDownPage) => {
    setAllowing(p.ref)
    try {
      show(await adminPublicAgent(p.ref, { allow: true }))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setAllowing('')
    }
  }

  const list = (agents || []).map((a) => (line ? { ...a, line: line.agents[a.ref] || { running: 0, waiting: 0 } } : a))
  const paused = list.filter((a) => a.paused).length
  const codes = list.reduce((n, a) => n + a.codes.active, 0)
  const messages = list.reduce((n, a) => n + a.today.messages, 0)
  const tokens = list.reduce((n, a) => n + a.today.tokens, 0)

  return (
    <Page>
      <PageHeader
        icon={Globe}
        title="Public agents"
        description="Agents with a page of their own that anyone with one of its access codes can use, without an account. Pause any of them here, or take one down with a reason its owner reads; each owner makes codes and sets the page’s look from the agent’s Share dialog."
        actions={<Button icon={RefreshCw} busy={loading} onClick={() => { changed(); void load() }}>Refresh</Button>}
      />
      {error && <Notice tone="red">{error}</Notice>}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={Globe} label="Public agents" value={list.length} sub={paused ? `${paused} paused` : 'none paused'} tone="violet" loading={!agents && loading} />
        <StatTile icon={KeyRound} label="Active codes" value={fmtNumber(codes)} sub="each one visitor" tone="sky" loading={!agents && loading} />
        <StatTile icon={MessageSquare} label="Messages today" value={fmtNumber(messages)} sub="from visitors" tone="emerald" loading={!agents && loading} />
        <StatTile icon={Sparkles} label="Tokens today" value={fmtNumber(tokens)} sub="apart from owners’ own use" tone="amber" loading={!agents && loading} />
      </div>
      {reports.length > 0 && <ReportsCard reports={reports} onRead={setReading} />}
      {line && list.length > 0 && <LineCard line={line} onSaved={(l) => { setLineNow(l); changed() }} />}
      {agents && list.length === 0 ? (
        <EmptyState icon={Globe} title="No public agents yet">
          An admin gives one of their agents a page from its Share dialog: Public, then “Make it public”.
        </EmptyState>
      ) : agents ? (
        <Card title="Pages" hint="Today’s use counts every visitor of each page; a code that opens several pages counts on each." bodyClassName="p-0">
          <ul className="divide-y divide-zinc-800/80">
            {list.map((a) => (
              <Row key={a.ref} a={a} busy={busy?.ref === a.ref ? busy.what : ''}
                onPause={() => void act(a, 'pause')} onClose={() => void act(a, 'close')}
                onSuspend={() => setSuspending(a)} onFeature={() => void act(a, 'feature')} />
            ))}
          </ul>
        </Card>
      ) : null}
      {takenDown.length > 0 && <TakenDownCard pages={takenDown} busy={allowing} onAllow={(p) => void allow(p)} />}
      <AuditCard tick={auditTick} />
      {reading && (
        <ReportDialog id={reading} tick={readTick} pages={list} covered={!!suspending || !!takingDown}
          onClose={stopReading} onTakeDown={setTakingDown} onSuspend={setSuspending}
          onClosed={(c) => { show(c); stopReading() }} />
      )}
      {suspending && (
        <SuspendDialog a={suspending} onClose={() => setSuspending(null)}
          onDone={() => { setSuspending(null); setReadTick((n) => n + 1); changed(); void load() }} />
      )}
      {takingDown && (
        <TakeDownDialog a={takingDown} onClose={() => setTakingDown(null)}
          onDone={(r) => { setTakingDown(null); setReadTick((n) => n + 1); show(r) }} />
      )}
    </Page>
  )
}
