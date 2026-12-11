// The chat: a calm header, the conversation in a centred column (the whole
// width on a phone), the reply as it's written, and the composer.

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import {
  AlertCircle, ArrowDown, ArrowUpRight, BadgeCheck, Bot, Brain, Check, ChevronDown, Clock, Copy, LayoutGrid, Lightbulb, Menu, MessageCircleQuestion, RotateCcw, Route, SquarePen, Upload, Users, X,
} from 'lucide-react'
import { AccountNeededCard } from './accounts'
import { AppCards, AppsButton } from './apps'
import { AgentMenu } from './Agents'
import { EMBED, PREVIEW, tellHost } from './api'
import { useAskPoll } from './askActions'
import { AskDock } from './asks'
import { Composer } from './Composer'
import { addFiles } from './uploads'
import { Drawer } from './Drawer'
import { FileChip, MadePictures, ShareIcon } from './files'
import { InstallCard } from './InstallCard'
import { SHARE, shareText, useSharePage } from './share'
import { PublicMarkdown } from './Markdown'
import { fullest, level, spentLine } from './quota'
import {
  askAgain, canSwitch, dismissRemembered, newChat, placeText, scheduledTask, send, undoRemembered, useStore, type LineSpot,
  type Msg,
} from './store'
import { fileHref, fileLinks, linkMadeNames, type SentFile } from './text'
import { Avatar, PrivacyLine } from './ui'

// ── Header ──

function QuotaRing({ onClick }: { onClick: () => void }) {
  const quota = useStore((s) => s.quota)
  const f = fullest(quota)
  // Only once it's worth a glance (half used); the drawer always has it.
  if (f == null || f < 0.5) return null
  const lvl = level(quota)
  const color = lvl === 'spent' ? 'var(--pub-danger)' : lvl === 'warn' ? 'var(--pub-warn)' : 'var(--pub-accent)'
  const r = 8
  const c = 2 * Math.PI * r
  const pct = Math.round(f * 100)
  return (
    <button type="button" onClick={onClick} className="pub-icon-btn text-pub-soft hover:bg-pub-hover"
      aria-label={`Today’s allowance: ${pct}% used`} title={`Today’s allowance: ${pct}% used`}>
      <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true" className="-rotate-90">
        <circle cx="11" cy="11" r={r} fill="none" stroke="var(--pub-line)" strokeWidth="3" />
        <circle cx="11" cy="11" r={r} fill="none" stroke={color} strokeWidth="3" strokeLinecap="round"
          strokeDasharray={c} strokeDashoffset={c * (1 - Math.max(0.03, f))} className="transition-[stroke-dashoffset] duration-500" />
      </svg>
    </button>
  )
}

function useStatusLine(): { text: string; dot: string } {
  const conn = useStore((s) => s.conn)
  const waking = useStore((s) => s.waking)
  const busy = useStore((s) => s.busy)
  const activity = useStore((s) => s.activity)
  const updating = useStore((s) => s.updating)
  if (updating && conn !== 'open') return { text: 'Updating… back in a moment', dot: 'bg-pub-warn animate-pulse' }
  if (conn === 'reconnecting') return { text: 'Reconnecting…', dot: 'bg-pub-warn animate-pulse' }
  if (conn !== 'open') return { text: waking ? 'Waking up…' : 'Connecting…', dot: 'bg-pub-faint animate-pulse' }
  if (busy) return { text: activity || 'Thinking…', dot: 'bg-pub-accent animate-pulse' }
  return { text: 'Online', dot: 'bg-pub-ok' }
}

function NewChatButton() {
  const hasMessages = useStore((s) => s.messages.length > 0)
  const [ask, setAsk] = useState(false)
  useEffect(() => {
    if (!ask) return
    const t = setTimeout(() => setAsk(false), 4000)
    return () => clearTimeout(t)
  }, [ask])
  if (ask) {
    return (
      <button type="button" onClick={() => { setAsk(false); newChat() }}
        className="pub-fade inline-flex h-9 items-center gap-1.5 rounded-full bg-pub-accent px-3.5 text-[13px] font-semibold text-pub-accent-ink">
        <SquarePen size={15} aria-hidden="true" /> Start over?
      </button>
    )
  }
  return (
    <button type="button" onClick={() => (hasMessages ? setAsk(true) : newChat())}
      className="pub-icon-btn text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="New chat" title="New chat">
      <SquarePen size={19} />
    </button>
  )
}

/** The page's own link, to pass on (share.ts). */
function SharePageButton() {
  const s = useSharePage()
  if (!s.show) return null
  return (
    <button type="button" onClick={s.share} data-testid="share-page"
      className="pub-icon-btn text-pub-soft hover:bg-pub-hover hover:text-pub-ink"
      aria-label={s.copied ? 'Link copied' : s.label} title={s.label}>
      {s.copied ? <Check size={19} aria-hidden="true" /> : <ShareIcon size={19} />}
    </button>
  )
}

function Header({ onMenu }: { onMenu: () => void }) {
  const title = useStore((s) => s.page?.title || 'Agent')
  const many = useStore((s) => canSwitch(s.me))
  const [switcher, setSwitcher] = useState(false)
  const closeSwitcher = useCallback(() => setSwitcher(false), [])
  const status = useStatusLine()
  const who = (
    <>
      <Avatar name={title} size={36} />
      <div className="min-w-0 flex-1 text-left">
        <h1 className="flex items-center gap-1 text-[15px] leading-tight font-semibold">
          <span className="truncate">{title}</span>
          {many && <ChevronDown size={16} className={`shrink-0 text-pub-faint transition-transform ${switcher ? 'rotate-180' : ''}`} aria-hidden="true" />}
        </h1>
        <p className="mt-0.5 flex items-center gap-1.5 text-xs text-pub-faint" aria-live="polite">
          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${status.dot}`} aria-hidden="true" />
          <span className="truncate">{status.text}</span>
        </p>
      </div>
    </>
  )
  return (
    <header className="z-20 shrink-0 border-b border-pub-line bg-pub-bg/80 pt-[env(safe-area-inset-top)] backdrop-blur-xl">
      <div className="relative mx-auto flex h-[60px] max-w-3xl items-center gap-3 px-3 sm:px-5">
        {many ? (
          <button type="button" data-agent-menu-toggle onClick={() => setSwitcher((v) => !v)}
            aria-haspopup="menu" aria-expanded={switcher} title="Switch agent"
            className="-ml-2 mr-auto flex min-w-0 items-center gap-3 rounded-2xl py-1.5 pr-3 pl-2 transition hover:bg-pub-hover">
            {who}
          </button>
        ) : (
          <div className="flex min-w-0 flex-1 items-center gap-3">{who}</div>
        )}
        <AgentMenu open={switcher} onClose={closeSwitcher} />
        <QuotaRing onClick={onMenu} />
        <AppsButton />
        <SharePageButton />
        <NewChatButton />
        <button type="button" onClick={onMenu} className="pub-icon-btn text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="Menu" title="Menu">
          <Menu size={20} />
        </button>
        {EMBED && (
          // In a bubble on another website: back to the website (embed.js).
          <button type="button" onClick={() => tellHost('captain:close')} data-testid="embed-close"
            className="pub-icon-btn -mr-1 text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="Close chat" title="Close">
            <X size={20} />
          </button>
        )}
      </div>
    </header>
  )
}

// ── Messages ──

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false)
  return (
    <button type="button"
      onClick={() => void navigator.clipboard?.writeText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1400) })}
      className="pub-icon-btn h-7 w-7 text-pub-faint hover:bg-pub-hover hover:text-pub-ink" aria-label={done ? 'Copied' : 'Copy reply'} title="Copy">
      {done ? <Check size={15} /> : <Copy size={15} />}
    </button>
  )
}

/** Phones and tablets: the reply to the phone's share sheet, as plain text. */
function ShareButton({ text }: { text: string }) {
  const title = useStore((s) => s.page?.title || '')
  return (
    <button type="button" onClick={() => shareText(text, title)}
      className="pub-icon-btn h-7 w-7 text-pub-faint hover:bg-pub-hover hover:text-pub-ink" aria-label="Share reply" title="Share">
      <ShareIcon size={15} />
    </button>
  )
}

function time(ts: number): string {
  return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

/** The files a reply came with that its text doesn't link already. */
function madeChips(text: string, made: SentFile[] | undefined): SentFile[] {
  if (!made?.length) return []
  const linked = fileLinks(text)
  return made.filter((f) => !linked.includes(fileHref(f.rel)))
}

/** What the agent said between its steps while it worked (narration), as a
 *  quiet trail: the newest line in ink while it's still working. */
function StepTrail({ steps, live = false }: { steps: string[]; live?: boolean }) {
  return (
    <ol className="relative space-y-2.5 before:absolute before:top-2 before:bottom-2 before:left-[3px] before:w-px before:bg-pub-line"
      aria-label="Steps">
      {steps.map((s, i) => {
        const now = live && i === steps.length - 1
        return (
          <li key={i} className={`relative pl-5 ${live ? 'pub-rise' : ''}`}>
            <span className={`absolute top-[.6em] left-0 h-[7px] w-[7px] rounded-full ring-[3px] ring-pub-bg ${now ? 'bg-pub-accent' : 'bg-pub-faint/70'}`}
              aria-hidden="true" />
            <PublicMarkdown text={s} className={`pub-step ${now ? 'text-pub-ink' : ''}`} />
          </li>
        )
      })}
    </ol>
  )
}

/** A reply's steps, folded: "3 steps", open on a turn that ended without one. */
function Steps({ steps, open: startOpen }: { steps: string[]; open: boolean }) {
  const [open, setOpen] = useState(startOpen)
  return (
    <div className="mb-3">
      <button type="button" onClick={() => setOpen((v) => !v)} aria-expanded={open}
        className="-ml-2 inline-flex items-center gap-1.5 rounded-full py-1 pr-2.5 pl-2 text-[12.5px] font-medium text-pub-faint transition hover:bg-pub-hover hover:text-pub-soft">
        <Route size={14} aria-hidden="true" />
        {steps.length === 1 ? '1 step' : `${steps.length} steps`}
        <ChevronDown size={14} className={`transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
      </button>
      {open && <div className="pub-fade mt-2"><StepTrail steps={steps} /></div>}
    </div>
  )
}

/** One of the visitor's scheduled tasks, said when it was due: what it asks,
 *  under its name, on their side of the chat. */
function ScheduledRow({ m, anim }: { m: Msg; anim: string }) {
  const task = scheduledTask(m.text)
  if (!task) return null
  return (
    <div className={`flex flex-col items-end ${anim}`} data-testid="scheduled-row">
      <div className="max-w-[85%] rounded-[22px] rounded-br-lg bg-pub-accent-soft px-4 py-2.5 text-pub-ink" title={time(m.ts)}>
        <div className="flex items-center gap-1.5 text-[12.5px] font-medium text-pub-accent-text">
          <Clock size={14} className="shrink-0" aria-hidden="true" />
          <span className="min-w-0 truncate">Scheduled · {task.name}</span>
        </div>
        {task.prompt && (
          <div className="mt-1 text-[15px] leading-relaxed whitespace-pre-wrap break-words">{task.prompt}</div>
        )}
      </div>
    </div>
  )
}

function Message({ m, fresh }: { m: Msg; fresh: boolean }) {
  const anim = fresh ? 'pub-rise' : ''
  if (m.role === 'user' && scheduledTask(m.text)) return <ScheduledRow m={m} anim={anim} />
  if (m.role === 'user') {
    return (
      <div className={`flex flex-col items-end gap-1.5 ${anim}`} data-testid={m.agent ? 'agent-row' : undefined}>
        {m.agent && (
          <div className="flex max-w-[85%] items-center gap-1 text-[12px] font-medium text-pub-soft">
            <Bot size={13} className="shrink-0" aria-hidden="true" />
            <span className="min-w-0 truncate">Sent by your agent · {m.agent}</span>
          </div>
        )}
        {m.app && !m.agent && (
          <div className="flex max-w-[85%] items-center gap-1 text-[12px] font-medium text-pub-soft" data-testid="app-row">
            <LayoutGrid size={13} className="shrink-0" aria-hidden="true" />
            <span className="min-w-0 truncate">From the app · {m.app}</span>
          </div>
        )}
        {m.files && m.files.length > 0 && (
          <div className="flex max-w-[85%] flex-wrap justify-end gap-1.5">
            {m.files.map((f, i) => (f.rel ? <FileChip key={i} rel={f.rel} label={f.name} /> : <span key={i} className="pub-chip">{f.name}</span>))}
          </div>
        )}
        {m.text && (
          <div className="max-w-[85%] rounded-[22px] rounded-br-lg bg-pub-accent-soft px-4 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap break-words text-pub-ink"
            title={time(m.ts)}>
            {m.text}
          </div>
        )}
      </div>
    )
  }
  if (m.role === 'assistant') {
    const text = linkMadeNames(m.text, m.made)
    const made = madeChips(text, m.made)
    return (
      <div className={`group ${anim}`}>
        {m.checkin && <CheckinLabel kind={m.checkin} />}
        {m.steps && m.steps.length > 0 && <Steps steps={m.steps} open={!m.text} />}
        {text && <PublicMarkdown text={text} />}
        {m.made && m.made.length > 0 && <MadePictures files={m.made} reply={m.id} />}
        {made.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1.5" aria-label="Files from this reply">
            {made.map((f) => <FileChip key={f.rel} rel={f.rel} label={f.name} />)}
          </div>
        )}
        {m.text && (
          <div className="mt-0.5 -mb-2 -ml-1.5 flex h-7 items-center gap-1 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100 [@media(hover:none)]:opacity-100">
            <CopyButton text={m.text} />
            {SHARE && <ShareButton text={m.text} />}
            <span className="text-[11px] text-pub-faint">{time(m.ts)}</span>
          </div>
        )}
        {m.cut && <CutNote m={m} />}
      </div>
    )
  }
  if (m.role === 'owner') return <OwnerRow m={m} anim={anim} />
  if (m.role === 'system') {
    return (
      <div className={`mx-auto max-w-xl rounded-2xl bg-pub-raised px-4 py-3 text-[13px] text-pub-soft ${anim}`}>
        <PublicMarkdown text={m.text} className="text-[13px]" />
      </div>
    )
  }
  return <ErrorCard m={m} anim={anim} />
}

/** Above a check-in: the agent wrote first, not in answer to a message. */
function CheckinLabel({ kind }: { kind: 'question' | 'finding' }) {
  const Icon = kind === 'question' ? MessageCircleQuestion : Lightbulb
  return (
    <div className="mb-1 flex items-center gap-1.5 text-[12px] font-medium text-pub-soft" data-testid="checkin-label">
      <Icon size={13} className="shrink-0" aria-hidden="true" />
      <span>{kind === 'question' ? 'Checking in · a quick question' : 'Checking in · something I looked into'}</span>
    </div>
  )
}

/** The agent's owner wrote to the visitor (from Flight Deck's Owner chat):
 *  on the agent's side, but a card with the owner's name on it, so it never
 *  reads as the agent's reply. */
function OwnerRow({ m, anim }: { m: Msg; anim: string }) {
  const who = m.by || ''
  return (
    <div className={anim} data-testid="owner-row">
      <div className="max-w-[92%] rounded-[22px] rounded-bl-lg bg-pub-surface px-4 pt-2.5 pb-3 shadow-sm ring-1 ring-pub-accent/30"
        role="note" aria-label={who ? `Message from ${who}, the owner of this agent` : 'Message from the owner of this agent'}>
        <div className="flex items-center gap-1.5 text-[12.5px] text-pub-soft">
          <BadgeCheck size={15} className="shrink-0 text-pub-accent-text" aria-hidden="true" />
          <span className="min-w-0 truncate">
            {who
              ? <><span className="font-semibold text-pub-ink">{who}</span> · owner of this agent</>
              : <span className="font-semibold text-pub-ink">From the owner of this agent</span>}
          </span>
          <span className="ml-auto shrink-0 pl-2 text-[11px] text-pub-faint">{time(m.ts)}</span>
        </div>
        <PublicMarkdown text={m.text} className="mt-1" />
      </div>
    </div>
  )
}

/** Under a reply that never came, or stopped part way (a restart stopped the
 *  agent): say so, and offer to ask again. */
function CutNote({ m }: { m: Msg }) {
  const busy = useStore((s) => s.busy)
  return (
    <div className={`flex flex-wrap items-center gap-x-3 gap-y-1 rounded-2xl bg-pub-warn-soft px-3.5 py-2 text-[13px] text-pub-ink ring-1 ring-pub-warn/25 ${m.text ? 'mt-3' : ''}`}
      role="note" data-testid="cut-note">
      <span className="inline-flex min-w-0 items-center gap-2">
        <AlertCircle size={15} className="shrink-0 text-pub-warn" aria-hidden="true" />
        {m.text ? 'This reply was cut off before it was finished.' : 'This message didn’t get a reply.'}
      </span>
      <button type="button" disabled={busy} onClick={() => askAgain(m.id)}
        className="inline-flex items-center gap-1.5 rounded-full py-1 font-semibold text-pub-accent-text hover:underline disabled:opacity-50 disabled:hover:no-underline">
        <RotateCcw size={13} aria-hidden="true" /> Ask again
      </button>
    </div>
  )
}

/** An agent just remembered something about the visitor (their memory, which
 *  every agent they talk to here reads): a moment's note, with Undo. */
function RememberedNote({ onOpen }: { onOpen: () => void }) {
  const r = useStore((s) => s.remembered)
  if (!r) return null
  const text = r.text.length > 90 ? `${r.text.slice(0, 87)}…` : r.text
  return (
    <div className="pub-rise mb-2 flex items-center gap-2.5 rounded-2xl bg-pub-surface py-2 pr-1.5 pl-3 text-[13px] shadow-sm ring-1 ring-pub-line" role="status" aria-live="polite">
      <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-pub-accent-soft text-pub-accent-text" aria-hidden="true">
        <Brain size={15} />
      </span>
      <button type="button" onClick={onOpen} className="min-w-0 flex-1 text-left" title="See everything your agents keep in mind">
        <span className="block truncate text-pub-ink">
          <span className="font-semibold">{r.kind === 'added' ? `${r.by} remembered` : `${r.by} updated`}</span>
          <span className="text-pub-soft"> · {text}</span>
        </span>
      </button>
      {r.kind === 'added' && (
        <button type="button" onClick={() => void undoRemembered()}
          className="shrink-0 rounded-full px-2.5 py-1 text-xs font-semibold text-pub-accent-text hover:bg-pub-accent-soft">
          Undo
        </button>
      )}
      <button type="button" onClick={dismissRemembered}
        className="pub-icon-btn h-7 w-7 shrink-0 text-pub-faint hover:bg-pub-hover hover:text-pub-ink" aria-label="Dismiss">
        <X size={14} />
      </button>
    </div>
  )
}

function ErrorCard({ m, anim }: { m: Msg; anim: string }) {
  const quota = useStore((s) => s.quota)
  const isQuota = m.kind === 'quota'
  // Not the visitor's fault and not an error: a wait, in the quota's colours.
  const isWait = isQuota || m.kind === 'line'
  const Icon = isQuota ? Clock : m.kind === 'line' ? Users : AlertCircle
  return (
    <div className={`flex items-start gap-3 rounded-2xl px-4 py-3 text-sm ring-1 ${isWait ? 'bg-pub-warn-soft ring-pub-warn/25' : 'bg-pub-danger/8 ring-pub-danger/20'} ${anim}`} role="alert">
      <Icon size={17} className={`mt-0.5 shrink-0 ${isWait ? 'text-pub-warn' : 'text-pub-danger'}`} aria-hidden="true" />
      <div className="leading-relaxed text-pub-ink">
        {isQuota ? (spentLine(quota) || m.text || 'You’ve used today’s allowance.') : m.text}
      </div>
    </div>
  )
}

function Thinking({ text }: { text: string }) {
  return (
    <div className="pub-fade flex items-center gap-3" aria-live="polite">
      <span className="pub-dots inline-flex items-center gap-1" aria-hidden="true"><span /><span /><span /></span>
      <span className="pub-shimmer-text text-[14px] font-medium">{text}</span>
    </div>
  )
}

/** Waiting for a place: where the visitor stands, and that it starts on its own. */
function InLine({ line }: { line: LineSpot }) {
  const ahead = line.place - 1
  return (
    <div className="pub-fade flex items-start gap-3.5 rounded-2xl bg-pub-surface px-4 py-3.5 ring-1 ring-pub-line" aria-live="polite">
      <span className="flex h-10 min-w-10 shrink-0 items-center justify-center rounded-full bg-pub-accent-soft px-2 text-[16px] font-semibold tabular-nums text-pub-accent-text"
        aria-hidden="true">{line.place}</span>
      <div className="min-w-0 pt-0.5">
        <div className="text-[14px] font-semibold text-pub-ink">{placeText(line.place)}</div>
        <div className="mt-0.5 text-[13px] leading-relaxed text-pub-soft">
          Lots of people are talking to our agents right now. Your reply starts on its own when a place
          frees up{ahead > 0 ? ` (${ahead} ${ahead === 1 ? 'person is' : 'people are'} ahead of you)` : ''}. Keep this page open.
        </div>
      </div>
    </div>
  )
}

const LIVE_STEPS = 4

/** The turn running now: its steps so far (the last few, live), then the
 *  reply as it's written and what the agent is doing. */
function LiveSteps() {
  const steps = useStore((s) => s.steps)
  if (!steps.length) return null
  const earlier = steps.length - LIVE_STEPS
  return (
    <div className="mb-4">
      {earlier > 0 && (
        <p className="mb-2 pl-5 text-[12px] text-pub-faint">
          {earlier === 1 ? '1 earlier step' : `${earlier} earlier steps`}
        </p>
      )}
      <StepTrail steps={steps.slice(-LIVE_STEPS)} live />
    </div>
  )
}

function Draft() {
  const draft = useStore((s) => s.draft)
  const busy = useStore((s) => s.busy)
  const activity = useStore((s) => s.activity)
  const line = useStore((s) => s.line)
  if (!busy) return null
  if (line) return <InLine line={line} />
  if (!draft) return <div><LiveSteps /><Thinking text={activity || 'Thinking…'} /></div>
  const tool = activity && !/^(Writing|Finishing)…$/.test(activity)
  return (
    <div>
      <LiveSteps />
      <PublicMarkdown text={draft} className="pub-streaming" />
      {tool && <div className="mt-3"><Thinking text={activity} /></div>}
    </div>
  )
}

function NextSteps() {
  const steps = useStore((s) => s.nextSteps)
  const busy = useStore((s) => s.busy)
  if (busy || !steps.length) return null
  return (
    <div className="pub-rise flex flex-wrap gap-2" style={{ animationDelay: '120ms' }}>
      {steps.map((s) => (
        <button key={s.label} type="button" onClick={() => send(s.action)}
          className="inline-flex items-center gap-1.5 rounded-full bg-pub-surface px-3.5 py-1.5 text-[13px] font-medium text-pub-ink ring-1 ring-pub-line transition hover:bg-pub-hover hover:ring-pub-accent/40">
          {s.label}
          <ArrowUpRight size={13} className="text-pub-faint" aria-hidden="true" />
        </button>
      ))}
    </div>
  )
}

// ── Empty and waiting ──

function Empty() {
  const page = useStore((s) => s.page)
  const name = useStore((s) => s.me?.name || '')
  const title = page?.title || 'Agent'
  const starters = (page?.starters || []).filter(Boolean).slice(0, 4)
  return (
    <div className="flex min-h-full flex-col items-center justify-center py-10 text-center">
      <Avatar name={title} size={60} className="pub-pop" />
      <h2 className="pub-rise mt-5 text-2xl font-semibold tracking-tight text-balance" style={{ animationDelay: '60ms' }}>
        {name ? `Hi ${name}, how can I help?` : 'How can I help?'}
      </h2>
      {page?.welcome && (
        <div className="pub-rise mt-3 max-w-lg text-[15px] text-pub-soft" style={{ animationDelay: '120ms' }}>
          <PublicMarkdown text={page.welcome} />
        </div>
      )}
      {starters.length > 0 && (
        <div className="mt-8 grid w-full max-w-2xl gap-2.5 sm:grid-cols-2">
          {starters.map((s, i) => (
            <button key={i} type="button" onClick={() => send(s)}
              className="pub-rise group flex items-start justify-between gap-3 rounded-2xl bg-pub-surface p-4 text-left text-[14px] leading-snug text-pub-ink shadow-sm ring-1 ring-pub-line transition hover:-translate-y-0.5 hover:shadow-[var(--pub-shadow)] hover:ring-pub-accent/40"
              style={{ animationDelay: `${160 + i * 50}ms` }}>
              <span>{s}</span>
              <ArrowUpRight size={16} className="mt-0.5 shrink-0 text-pub-faint transition group-hover:text-pub-accent-text" aria-hidden="true" />
            </button>
          ))}
        </div>
      )}
      <AppCards />
    </div>
  )
}

function Waking() {
  const title = useStore((s) => s.page?.title || 'Agent')
  return (
    <div className="flex min-h-full flex-col items-center justify-center py-10 text-center" role="status">
      <Avatar name={title} size={64} className="pub-breathe" />
      <p className="mt-6 text-lg font-semibold">Waking up {title}…</p>
      <p className="mt-1 text-sm text-pub-soft">This takes a few seconds.</p>
    </div>
  )
}

function Skeleton() {
  return (
    <div className="space-y-8 py-6" aria-label="Loading the conversation">
      <div className="ml-auto h-10 w-2/5 pub-skeleton rounded-[22px]" />
      <div className="space-y-2.5"><div className="pub-skeleton h-4 w-11/12" /><div className="pub-skeleton h-4 w-4/5" /><div className="pub-skeleton h-4 w-3/5" /></div>
      <div className="ml-auto h-10 w-1/3 pub-skeleton rounded-[22px]" />
    </div>
  )
}

// ── The page ──

export function Chat() {
  const messages = useStore((s) => s.messages)
  const draft = useStore((s) => s.draft)
  const busy = useStore((s) => s.busy)
  const steps = useStore((s) => s.steps)
  const conn = useStore((s) => s.conn)
  const waking = useStore((s) => s.waking)
  const replaying = useStore((s) => s.replaying)
  const filesOn = useStore((s) => !!s.page?.files)
  const title = useStore((s) => s.page?.title || 'Agent')
  const [menu, setMenu] = useState(false)
  const [dragging, setDragging] = useState(false)
  // The agent's questions and approval cards, docked above the message box.
  useAskPoll(!PREVIEW)
  const [away, setAway] = useState(false)
  const scroller = useRef<HTMLDivElement | null>(null)
  const pinned = useRef(true)
  const closeMenu = useCallback(() => setMenu(false), [])

  const toBottom = (smooth = false) => {
    const el = scroller.current
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: smooth ? 'smooth' : 'auto' })
  }

  // Follow the conversation while the visitor is at the end of it; a message
  // of their own always brings them back.
  const last = messages[messages.length - 1]
  useLayoutEffect(() => {
    if (last?.role === 'user') pinned.current = true
    if (pinned.current) toBottom()
  }, [messages.length, last?.role, draft, busy, steps.length])

  // The conversation's box shrinks (a question docks above the message box,
  // a phone's keyboard opens): a visitor at the end stays there.
  useEffect(() => {
    const el = scroller.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(() => { if (pinned.current) el.scrollTo({ top: el.scrollHeight }) })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const onScroll = () => {
    const el = scroller.current
    if (!el) return
    const gap = el.scrollHeight - el.scrollTop - el.clientHeight
    pinned.current = gap < 80
    setAway(gap > 320)
  }

  // Files dropped anywhere on the page.
  useEffect(() => {
    if (!filesOn) return
    let depth = 0
    const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types || []).includes('Files')
    const enter = (e: DragEvent) => { if (!hasFiles(e)) return; e.preventDefault(); depth += 1; setDragging(true) }
    const over = (e: DragEvent) => { if (hasFiles(e)) e.preventDefault() }
    const leave = (e: DragEvent) => { if (!hasFiles(e)) return; depth = Math.max(0, depth - 1); if (!depth) setDragging(false) }
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return
      e.preventDefault()
      depth = 0
      setDragging(false)
      if (e.dataTransfer?.files.length) addFiles(e.dataTransfer.files)
    }
    window.addEventListener('dragenter', enter)
    window.addEventListener('dragover', over)
    window.addEventListener('dragleave', leave)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragenter', enter)
      window.removeEventListener('dragover', over)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('drop', drop)
    }
  }, [filesOn])

  const showWaking = waking && conn !== 'open' && !messages.length
  const showSkeleton = !showWaking && replaying && !messages.length
  const showEmpty = !showWaking && !showSkeleton && !messages.length && !busy

  return (
    <div className="flex h-full flex-col bg-pub-bg">
      <Header onMenu={() => setMenu(true)} />

      <div className="relative min-h-0 flex-1">
        {conn === 'reconnecting' && (
          <div className="pub-fade pointer-events-none absolute inset-x-0 top-3 z-10 flex justify-center">
            <span className="inline-flex items-center gap-2 rounded-full bg-pub-surface px-3.5 py-1.5 text-xs font-medium text-pub-soft shadow-[var(--pub-shadow)] ring-1 ring-pub-line">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-pub-warn" aria-hidden="true" />
              Connection lost — reconnecting…
            </span>
          </div>
        )}
        <div ref={scroller} onScroll={onScroll} className={`pub-scroll h-full overflow-y-auto ${showEmpty || showWaking ? 'pub-aura' : ''}`}>
          <div className="mx-auto flex min-h-full max-w-3xl flex-col px-4 pt-6 pb-8 sm:px-6">
            {showWaking && <Waking />}
            {showSkeleton && <Skeleton />}
            {showEmpty && <Empty />}
            {!showWaking && (messages.length > 0 || busy) && (
              <div className="space-y-7">
                {/* Messages that arrive while the page is open rise in; a replay (r…) doesn't. */}
                {messages.map((m) => <Message key={m.id} m={m} fresh={!m.id.startsWith('r')} />)}
                <Draft />
                <NextSteps />
              </div>
            )}
          </div>
        </div>
        {away && (
          <button type="button" onClick={() => { pinned.current = true; toBottom(true) }}
            className="pub-rise absolute bottom-3 left-1/2 z-10 inline-flex -translate-x-1/2 items-center gap-1.5 rounded-full bg-pub-surface px-3.5 py-2 text-xs font-semibold text-pub-ink shadow-[var(--pub-shadow)] ring-1 ring-pub-line hover:bg-pub-raised">
            <ArrowDown size={14} aria-hidden="true" /> Latest
          </button>
        )}
      </div>

      <div className="mx-auto w-full max-w-3xl shrink-0 px-3 pb-[max(.75rem,env(safe-area-inset-bottom))] sm:px-6">
        <RememberedNote onOpen={() => setMenu(true)} />
        <AccountNeededCard />
        <InstallCard />
        <AskDock />
        <Composer />
        <PrivacyLine className="mt-2 mb-0.5" hideAfter={10_000} />
      </div>

      {dragging && (
        <div className="pub-fade pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-pub-bg/70 p-6 backdrop-blur-sm">
          <div className="flex w-full max-w-md flex-col items-center gap-3 rounded-[28px] border-2 border-dashed border-pub-accent/60 bg-pub-surface/90 px-8 py-12 text-center shadow-[var(--pub-shadow)]">
            <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-pub-accent-soft text-pub-accent-text"><Upload size={22} /></span>
            <p className="text-lg font-semibold">Drop to send to {title}</p>
            <p className="text-sm text-pub-soft">Documents, spreadsheets, pictures and videos — up to 25 MB each.</p>
          </div>
        </div>
      )}

      <Drawer open={menu} onClose={closeMenu} />
    </div>
  )
}
