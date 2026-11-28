import { memo, useEffect, useMemo, useRef, useState } from 'react'
import Markdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  AlertTriangle, ArrowLeft, Bookmark, Check, ChevronDown, ChevronRight, CircleDot, CircleStop, CornerDownRight,
  FileText, Globe, History, Info, Loader2, Megaphone, MessageCircleQuestion, MessageSquareText, PanelRightOpen,
  RefreshCw, ScrollText, Send, Sparkles, Trash2, Users, Wrench, X,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { useChatStore } from '../../../stores/chatStore'
import {
  LIVE_HELPER, LIVE_TEAM, channelName, continuableTeam, currentTeam, fmtAgo, fmtElapsed, fmtTokens, helperTone,
  teamRuns, transcriptKey, useTeamStore,
  type BoardEntry, type HelperState, type TeamHelper, type TeamRun, type TeamStep, type TranscriptItem,
} from '../../../stores/teamStore'
import { AgentPicture } from '../AgentPicture'
import { untrustedUrlTransform } from '../../../utils/untrustedContent'
import { FOCUS } from '../queue/QueueButton'

// Team up (captain_claw/team_up.py) in the chat: the card in the transcript
// where the agent offered the team, the pill in the conversation bar while it
// works, and the Team panel docked beside the chat — every helper live, and
// the person still talking to the agent in the composer next to it.

// ── Small pieces ───────────────────────────────────────────────────────────

/** react-markdown's props without its `node` (not a DOM attribute). */
function domProps<T extends { node?: unknown }>(props: T): Omit<T, 'node'> {
  const rest = { ...props }
  delete rest.node
  return rest
}

const TEAM_MD: Components = {
  a: (props) => <a {...domProps(props)} target="_blank" rel="noreferrer" />,
  // A wide table scrolls inside its card instead of widening the panel.
  table: (props) => <div className="crew-md-table"><table {...domProps(props)} /></div>,
}

/** What a helper wrote, as markdown (tables too). Helpers read the web and
 *  files, so their text is treated as someone else's: links open in a new
 *  tab, and nothing in it makes this browser fetch anything. */
const TeamMarkdown = memo(function TeamMarkdown({ text }: { text: string }) {
  return (
    <div className="fd-file-markdown crew-md team-md min-w-0">
      <Markdown remarkPlugins={[remarkGfm]} urlTransform={untrustedUrlTransform} components={TEAM_MD}>{text}</Markdown>
    </div>
  )
})

function useNow(on: boolean, ms = 1000): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!on) return
    const t = setInterval(() => setNow(Date.now()), ms)
    return () => clearInterval(t)
  }, [on, ms])
  return now
}

function elapsedOf(team: TeamRun, now: number): number {
  if (!team.started_at) return 0
  const end = LIVE_TEAM.includes(team.state) ? now / 1000 : team.ended_at || now / 1000
  return end - team.started_at
}

const TEAM_LOOK: Record<TeamRun['state'], { label: string; cls: string }> = {
  proposed: { label: 'Waiting for you', cls: 'bg-violet-500/12 text-violet-700 dark:text-violet-300' },
  running: { label: 'Working', cls: 'bg-violet-500/12 text-violet-700 dark:text-violet-300' },
  finishing: { label: 'Handing over', cls: 'bg-sky-500/12 text-sky-700 dark:text-sky-300' },
  done: { label: 'Done', cls: 'bg-emerald-500/12 text-emerald-700 dark:text-emerald-300' },
  stopped: { label: 'Stopped', cls: 'bg-zinc-800 text-zinc-400' },
  dismissed: { label: 'Not used', cls: 'bg-zinc-800 text-zinc-400' },
  failed: { label: 'Failed', cls: 'bg-red-500/12 text-red-700 dark:text-red-300' },
}

const HELPER_LOOK: Record<HelperState, string> = {
  waiting: 'Waiting', working: 'Working', stopping: 'Stopping', done: 'Done', failed: 'Failed', stopped: 'Stopped',
}

function helperLabel(h: TeamHelper): string {
  if (h.state !== 'stopped') return HELPER_LOOK[h.state]
  if (h.stopped_by === 'budget') return 'Stopped at the budget'
  if (h.stopped_by === 'restart') return 'Stopped by a restart'
  return 'Stopped'
}

const RUN_DOT: Record<TeamRun['state'], string> = {
  proposed: 'bg-violet-400', running: 'bg-violet-500 animate-pulse', finishing: 'bg-sky-500 animate-pulse',
  done: 'bg-emerald-500', stopped: 'bg-zinc-500', dismissed: 'bg-zinc-600', failed: 'bg-red-500',
}

/** The team's closing line: what happened to the results. */
function teamNote(team: TeamRun, agentName: string): string {
  if (team.state === 'stopped' && team.note.includes('work so far')) {
    return `Stopped by you · the work so far went to ${agentName}`
  }
  return team.note ? team.note.charAt(0).toUpperCase() + team.note.slice(1) : ''
}

function ChannelChip({ channel }: { channel: string }) {
  return (
    <span data-team-channel={channel}
      className="mr-1.5 inline-flex items-center gap-1 rounded-full bg-zinc-800 px-1.5 py-px align-[1px] text-[10px] font-medium text-zinc-300">
      <Send className="h-2.5 w-2.5" /> {channelName(channel)}
    </span>
  )
}

function StateChip({ team }: { team: TeamRun }) {
  const look = TEAM_LOOK[team.state]
  const live = team.state === 'running' || team.state === 'finishing'
  return (
    <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${look.cls}`}>
      {live && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-current" />}
      {look.label}
    </span>
  )
}

function HelperStateIcon({ state, className = 'h-3.5 w-3.5' }: { state: HelperState; className?: string }) {
  if (state === 'working' || state === 'waiting') return <Loader2 className={`${className} animate-spin text-violet-500`} />
  if (state === 'stopping') return <Loader2 className={`${className} animate-spin text-zinc-500`} />
  if (state === 'done') return <Check className={`${className} text-emerald-500`} />
  if (state === 'failed') return <AlertTriangle className={`${className} text-red-500`} />
  return <CircleStop className={`${className} text-zinc-500`} />
}

/** A helper's face: the agent's own picture, ringed in the helper's colour,
 *  with its number. */
function HelperAvatar({ agentId, agentName, index, size = 'md', dim = false, live = false }: {
  agentId: string; agentName: string; index: number; size?: 'sm' | 'md'; dim?: boolean; live?: boolean
}) {
  const tone = helperTone(index)
  const box = size === 'sm' ? 'h-7 w-7 text-[9px] tracking-tight' : 'h-8 w-8 text-[11px]'
  return (
    <span className="relative shrink-0">
      <span className={`relative flex ${box} items-center justify-center overflow-hidden rounded-full bg-[var(--fd-accent-soft)] font-semibold text-[var(--fd-accent-text)] ring-2 ${tone.ring} ${dim ? 'opacity-60' : ''}`}>
        <AgentPicture agentId={agentId} name={agentName} size="sm" dim={dim} />
      </span>
      <span className={`absolute -bottom-1 -right-1 flex h-3.5 min-w-[14px] items-center justify-center rounded-full px-[3px] text-[9px] font-bold leading-none text-white ring-2 ring-zinc-950 ${tone.dot}`}>
        {index + 1}
      </span>
      {live && <span className={`absolute -left-0.5 -top-0.5 h-2 w-2 animate-ping rounded-full ${tone.dot} opacity-60`} />}
    </span>
  )
}

function UsageMeter({ team, compact = false }: { team: TeamRun; compact?: boolean }) {
  if (team.budget <= 0) {
    // No budget cap (for now): the tokens so far, without a bar.
    return compact ? (
      <span className="mr-auto font-mono text-xs tabular-nums text-zinc-500" title="Tokens so far" data-team-tokens>
        {fmtTokens(team.used)} tokens
      </span>
    ) : (
      <div className="flex items-center justify-between text-[11px] text-zinc-500" data-team-tokens>
        <span>Tokens so far</span>
        <span className="font-mono tabular-nums text-zinc-400">{fmtTokens(team.used)}</span>
      </div>
    )
  }
  const pct = Math.min(100, (team.used / team.budget) * 100)
  const tone = pct >= 100 ? 'bg-red-500' : pct >= 80 ? 'bg-amber-500' : 'bg-violet-500'
  return (
    <div className={compact ? 'min-w-[90px] flex-1' : ''} title={`${fmtTokens(team.used)} of ${fmtTokens(team.budget)} tokens`}>
      {!compact && (
        <div className="mb-1 flex items-center justify-between text-[11px] text-zinc-500">
          <span>Budget</span>
          <span className="font-mono tabular-nums">
            {fmtTokens(team.used)} / {fmtTokens(team.budget)}
          </span>
        </div>
      )}
      <div className="h-1.5 overflow-hidden rounded-full bg-zinc-800">
        <div className={`h-full rounded-full transition-[width] duration-700 ease-out ${tone}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  )
}

const STEP_ICON: Record<string, typeof Wrench> = {
  tool: Wrench, narration: Sparkles, file: FileText, tell: Megaphone, note: Info, llm: CircleDot,
  post: MessageSquareText, ask: MessageCircleQuestion, answer: CornerDownRight, remember: Bookmark,
}
const BOARD_STEP = new Set(['post', 'ask', 'answer', 'remember'])

function StepLine({ step, fresh }: { step: TeamStep; fresh?: boolean }) {
  const Icon = STEP_ICON[step.kind] ?? Info
  const tell = step.kind === 'tell'
  return (
    <li className={`flex items-start gap-2 text-xs leading-relaxed ${fresh ? 'fd-rise' : ''} ${
      step.kind === 'narration' ? 'italic text-zinc-400' : tell ? 'text-violet-700 dark:text-violet-300'
        : BOARD_STEP.has(step.kind) ? 'text-sky-700 dark:text-sky-300' : step.kind === 'note' ? 'text-zinc-500' : 'text-zinc-300'
    }`}>
      <Icon className={`mt-[3px] h-3 w-3 shrink-0 ${tell ? 'text-violet-500' : BOARD_STEP.has(step.kind) ? 'text-sky-500' : 'text-zinc-600'}`} />
      <span className="min-w-0 break-words">{tell ? <><span className="font-medium">From the agent:</span> {step.text}</> : step.text}</span>
    </li>
  )
}

// ── The card in the transcript ─────────────────────────────────────────────

export function TeamCard({ sessionKey, teamId, title, agentId, agentName }: {
  sessionKey: string; teamId: string; title: string; agentId: string; agentName: string
}) {
  const team = useTeamStore((s) => s.byKey[sessionKey]?.[teamId])
  const removed = useTeamStore((s) => (s.removed[sessionKey] ?? []).includes(teamId))
  const panelOpen = useTeamStore((s) => s.panel?.key === sessionKey && s.panel.teamId === teamId)
  const openPanel = useTeamStore((s) => s.openPanel)
  const closePanel = useTeamStore((s) => s.closePanel)
  const { teamAction, teamAlone } = useChatStore(useShallow((s) => ({ teamAction: s.teamAction, teamAlone: s.teamAlone })))
  const live = !!team && (team.state === 'running' || team.state === 'finishing')
  const now = useNow(live)

  if (!team) {
    return (
      <div className="my-3 flex items-center gap-2 rounded-2xl border border-zinc-800 bg-zinc-900/30 px-4 py-3 text-xs text-zinc-500">
        <Users className="h-4 w-4 text-zinc-600" />
        <span className="min-w-0 truncate">Team up · <span className="text-zinc-300">{title}</span> — {removed
          ? 'removed from the team history.' : 'its details went with an agent restart.'}</span>
      </div>
    )
  }

  if (team.state === 'dismissed') {
    return (
      <div className="my-2 flex items-center gap-2 px-1 text-xs text-zinc-500">
        <Users className="h-3.5 w-3.5 text-zinc-600" />
        <span className="min-w-0 truncate">Team up offered for <span className="text-zinc-400">{team.title}</span> — {agentName} does it alone.</span>
      </div>
    )
  }

  const working = team.helpers.filter((h) => LIVE_HELPER.includes(h.state)).length
  const done = team.helpers.filter((h) => h.state === 'done').length
  const proposed = team.state === 'proposed'
  const pending = team.pending

  return (
    <div
      data-team-card={team.id}
      className={`fd-rise my-3 overflow-hidden rounded-2xl border shadow-sm transition-colors ${
        proposed ? 'border-violet-500/35 bg-gradient-to-b from-violet-500/[0.07] to-zinc-900/40'
          : live ? 'border-violet-500/25 bg-zinc-900/50' : 'border-zinc-800 bg-zinc-900/40'
      }`}
    >
      {live && (
        <div className="relative h-0.5 overflow-hidden bg-violet-500/10">
          <div className="fm-running-bar absolute inset-y-0 w-1/3 bg-gradient-to-r from-transparent via-violet-500 to-transparent" />
        </div>
      )}

      <div className="flex items-start gap-3 px-4 pt-3.5">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-500/15 text-violet-600 dark:text-violet-300">
          <Users className="h-[18px] w-[18px]" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-violet-600 dark:text-violet-300">Team up</span>
            <StateChip team={team} />
          </div>
          <div className="mt-0.5 text-[15px] font-semibold leading-snug text-zinc-100">{team.title}</div>
          <div className="mt-0.5 text-xs text-zinc-500">
            {channelName(team.channel) && <ChannelChip channel={team.channel} />}
            {proposed
              ? <>{team.helpers.length} helpers — copies of {agentName}, working side by side</>
              : <>{team.helpers.length} helpers · {fmtElapsed(elapsedOf(team, now))} · <span className="font-mono tabular-nums">{fmtTokens(team.used)}</span> tokens
                {team.board.length > 0 && <> · {team.board.length} on the board</>}</>}
          </div>
        </div>
      </div>

      <ul className="mt-3 space-y-0.5 px-2.5">
        {team.helpers.map((h, i) => (
          <li key={h.id} className="flex items-start gap-3 rounded-xl px-2 py-2 transition-colors hover:bg-zinc-800/40">
            <HelperAvatar agentId={agentId} agentName={agentName} index={i} size="sm"
              dim={h.state === 'stopped' || h.state === 'failed'} />
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2">
                <span className={`text-[13px] font-semibold ${helperTone(i).text}`}>{h.name}</span>
                {!proposed && <HelperStateIcon state={h.state} className="h-3 w-3" />}
                {team.browser_holder === h.id && LIVE_HELPER.includes(h.state) && (
                  <Globe className="h-3 w-3 text-sky-500" aria-label="Holds the browser" />
                )}
                {!proposed && h.tokens > 0 && (
                  <span className="ml-auto shrink-0 font-mono text-[11px] tabular-nums text-zinc-500">{fmtTokens(h.tokens)}</span>
                )}
              </div>
              {proposed ? (
                <p className="mt-0.5 line-clamp-2 text-xs leading-relaxed text-zinc-400">{h.goal}</p>
              ) : (
                <p key={h.last} className="fd-fade mt-0.5 truncate text-xs text-zinc-500">
                  {LIVE_HELPER.includes(h.state) ? (h.last || 'Getting started…')
                    : h.state === 'done' ? 'Done — result handed to ' + agentName
                    : h.state === 'failed' ? (h.error || 'Failed')
                    : h.partial ? `Stopped · its work so far ${LIVE_TEAM.includes(team.state) ? 'goes' : 'went'} to ${agentName}`
                    : `Stopped${h.stopped_by === 'budget' ? ' at the budget' : ''}`}
                </p>
              )}
            </div>
          </li>
        ))}
      </ul>

      {team.error && (
        <div className="mx-4 mt-2 flex items-start gap-2 rounded-lg bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{team.error}</span>
        </div>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-zinc-800/70 px-4 py-3">
        {proposed ? (
          <>
            <p className="w-full text-[11px] leading-relaxed text-zinc-500 sm:w-auto sm:min-w-[180px] sm:flex-1">
              They work in the background — keep chatting with {agentName} meanwhile.
              {team.budget > 0 && <> Up to {fmtTokens(team.budget)} tokens.</>}
            </p>
            <span className="flex-1 sm:hidden" />
            <button
              onClick={() => teamAlone(sessionKey, team.id)}
              disabled={!!pending}
              className={`h-9 rounded-full px-3.5 text-[13px] font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-50 ${FOCUS}`}
            >
              Do it alone
            </button>
            <button
              onClick={() => { teamAction(sessionKey, team.id, 'start'); openPanel(sessionKey, team.id) }}
              disabled={!!pending}
              data-team-start
              className={`flex h-9 items-center gap-1.5 rounded-full bg-violet-600 px-4 text-[13px] font-semibold text-white shadow-sm shadow-violet-900/30 transition-all hover:bg-violet-500 active:scale-[0.98] disabled:opacity-60 ${FOCUS}`}
            >
              {pending === 'start' ? <Loader2 className="h-4 w-4 animate-spin" /> : <Users className="h-4 w-4" />}
              Team up
            </button>
          </>
        ) : (
          <>
            {live ? <UsageMeter team={team} compact /> : (
              <span className="mr-auto text-xs text-zinc-500">
                {team.state === 'done' ? `${done} of ${team.helpers.length} done · results went to ${agentName}`
                  : teamNote(team, agentName) || TEAM_LOOK[team.state].label}
              </span>
            )}
            <button
              onClick={() => (panelOpen ? closePanel() : openPanel(sessionKey, team.id))}
              className={`flex h-8 items-center gap-1.5 rounded-full border border-zinc-700 px-3 text-xs font-medium text-zinc-300 transition-colors hover:border-zinc-600 hover:bg-zinc-800 ${FOCUS}`}
            >
              <PanelRightOpen className="h-3.5 w-3.5" />
              {panelOpen ? 'Hide details' : live ? (working > 0 ? `Watch ${working} live` : 'Watch live') : 'Details'}
            </button>
            {team.state === 'running' && (
              <button
                onClick={() => teamAction(sessionKey, team.id, 'stop')}
                disabled={pending === 'stop'}
                className={`flex h-8 items-center gap-1.5 rounded-full px-3 text-xs font-medium text-zinc-500 transition-colors hover:bg-red-500/10 hover:text-red-600 dark:hover:text-red-400 disabled:opacity-50 ${FOCUS}`}
              >
                <CircleStop className="h-3.5 w-3.5" />
                Stop all
              </button>
            )}
          </>
        )}
      </div>
    </div>
  )
}

// ── The pill in the conversation bar ───────────────────────────────────────

// ── Sending a finished team more work (Send to team) ───────────────────────

/** The composer's second send button: shown while the Team panel shows a
 *  finished team. What is written goes to that team, and the same helpers
 *  take it on (team_up.continue_team). */
export function SendToTeamButton({ sessionKey, onSend, disabled = false, variant = 'simple' }: {
  sessionKey: string; onSend: () => void; disabled?: boolean; variant?: 'simple' | 'classic'
}) {
  const team = useTeamStore((s) => continuableTeam(s, sessionKey))
  if (!team) return null
  const sending = team.pending === 'continue'
  const title = `Send to the team “${team.title}”: the same ${team.helpers.length} helpers continue (⌥Enter)`
  return (
    <button
      onClick={onSend}
      disabled={disabled || sending}
      title={title}
      aria-label={title}
      data-send-to-team={team.id}
      className={`flex shrink-0 items-center gap-1.5 border font-medium transition-colors ${FOCUS} ${
        variant === 'simple' ? 'h-9 rounded-xl px-2.5 text-sm' : 'h-[38px] rounded-lg px-2.5 text-xs'} ${
        'border-violet-500/50 bg-violet-500/10 text-violet-700 hover:bg-violet-500/20 dark:text-violet-200 disabled:border-zinc-700 disabled:bg-transparent disabled:text-zinc-500'}`}
    >
      {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Users className="h-4 w-4" />}
      <span className={variant === 'simple' ? 'hidden sm:inline' : ''}>To team</span>
    </button>
  )
}

/** A follow-up sent to a team, where it was sent in the chat: what was
 *  asked, and how that round is going. */
export function TeamFollowUp({ sessionKey, teamId, title, text, round, agentName }: {
  sessionKey: string; teamId: string; title: string; text: string; round: number; agentName: string
}) {
  const team = useTeamStore((s) => s.byKey[sessionKey]?.[teamId])
  const openPanel = useTeamStore((s) => s.openPanel)
  const current = !!team && team.rounds.length === round
  const live = current && (team!.state === 'running' || team!.state === 'finishing')
  const working = team ? team.helpers.filter((h) => LIVE_HELPER.includes(h.state)).length : 0
  const status = !team ? 'This team is no longer in the history.'
    : !current ? 'Done'
    : team.state === 'finishing' ? `Handing the results to ${agentName}`
    : live ? `${working} helper${working === 1 ? '' : 's'} working`
    : team.state === 'done' ? `Done · results went to ${agentName}`
    : teamNote(team, agentName) || TEAM_LOOK[team.state].label
  return (
    <div className="my-3 flex justify-end" data-team-follow-up={teamId}>
      <div className="max-w-[85%] rounded-2xl rounded-br-md border border-violet-500/30 bg-violet-500/[0.07] px-4 py-3">
        <div className="mb-1 flex min-w-0 items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-violet-700 dark:text-violet-300">
          <Users className="h-3.5 w-3.5 shrink-0" />
          <span className="shrink-0">To the team</span>
          <span className="truncate font-medium normal-case tracking-normal text-zinc-400">· {team?.title || title}</span>
        </div>
        <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-zinc-200">{text}</p>
        <div className="mt-2 flex items-center gap-2 text-[11px] text-zinc-500">
          {live && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-violet-500" />}
          <span className="min-w-0 truncate">{status}</span>
          {team && (
            <button
              onClick={() => openPanel(sessionKey, teamId)}
              className={`ml-auto flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 font-medium text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 ${FOCUS}`}
            >
              <PanelRightOpen className="h-3 w-3" /> {live ? 'Watch' : 'Details'}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

export function TeamPill({ sessionKey, compact = false }: { sessionKey: string; compact?: boolean }) {
  const team = useTeamStore((s) => currentTeam(s.byKey[sessionKey]))
  const runs = useTeamStore(useShallow((s) => teamRuns(s.byKey[sessionKey])))
  const panel = useTeamStore((s) => s.panel)
  const openPanel = useTeamStore((s) => s.openPanel)
  const closePanel = useTeamStore((s) => s.closePanel)
  if (!team) {
    // Nothing working or just done: the way back to earlier runs.
    if (!runs.length) return null
    const shown = panel?.key === sessionKey
    const title = shown ? 'Hide the team runs' : `Team runs in this chat: ${runs.length}`
    return (
      <button
        onClick={() => (shown ? closePanel() : openPanel(sessionKey, runs[0].id))}
        title={title}
        aria-label={title}
        aria-pressed={shown}
        data-team-history
        className={`flex shrink-0 items-center gap-1.5 rounded-full border font-medium transition-colors ${
          compact ? 'mr-1 h-7 px-2 text-xs' : 'mr-1.5 h-9 px-2.5 text-[13px] wide:px-3'} ${FOCUS} ${
          shown ? 'border-violet-500/40 bg-violet-600/15 text-violet-700 dark:text-violet-200'
            : 'border-zinc-800 text-zinc-400 hover:border-zinc-700 hover:bg-zinc-800 hover:text-zinc-200'
        }`}
      >
        <History className="h-3.5 w-3.5" />
        <span className={compact ? '' : 'hidden wide:inline'}>Teams</span>
        <span className="text-[12px] tabular-nums text-zinc-500">{runs.length}</span>
      </button>
    )
  }
  const open = panel?.key === sessionKey && panel.teamId === team.id
  const working = team.helpers.filter((h) => LIVE_HELPER.includes(h.state)).length
  const live = team.state === 'running' || team.state === 'finishing'
  const label = team.state === 'proposed' ? 'offered'
    : team.state === 'finishing' ? 'handing over'
    : live ? `${working} working`
    : TEAM_LOOK[team.state].label.toLowerCase()
  const title = open ? 'Hide the team' : `Team: ${team.title} · ${label}`
  return (
    <button
      onClick={() => (open ? closePanel() : openPanel(sessionKey, team.id))}
      title={title}
      aria-label={title}
      aria-pressed={open}
      data-team-pill
      className={`flex shrink-0 items-center gap-2 rounded-full border font-medium transition-colors ${
        compact ? 'mr-1 h-7 px-2 text-xs' : 'mr-1.5 h-9 px-2.5 text-[13px] wide:px-3'} ${FOCUS} ${
        open ? 'border-violet-500/40 bg-violet-600/15 text-violet-700 dark:text-violet-200'
          : live ? 'border-violet-500/30 text-zinc-200 hover:bg-zinc-800'
          : 'border-zinc-700 text-zinc-300 hover:border-zinc-600 hover:bg-zinc-800'
      }`}
    >
      <span className="flex -space-x-1">
        {team.helpers.slice(0, 4).map((h, i) => (
          <span key={h.id} className={`h-3 w-3 rounded-full ring-2 ring-zinc-950 ${helperTone(i).dot} ${
            h.state === 'working' ? 'animate-pulse' : h.state === 'stopped' || h.state === 'failed' ? 'opacity-40' : ''
          }`} />
        ))}
      </span>
      <span className={compact ? '' : 'hidden wide:inline'}>Team</span>
      <span className={`text-[12px] tabular-nums ${live ? 'text-violet-600 dark:text-violet-300' : 'text-zinc-500'}`}>{label}</span>
    </button>
  )
}

// ── The run picker (the panel's title) ─────────────────────────────────────

function RunPicker({ sessionKey, team, agentName }: { sessionKey: string; team: TeamRun; agentName: string }) {
  const runs = useTeamStore(useShallow((s) => teamRuns(s.byKey[sessionKey])))
  const openPanel = useTeamStore((s) => s.openPanel)
  const teamAction = useChatStore((s) => s.teamAction)
  const [open, setOpen] = useState(false)
  const [confirm, setConfirm] = useState('')
  const box = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const close = () => { setOpen(false); setConfirm('') }
    const onDown = (e: PointerEvent) => { if (box.current && !box.current.contains(e.target as Node)) close() }
    // Esc closes the list before the panel (the panel skips a handled key).
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); close() } }
    document.addEventListener('pointerdown', onDown)
    window.addEventListener('keydown', onKey, true)
    return () => {
      document.removeEventListener('pointerdown', onDown)
      window.removeEventListener('keydown', onKey, true)
    }
  }, [open])

  const at = runs.findIndex((r) => r.id === team.id)
  return (
    <div ref={box} className="min-w-0">
      <button
        onClick={() => { setOpen((o) => !o); setConfirm('') }}
        aria-haspopup="listbox"
        aria-expanded={open}
        title="Team runs in this chat"
        data-run-picker
        className={`group -mx-1 flex max-w-full items-center gap-1.5 rounded-md px-1 py-0.5 text-left transition-colors hover:bg-zinc-800/70 ${FOCUS}`}
      >
        <span className="truncate text-sm font-semibold text-zinc-100">{team.title}</span>
        {runs.length > 1 && (
          <span className="shrink-0 rounded-full bg-zinc-800 px-1.5 text-[10px] font-medium leading-4 tabular-nums text-zinc-400">
            {at + 1} of {runs.length}
          </span>
        )}
        <ChevronDown className={`h-3.5 w-3.5 shrink-0 text-zinc-500 transition-transform group-hover:text-zinc-300 ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div
          role="listbox"
          aria-label="Team runs in this chat"
          className="absolute inset-x-3 top-[calc(100%-0.375rem)] z-30 overflow-hidden rounded-xl border border-zinc-700/80 bg-zinc-900 shadow-xl shadow-black/30 animate-[fd-pop_0.16s_cubic-bezier(0.2,0.8,0.2,1)_both] motion-reduce:animate-none"
        >
          <div className="flex items-center justify-between px-3 pb-1 pt-2.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            <span>Team runs in this chat</span>
            <span className="tabular-nums">{runs.length}</span>
          </div>
          <ul className="max-h-[min(420px,55vh)] overflow-y-auto pb-1.5">
            {runs.map((r) => {
              const current = r.id === team.id
              const working = r.state === 'running' || r.state === 'finishing'
              const ago = fmtAgo(r.ended_at || r.started_at || r.created_at)
              if (confirm === r.id) {
                return (
                  <li key={r.id} className="mx-1.5 my-1 rounded-lg border border-red-500/25 bg-red-500/10 px-2.5 py-2 fd-fade" data-run-confirm={r.id}>
                    <p className="truncate text-xs font-medium text-zinc-100">Remove “{r.title}”?</p>
                    <p className="mt-0.5 text-[11px] leading-relaxed text-zinc-400">
                      Its card, results and the helpers’ transcripts go. {agentName}’s reply stays in the chat.
                    </p>
                    <div className="mt-2 flex justify-end gap-1.5">
                      <button onClick={() => setConfirm('')}
                        className={`h-7 rounded-full px-2.5 text-xs font-medium text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 ${FOCUS}`}>
                        Keep
                      </button>
                      <button
                        onClick={() => { teamAction(sessionKey, r.id, 'remove'); setConfirm('') }}
                        data-run-remove-confirm
                        className={`flex h-7 items-center gap-1 rounded-full bg-red-600 px-3 text-xs font-semibold text-white hover:bg-red-500 ${FOCUS}`}
                      >
                        <Trash2 className="h-3 w-3" /> Remove
                      </button>
                    </div>
                  </li>
                )
              }
              return (
                <li key={r.id} className="group/run relative">
                  <button
                    role="option"
                    aria-selected={current}
                    onClick={() => { openPanel(sessionKey, r.id); setOpen(false) }}
                    data-run={r.id}
                    className={`flex w-full items-center gap-2.5 px-3 py-2 pr-11 text-left transition-colors hover:bg-zinc-800/70 ${FOCUS} ${
                      current ? 'bg-violet-500/10' : ''}`}
                  >
                    <span className={`h-2 w-2 shrink-0 rounded-full ${RUN_DOT[r.state]}`} />
                    <span className="min-w-0 flex-1">
                      <span className={`block truncate text-[13px] ${current ? 'font-semibold text-zinc-100' : 'text-zinc-200'}`}>{r.title}</span>
                      <span className="block truncate text-[11px] text-zinc-500">
                        {TEAM_LOOK[r.state].label} · {r.helpers.length} helper{r.helpers.length === 1 ? '' : 's'}
                        {r.used > 0 && <> · {fmtTokens(r.used)} tokens</>}{ago && <> · {ago}</>}
                      </span>
                    </span>
                    {current && <Check className="h-3.5 w-3.5 shrink-0 text-violet-600 dark:text-violet-300" />}
                  </button>
                  {!working && (
                    <button
                      onClick={() => setConfirm(r.id)}
                      title="Remove from the history"
                      aria-label={`Remove ${r.title} from the history`}
                      data-run-remove={r.id}
                      disabled={r.pending === 'remove'}
                      className={`absolute right-2 top-1/2 -translate-y-1/2 rounded-md p-1.5 text-zinc-500 transition hover:bg-red-500/10 hover:text-red-500 [@media(hover:hover)]:opacity-0 group-hover/run:opacity-100 focus-visible:opacity-100 disabled:opacity-40 ${FOCUS}`}
                    >
                      {r.pending === 'remove' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Trash2 className="h-3.5 w-3.5" />}
                    </button>
                  )}
                </li>
              )
            })}
          </ul>
        </div>
      )}
      {team.error && <p className="mt-1 text-[11px] text-red-500">{team.error}</p>}
    </div>
  )
}

// ── The panel beside the chat ──────────────────────────────────────────────

export function TeamPanel({ sessionKey, agentId, agentName, phone = false }: {
  sessionKey: string; agentId: string; agentName: string; phone?: boolean
}) {
  const panel = useTeamStore((s) => s.panel)
  const team = useTeamStore((s) => (s.panel && s.panel.key === sessionKey ? s.byKey[sessionKey]?.[s.panel.teamId] : undefined))
  const closePanel = useTeamStore((s) => s.closePanel)
  const teamAction = useChatStore((s) => s.teamAction)
  const [tab, setTab] = useState<'helpers' | 'board' | 'timeline'>('helpers')
  const [reading, setReading] = useState<{ teamId: string; helperId: string } | null>(null)
  const live = !!team && (team.state === 'running' || team.state === 'finishing')
  const now = useNow(live)
  const readingHelper = team && reading?.teamId === team.id ? team.helpers.find((h) => h.id === reading.helperId) : undefined

  // Esc closes the transcript first, then the panel (unless a dialog has the key).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || e.defaultPrevented) return
      if (reading) setReading(null)
      else closePanel()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [closePanel, reading])

  if (!panel || panel.key !== sessionKey || !team) return null

  return (
    <aside
      data-team-panel={team.id}
      className={`fd-drawer flex min-h-0 flex-col bg-zinc-950/95 ${phone ? 'w-full' : 'w-[400px] max-w-[45%] shrink-0 border-l border-zinc-800'}`}
      aria-label={`Team: ${team.title}`}
    >
      <div className="relative flex items-start gap-2.5 border-b border-zinc-800 px-4 pb-3 pt-3.5">
        {phone && (
          <button onClick={closePanel} className={`-ml-1 rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 ${FOCUS}`} aria-label="Back to the chat">
            <ArrowLeft className="h-4 w-4" />
          </button>
        )}
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-violet-500/15 text-violet-600 dark:text-violet-300">
          <Users className="h-4 w-4" />
        </div>
        <div className="min-w-0 flex-1">
          <RunPicker sessionKey={sessionKey} team={team} agentName={agentName} />
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-zinc-500">
            <StateChip team={team} />
            {team.started_at > 0 && <span className="font-mono tabular-nums">{fmtElapsed(elapsedOf(team, now))}</span>}
            <span>· {team.helpers.length} copies of {agentName}</span>
            {channelName(team.channel) && <ChannelChip channel={team.channel} />}
          </div>
        </div>
        {!phone && (
          <button onClick={closePanel} className={`rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 ${FOCUS}`} aria-label="Close the team panel">
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {team.state !== 'proposed' && (
        <div className="border-b border-zinc-800/70 px-4 py-3">
          <UsageMeter team={team} />
          {team.warned && team.budget > 0 && team.state === 'running' && (
            <p className="mt-1.5 text-[11px] text-amber-700 dark:text-amber-300">Close to the budget — helpers will be asked to wrap up.</p>
          )}
          {team.note && !live && <p className="mt-1.5 text-[11px] text-zinc-500">{teamNote(team, agentName)}</p>}
        </div>
      )}

      <div className="flex items-center gap-1 border-b border-zinc-800/70 px-3 py-1.5">
        {(['helpers', 'board', 'timeline'] as const).map((t) => {
          const openAsks = t === 'board' ? team.board.filter((e) => e.kind === 'ask' && !e.answered).length : 0
          return (
            <button
              key={t}
              onClick={() => setTab(t)}
              data-team-tab={t}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${FOCUS} ${
                tab === t ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-300'
              }`}
            >
              {t === 'helpers' ? 'Helpers' : t === 'board' ? 'Board' : 'Timeline'}
              {t === 'board' && team.board.length > 0 && (
                <span className={`min-w-[16px] rounded-full px-1 text-center text-[10px] font-semibold leading-4 tabular-nums ${
                  openAsks ? 'bg-sky-500/20 text-sky-700 dark:text-sky-300' : 'bg-zinc-700/60 text-zinc-300'
                }`}>{team.board.length}</span>
              )}
            </button>
          )
        })}
        {team.state === 'running' && (
          <button
            onClick={() => teamAction(sessionKey, team.id, 'stop')}
            disabled={team.pending === 'stop'}
            className={`ml-auto flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-medium text-zinc-500 transition-colors hover:bg-red-500/10 hover:text-red-600 dark:hover:text-red-400 disabled:opacity-50 ${FOCUS}`}
          >
            <CircleStop className="h-3.5 w-3.5" />
            Stop all
          </button>
        )}
      </div>

      <div className={`min-h-0 flex-1 ${tab === 'helpers' && !readingHelper ? 'overflow-y-auto' : 'flex flex-col'}`}>
        {readingHelper ? (
          <TranscriptView team={team} helper={readingHelper} index={team.helpers.indexOf(readingHelper)}
            sessionKey={sessionKey} agentId={agentId} agentName={agentName} onBack={() => setReading(null)} />
        ) : tab === 'board' ? (
          <BoardView team={team} live={live} agentName={agentName} />
        ) : tab === 'helpers' ? (
          <div className="space-y-3 p-3">
            {team.rounds.length > 0 && (() => {
              const last = team.rounds[team.rounds.length - 1]
              return (
                <div className="rounded-xl border border-violet-500/25 bg-violet-500/[0.06] px-3 py-2.5" data-team-round={last.n}>
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold text-violet-700 dark:text-violet-300">
                    <CornerDownRight className="h-3 w-3" />
                    Follow-up {last.n} · from {last.by === 'person' ? 'you' : agentName}
                    <span className="ml-auto font-normal text-zinc-500">{fmtAgo(last.at)}</span>
                  </div>
                  <p className="mt-1 line-clamp-4 whitespace-pre-wrap text-xs leading-relaxed text-zinc-300">{last.text}</p>
                  {team.rounds.length > 1 && (
                    <p className="mt-1 text-[10px] text-zinc-500">
                      {team.rounds.length - 1} earlier follow-up{team.rounds.length > 2 ? 's' : ''} — each helper’s transcript has them all.
                    </p>
                  )}
                </div>
              )
            })()}
            {team.helpers.map((h, i) => (
              <HelperCard key={h.id} team={team} helper={h} index={i} sessionKey={sessionKey}
                agentId={agentId} agentName={agentName}
                onTranscript={() => setReading({ teamId: team.id, helperId: h.id })} />
            ))}
            {team.state === 'finishing' && (
              <div className="flex items-center gap-2 rounded-xl border border-sky-500/25 bg-sky-500/10 px-3 py-2.5 text-xs text-sky-700 dark:text-sky-300">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Handing the results to {agentName}, who writes you one reply.
              </div>
            )}
          </div>
        ) : (
          <Timeline team={team} live={live} />
        )}
      </div>

      <div className="border-t border-zinc-800/70 px-4 py-2.5 text-[11px] leading-relaxed text-zinc-500">
        {live && channelName(team.channel) ? <>Started from {channelName(team.channel)}. Keep talking to {agentName} there or here — the results go back to {channelName(team.channel)}.</>
          : live ? <>Keep talking to {agentName} in the chat — it sees the team’s progress and can steer or stop a helper.</>
          : team.state === 'proposed' ? <>Tap Team up on the card to start them.</>
          : team.state === 'stopped' && team.helpers.some((h) => h.partial)
            ? <>You stopped the team. {agentName} got each helper’s work so far and answered in the chat.</>
          : team.from_record ? <>Rebuilt from {agentName}’s record of this team. Each helper’s transcript is still here.</>
          : channelName(team.channel) && team.state === 'done' ? <>{agentName}’s reply went to {channelName(team.channel)} and is in this chat too.</>
          : <>Helpers changed nothing outside {agentName}; anything to send or book is up to {agentName}, with you.</>}
        {['done', 'stopped', 'failed'].includes(team.state) && !phone && (
          <p className="mt-1 flex items-center gap-1 text-violet-700 dark:text-violet-300" data-team-continue-hint>
            <Users className="h-3 w-3 shrink-0" />
            <span>More for this team? Write in the box and press <b className="font-semibold">To team</b> (⌥Enter): the same helpers continue.</span>
          </p>
        )}
      </div>
      {/* On a phone the panel covers the chat box: its own, to send this team more. */}
      {phone && ['done', 'stopped', 'failed'].includes(team.state) && (
        <TeamContinueBox sessionKey={sessionKey} team={team} />
      )}
    </aside>
  )
}

function TeamContinueBox({ sessionKey, team }: { sessionKey: string; team: TeamRun }) {
  const teamContinue = useChatStore((s) => s.teamContinue)
  const [text, setText] = useState('')
  const sending = team.pending === 'continue'
  const send = () => {
    if (!text.trim() || sending) return
    teamContinue(sessionKey, team.id, text.trim())
    setText('')
  }
  return (
    <div className="flex items-end gap-2 border-t border-zinc-800 px-3 py-2.5" data-team-continue-box>
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={1}
        placeholder="More for this team…"
        aria-label={`More work for the team ${team.title}`}
        className="block max-h-28 min-h-[38px] min-w-0 flex-1 resize-none rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-base text-zinc-200 placeholder-zinc-600 focus:border-violet-500/50 focus:outline-none"
        style={{ height: 'auto', overflow: 'hidden' }}
        onInput={(e) => {
          const el = e.currentTarget
          el.style.height = 'auto'
          el.style.height = Math.min(el.scrollHeight, 112) + 'px'
        }}
      />
      <button
        onClick={send}
        disabled={!text.trim() || sending}
        data-send-to-team={team.id}
        aria-label={`Send to the team ${team.title}`}
        className={`flex h-[38px] shrink-0 items-center gap-1.5 rounded-lg border border-violet-500/50 bg-violet-500/10 px-3 text-sm font-medium text-violet-700 hover:bg-violet-500/20 disabled:border-zinc-700 disabled:bg-transparent disabled:text-zinc-500 dark:text-violet-200 ${FOCUS}`}
      >
        {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Users className="h-4 w-4" />}
        To team
      </button>
    </div>
  )
}

function HelperCard({ team, helper: h, index, sessionKey, agentId, agentName, onTranscript }: {
  team: TeamRun; helper: TeamHelper; index: number; sessionKey: string; agentId: string; agentName: string
  onTranscript: () => void
}) {
  const teamAction = useChatStore((s) => s.teamAction)
  const [allSteps, setAllSteps] = useState(false)
  const [goalOpen, setGoalOpen] = useState(false)
  const [resultOpen, setResultOpen] = useState(false)
  const tone = helperTone(index)
  const live = LIVE_HELPER.includes(h.state)
  const steps = useMemo(() => h.steps.filter((s) => s.kind !== 'llm'), [h.steps])
  const shown = allSteps ? steps : steps.slice(-6)
  const lastLlm = live && h.steps.length > 0 && h.steps[h.steps.length - 1].kind === 'llm'

  return (
    <div
      data-helper={h.id}
      className={`rounded-xl border bg-zinc-900/40 transition-colors ${
        live ? 'border-zinc-700/80' : h.state === 'done' ? 'border-emerald-500/20' : 'border-zinc-800'
      }`}
    >
      <div className="flex items-center gap-2.5 px-3 pt-3">
        <HelperAvatar agentId={agentId} agentName={agentName} index={index} live={h.state === 'working'}
          dim={h.state === 'stopped' || h.state === 'failed'} />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            <span className={`truncate text-[13px] font-semibold ${tone.text}`}>{h.name}</span>
            {team.browser_holder === h.id && live && (
              <span className="flex items-center gap-0.5 rounded-full bg-sky-500/12 px-1.5 text-[10px] font-medium text-sky-700 dark:text-sky-300">
                <Globe className="h-2.5 w-2.5" /> browser
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
            <HelperStateIcon state={h.state} className="h-3 w-3" />
            <span>{helperLabel(h)}</span>
            <span>·</span>
            <span className="font-mono tabular-nums">{fmtTokens(h.tokens)}</span>
            {h.tool_count > 0 && <><span>·</span><span>{h.tool_count} tool{h.tool_count === 1 ? '' : 's'}</span></>}
          </div>
        </div>
        {(h.state === 'working' || h.state === 'waiting') && team.state === 'running' && (
          <button
            onClick={() => teamAction(sessionKey, team.id, 'stop', h.id)}
            title={`Stop ${h.name}`}
            aria-label={`Stop ${h.name}`}
            className={`rounded-lg p-1.5 text-zinc-600 transition-colors hover:bg-red-500/10 hover:text-red-500 ${FOCUS}`}
          >
            <CircleStop className="h-4 w-4" />
          </button>
        )}
      </div>

      <button
        onClick={() => setGoalOpen((o) => !o)}
        className={`mx-3 mt-2 block w-[calc(100%-1.5rem)] rounded-md text-left text-xs leading-relaxed text-zinc-400 ${goalOpen ? '' : 'line-clamp-2'} ${FOCUS}`}
        title={goalOpen ? 'Show less' : 'Show the whole part'}
      >
        {h.goal}
      </button>

      {shown.length > 0 && (
        <ul className="mx-3 mt-2.5 space-y-1.5 border-l border-zinc-800 pl-2.5">
          {steps.length > shown.length && !allSteps && (
            <li>
              <button onClick={() => setAllSteps(true)} className="text-[11px] text-zinc-500 hover:text-zinc-300">
                {steps.length - shown.length} earlier step{steps.length - shown.length === 1 ? '' : 's'}…
              </button>
            </li>
          )}
          {/* Stable keys: only a step that just arrived mounts (and rises in). */}
          {shown.map((s, i) => (
            <StepLine key={`${s.t}-${s.kind}-${steps.length - shown.length + i}`} step={s} fresh />
          ))}
        </ul>
      )}

      {live && (
        <div className="mx-3 mt-2.5 overflow-hidden rounded-lg">
          {h.draft ? (
            <div className="bg-zinc-800/40 px-2.5 py-2">
              <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                <Loader2 className="h-2.5 w-2.5 animate-spin" /> Writing its result
              </div>
              <p className="fd-fade-bottom line-clamp-3 whitespace-pre-wrap text-xs text-zinc-400">{h.draft.slice(-300)}</p>
            </div>
          ) : (
            <div className="flex items-center gap-2 px-0.5 py-1 text-[11px] text-zinc-500">
              <span className="fd-shimmer h-1.5 w-16 rounded-full" />
              {lastLlm ? 'Thinking…' : h.state === 'stopping' ? 'Stopping…' : 'Working…'}
            </div>
          )}
        </div>
      )}

      {h.state === 'done' && h.result && (
        <div className="mx-3 mt-2.5">
          <button
            onClick={() => setResultOpen((o) => !o)}
            className={`flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-300 ${FOCUS}`}
          >
            {resultOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
            Result
          </button>
          <div
            onClick={resultOpen ? undefined : () => setResultOpen(true)}
            data-helper-result
            className={`mt-1 rounded-lg bg-zinc-800/40 px-2.5 py-2 ${
              resultOpen ? 'max-h-[60vh] overflow-y-auto' : 'fd-fade-bottom max-h-32 cursor-pointer overflow-hidden'
            }`}
          >
            <TeamMarkdown text={h.result} />
          </div>
        </div>
      )}

      {h.partial && (h.state === 'stopped' || h.state === 'failed') && (
        <div className="mx-3 mt-2.5 flex items-start gap-1.5 rounded-lg bg-zinc-800/40 px-2.5 py-2 text-xs text-zinc-400" data-helper-partial>
          <CornerDownRight className="mt-0.5 h-3 w-3 shrink-0 text-zinc-500" />
          <span>Stopped before its result — its work so far {LIVE_TEAM.includes(team.state) ? 'goes' : 'went'} to {agentName}. The transcript has all of it.</span>
        </div>
      )}

      {h.error && h.state === 'failed' && (
        <div className="mx-3 mt-2.5 flex items-start gap-1.5 rounded-lg bg-red-500/10 px-2.5 py-2 text-xs text-red-700 dark:text-red-300">
          <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" /> {h.error}
        </div>
      )}

      {h.files.length > 0 && (
        <div className="mx-3 mt-2.5 flex flex-wrap gap-1.5">
          {h.files.slice(-6).map((f) => (
            <span key={f} className="flex max-w-full items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900/60 px-1.5 py-0.5 text-[11px] text-zinc-400">
              <FileText className="h-3 w-3 shrink-0" />
              <span className="truncate">{f.split('/').pop()}</span>
            </span>
          ))}
        </div>
      )}

      <div className="flex items-center gap-3 px-3 pb-2.5 pt-2 text-[11px] text-zinc-600">
        <span className="min-w-0 flex-1 truncate">
          {[h.step_count > 0 ? `${h.step_count} step${h.step_count === 1 ? '' : 's'}` : '', h.model.split('/').pop()]
            .filter(Boolean).join(' · ')}
        </span>
        {allSteps && steps.length > 6 && (
          <button onClick={() => setAllSteps(false)} className="text-zinc-500 hover:text-zinc-300">Fewer</button>
        )}
        {(h.session_id || live) && (
          <button
            onClick={onTranscript}
            data-transcript={h.id}
            className={`flex items-center gap-1 rounded-md px-1.5 py-0.5 font-medium text-zinc-500 transition-colors hover:bg-zinc-800 hover:text-zinc-200 ${FOCUS}`}
          >
            <ScrollText className="h-3 w-3" /> Transcript
          </button>
        )}
      </div>
    </div>
  )
}

// ── A helper's transcript (its own session, read-only) ────────────────────

function TranscriptView({ team, helper: h, index, sessionKey, agentId, agentName, onBack }: {
  team: TeamRun; helper: TeamHelper; index: number; sessionKey: string; agentId: string; agentName: string
  onBack: () => void
}) {
  const teamTranscript = useChatStore((s) => s.teamTranscript)
  const data = useTeamStore((s) => s.transcripts[transcriptKey(sessionKey, team.id, h.id)])
  const live = LIVE_HELPER.includes(h.state)
  const tone = helperTone(index)
  const items = data?.items ?? []
  const { boxRef, onScroll } = useFollow(items.length, true)

  // Read it on open, and again every few seconds while the helper works.
  useEffect(() => {
    teamTranscript(sessionKey, team.id, h.id)
    if (!live) return
    const t = setInterval(() => teamTranscript(sessionKey, team.id, h.id), 4000)
    return () => clearInterval(t)
  }, [teamTranscript, sessionKey, team.id, h.id, live])

  return (
    <div className="flex min-h-0 flex-1 flex-col" data-transcript-view={h.id}>
      <div className="flex items-center gap-2.5 border-b border-zinc-800/70 px-3 py-2">
        <button onClick={onBack} className={`rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 ${FOCUS}`} aria-label="Back to the helpers">
          <ArrowLeft className="h-4 w-4" />
        </button>
        <HelperAvatar agentId={agentId} agentName={agentName} index={index} size="sm" live={h.state === 'working'} />
        <div className="min-w-0 flex-1">
          <div className={`truncate text-[13px] font-semibold ${tone.text}`}>{h.name} · transcript</div>
          <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
            <HelperStateIcon state={h.state} className="h-3 w-3" /> {helperLabel(h)}
            {data && data.total > items.length && <span>· last {items.length} of {data.total}</span>}
          </div>
        </div>
        <button
          onClick={() => teamTranscript(sessionKey, team.id, h.id)}
          className={`rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 ${FOCUS}`}
          aria-label="Refresh the transcript" title="Refresh"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${data?.loading ? 'animate-spin' : ''}`} />
        </button>
      </div>
      <div ref={boxRef} onScroll={onScroll} className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3">
        {!data || (data.loading && items.length === 0) ? (
          <div className="space-y-2 pt-1">
            {[0, 1, 2].map((i) => <div key={i} className="fd-shimmer h-10 rounded-lg" />)}
          </div>
        ) : data.error && items.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-6 py-10 text-center">
            <ScrollText className="h-6 w-6 text-zinc-700" />
            <p className="mt-2 text-xs text-zinc-500">{data.error}</p>
          </div>
        ) : (
          items.map((item, i) => <TranscriptLine key={i} item={item} name={h.name} toneText={tone.text} />)
        )}
        {live && items.length > 0 && (
          <div className="flex items-center gap-2 px-1 py-1 text-[11px] text-zinc-500">
            <span className="fd-shimmer h-1.5 w-16 rounded-full" /> Still working…
          </div>
        )}
      </div>
    </div>
  )
}

function TranscriptLine({ item, name, toneText }: { item: TranscriptItem; name: string; toneText: string }) {
  const [open, setOpen] = useState(false)
  if (item.role === 'user') {
    const brief = item.kind === 'brief'
    return (
      <div className="rounded-lg border border-dashed border-zinc-800 px-2.5 py-2">
        <button onClick={() => setOpen((o) => !o)} className={`flex w-full items-center gap-1 text-left text-[10px] font-semibold uppercase tracking-wider text-zinc-500 ${FOCUS}`}>
          {open ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
          {brief ? 'Its part, as briefed' : 'Note from the runner'}
        </button>
        {open && <p className="mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-zinc-400">{item.text}</p>}
      </div>
    )
  }
  if (item.role === 'tool') {
    return (
      <div className="ml-4 rounded-lg bg-zinc-900/60 px-2.5 py-1.5">
        <button onClick={() => setOpen((o) => !o)} className={`flex w-full items-center gap-1.5 text-left text-[11px] text-zinc-500 ${FOCUS}`}>
          {open ? <ChevronDown className="h-3 w-3 shrink-0" /> : <ChevronRight className="h-3 w-3 shrink-0" />}
          <span className="font-mono text-zinc-400">{item.name || 'tool'}</span>
          <span className="truncate">{open ? '' : item.text.slice(0, 90)}</span>
        </button>
        {open && <p className="mt-1 max-h-64 overflow-y-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-zinc-400">{item.text}{item.cut ? ' …' : ''}</p>}
      </div>
    )
  }
  return (
    <div className="space-y-1.5">
      {item.text && (
        <div className="rounded-lg bg-zinc-800/40 px-2.5 py-2">
          <div className={`mb-0.5 text-[10px] font-semibold uppercase tracking-wider ${toneText}`}>{name}</div>
          <TeamMarkdown text={item.text} />
        </div>
      )}
      {(item.calls ?? []).map((c, i) => (
        <div key={i} className="ml-4 flex items-start gap-1.5 text-[11px] text-zinc-500">
          <Wrench className="mt-[2px] h-3 w-3 shrink-0 text-zinc-600" />
          <span className="min-w-0 break-words"><span className="font-mono text-zinc-300">{c.name}</span> <span className="font-mono">{c.args}</span></span>
        </div>
      ))}
    </div>
  )
}

// ── The board: what the helpers share and ask each other ──────────────────

function useFollow(count: number, live: boolean) {
  // Follows the newest entry while the team works, unless you scrolled up to read.
  const boxRef = useRef<HTMLDivElement | null>(null)
  const stick = useRef(true)
  useEffect(() => {
    const el = boxRef.current
    if (el && live && stick.current) el.scrollTop = el.scrollHeight
  }, [count, live])
  const onScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60
  }
  return { boxRef, onScroll }
}

function BoardView({ team, live, agentName }: { team: TeamRun; live: boolean; agentName: string }) {
  const { boxRef, onScroll } = useFollow(team.board.length, live)
  const indexOf = (who: string) => team.helpers.findIndex((h) => h.id === who)
  // Answers sit under their ask; everything else in the order it came.
  const answers = useMemo(() => {
    const m = new Map<number, BoardEntry[]>()
    for (const e of team.board) if (e.kind === 'answer' && e.ask_id) m.set(e.ask_id, [...(m.get(e.ask_id) ?? []), e])
    return m
  }, [team.board])
  const top = team.board.filter((e) => e.kind !== 'answer' || !e.ask_id || !team.board.some((a) => a.id === e.ask_id))
  const start = team.started_at || (team.board[0]?.t ?? 0)

  if (team.board.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-8 text-center">
        <MessageSquareText className="h-6 w-6 text-zinc-700" />
        <p className="mt-2 text-xs leading-relaxed text-zinc-500">
          {live ? 'Nothing shared yet. Findings, questions and notes to remember show here as the helpers post them.'
            : 'The helpers didn’t use the board.'}
        </p>
      </div>
    )
  }
  return (
    <div ref={boxRef} onScroll={onScroll} className="min-h-0 flex-1 space-y-2.5 overflow-y-auto p-3">
      {top.map((e) => (
        <BoardItem key={e.id} entry={e} answers={answers.get(e.id) ?? []} indexOf={indexOf}
          agentName={agentName} since={start} />
      ))}
    </div>
  )
}

function Author({ who, name, index, agentName }: { who: string; name: string; index: number; agentName: string }) {
  if (who === 'lead') {
    return <span className="font-semibold text-zinc-100">{agentName}</span>
  }
  const tone = helperTone(Math.max(0, index))
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={`h-2 w-2 rounded-full ${tone.dot}`} />
      <span className={`font-semibold ${tone.text}`}>{name}</span>
    </span>
  )
}

function BoardItem({ entry: e, answers, indexOf, agentName, since }: {
  entry: BoardEntry; answers: BoardEntry[]; indexOf: (who: string) => number; agentName: string; since: number
}) {
  const [open, setOpen] = useState(false)
  const long = e.text.length > 280
  const when = <span className="font-mono text-[10px] tabular-nums text-zinc-600">{fmtElapsed(Math.max(0, e.t - since))}</span>
  const body = (
    <div
      onClick={() => long && setOpen((o) => !o)}
      className={`mt-1 ${long ? 'cursor-pointer' : ''} ${long && !open ? 'fd-fade-bottom max-h-24 overflow-hidden' : ''}`}
    >
      <TeamMarkdown text={e.text} />
    </div>
  )

  if (e.kind === 'remember') {
    return (
      <div className="fd-rise rounded-xl border border-amber-500/25 bg-amber-500/[0.06] px-3 py-2.5">
        <div className="flex items-center gap-2 text-[11px]">
          <Bookmark className="h-3.5 w-3.5 text-amber-500" />
          <span className="font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-300">Worth remembering</span>
          <span className="text-zinc-500">·</span>
          <Author who={e.who} name={e.who_name} index={indexOf(e.who)} agentName={agentName} />
          <span className="ml-auto">{when}</span>
        </div>
        {body}
        <p className="mt-1 text-[10px] text-zinc-500">{agentName} decides after the team whether to keep it.</p>
      </div>
    )
  }

  if (e.kind === 'ask') {
    const to = e.to === 'lead' ? agentName : e.to === 'anyone' ? 'anyone' : e.to_name || e.to || ''
    const toIndex = e.to && e.to !== 'lead' && e.to !== 'anyone' ? indexOf(e.to) : -1
    return (
      <div className="fd-rise rounded-xl border border-sky-500/25 bg-sky-500/[0.05] px-3 py-2.5">
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <MessageCircleQuestion className="h-3.5 w-3.5 text-sky-500" />
          <Author who={e.who} name={e.who_name} index={indexOf(e.who)} agentName={agentName} />
          <span className="text-zinc-500">asks</span>
          {toIndex >= 0
            ? <Author who={e.to!} name={to} index={toIndex} agentName={agentName} />
            : <span className="font-semibold text-zinc-200">{to}</span>}
          <span className={`ml-auto rounded-full px-1.5 text-[10px] font-medium ${
            e.answered ? 'bg-emerald-500/12 text-emerald-700 dark:text-emerald-300' : 'bg-sky-500/15 text-sky-700 dark:text-sky-300'
          }`}>{e.answered ? 'Answered' : 'Open'}</span>
          {when}
        </div>
        {body}
        {answers.length > 0 && (
          <div className="mt-2 space-y-2 border-l-2 border-zinc-800 pl-2.5">
            {answers.map((a) => (
              <div key={a.id} className="fd-rise">
                <div className="flex items-center gap-1.5 text-[11px]">
                  <CornerDownRight className="h-3 w-3 text-zinc-500" />
                  <Author who={a.who} name={a.who_name} index={indexOf(a.who)} agentName={agentName} />
                  <span className="ml-auto font-mono text-[10px] tabular-nums text-zinc-600">{fmtElapsed(Math.max(0, a.t - since))}</span>
                </div>
                <div className="mt-0.5"><TeamMarkdown text={a.text} /></div>
              </div>
            ))}
          </div>
        )}
        {!e.answered && answers.length === 0 && (
          <div className="mt-2 flex items-center gap-1.5 text-[11px] text-zinc-500">
            <span className="fd-shimmer h-1.5 w-10 rounded-full" />
            {e.to === 'lead' ? `${agentName} is answering…` : 'Waiting for an answer'}
          </div>
        )}
      </div>
    )
  }

  // A post (or an answer whose ask scrolled off).
  return (
    <div className="fd-rise rounded-xl border border-zinc-800 bg-zinc-900/50 px-3 py-2.5">
      <div className="flex items-center gap-1.5 text-[11px]">
        {e.kind === 'answer' ? <CornerDownRight className="h-3.5 w-3.5 text-zinc-500" /> : <MessageSquareText className="h-3.5 w-3.5 text-zinc-500" />}
        <Author who={e.who} name={e.who_name} index={indexOf(e.who)} agentName={agentName} />
        <span className="ml-auto">{when}</span>
      </div>
      {e.title && <div className="mt-1 text-[13px] font-semibold leading-snug text-zinc-100">{e.title}</div>}
      {body}
    </div>
  )
}

function Timeline({ team, live }: { team: TeamRun; live: boolean }) {
  const rows = useMemo(() => {
    const out: Array<{ step: TeamStep; helper: TeamHelper; index: number }> = []
    team.helpers.forEach((helper, index) => {
      for (const step of helper.steps) if (step.kind !== 'llm') out.push({ step, helper, index })
    })
    return out.sort((a, b) => a.step.t - b.step.t)
  }, [team.helpers])
  // Follows the newest step while the team works, unless you scrolled up to read.
  const boxRef = useRef<HTMLDivElement | null>(null)
  const stick = useRef(true)
  useEffect(() => {
    const el = boxRef.current
    if (el && live && stick.current) el.scrollTop = el.scrollHeight
  }, [rows.length, live])
  const start = team.started_at || (rows[0]?.step.t ?? 0)

  if (rows.length === 0) {
    return <p className="p-6 text-center text-xs text-zinc-500">Nothing yet — steps show here as the helpers work.</p>
  }
  return (
    <div
      ref={boxRef}
      onScroll={(e) => {
        const el = e.currentTarget
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60
      }}
      className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
    >
      <ol className="space-y-2">
        {rows.map(({ step, helper, index }, i) => {
          const Icon = STEP_ICON[step.kind] ?? Info
          const tone = helperTone(index)
          return (
            <li key={`${helper.id}-${step.t}-${i}`} className="flex items-start gap-2.5 text-xs">
              <span className="w-10 shrink-0 pt-px text-right font-mono text-[10px] tabular-nums text-zinc-600">
                {fmtElapsed(Math.max(0, step.t - start))}
              </span>
              <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${tone.dot}`} />
              <div className="min-w-0 flex-1">
                <span className={`mr-1.5 font-semibold ${tone.text}`}>{helper.name}</span>
                <Icon className="mr-1 inline h-3 w-3 -translate-y-px text-zinc-600" />
                <span className={step.kind === 'narration' ? 'italic text-zinc-400' : step.kind === 'tell' ? 'text-violet-700 dark:text-violet-300' : 'text-zinc-300'}>
                  {step.kind === 'tell' ? `From the agent: ${step.text}` : step.text}
                </span>
              </div>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
