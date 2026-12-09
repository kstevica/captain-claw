import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import {
  ArrowLeft, BookCheck, BookOpen, Coins, Globe, GraduationCap, IdCard, Inbox, KeyRound, LayoutGrid, Loader2, LogOut,
  MessageSquare, Moon, MoreHorizontal, PencilLine, Play, Plug, Plus, RotateCcw, ShieldCheck, SlidersHorizontal, Smile, Sun, Users, Wallet, Zap,
} from 'lucide-react'
import { Button, Dialog, Notice, Segmented } from '../console/parts'
import { BrandMark } from '../common/BrandMark'
import { NotificationBell } from '../common/NotificationCenter'
import { AgentPicture } from '../agents/AgentPicture'
import { ChatPanel } from '../agents/ChatPanel'
import { PublicPanel } from '../publicAgents/PublicPanel'
import { LinePanel } from '../line/LinePanel'
import { KioskByokDialog } from '../layout/KioskByokDialog'
import { KioskAgentInstructionsDialog, KioskAgentSettingsDialog } from '../layout/KioskAgentDialogs'
import { KioskAgentPictureDialog } from '../layout/KioskAgentPicture'
import { KioskAgentRename } from '../layout/KioskAgentRename'
import { OnboardingDialog } from '../layout/OnboardingDialog'
import { AgentSetupDialog } from '../layout/AgentSetupDialog'
import type { SetupRequest } from '../layout/ArchetypeSpawnDialog'
import ConnectionsPage from '../../pages/ConnectionsPage'
import { ProfilePage } from '../../pages/ProfilePage'
import { getStudio, type Studio, type StudioAgent, type TrainingAllowance } from '../../services/studio'
import type { VisitorsCost } from '../../services/publicAgents'
import { useAuthStore, logoutUser } from '../../stores/authStore'
import { useAgentStore } from '../../stores/agentStore'
import { useByokStore } from '../../stores/byokStore'
import { useLessonInbox } from '../../stores/lessonInboxStore'
import { useIsMobile } from '../../hooks/useMediaQuery'
import { useChatStore, parseLaneKey } from '../../stores/chatStore'
import { useLineStore } from '../../stores/lineStore'
import { useProcessStore } from '../../stores/processStore'
import { useThemeStore } from '../../stores/themeStore'
import { initials } from '../../utils/initials'
import { NewPublicAgentDialog, type NewAgentResult } from './NewPublicAgentDialog'
import { CreatorPageCard, CreatorPageDialog } from './CreatorPageDialog'
import { VisitorsDataDialog } from './VisitorsDataDialog'

// ── Studio (creators mode, plan §5.4) ────────────────────────────────
//
// Where a creator who isn't an admin works: their agents down the left —
// public first, each with its picture, its page's state, visitors today and
// replies running — with "New public agent" at the top; on the right the
// picked agent's public console (PublicPanel: a private agent's is the
// "Make it public" card), its chat, or its Training — the kiosk's Onboarding
// (OnboardingDialog, inline): its documents, lessons, practice and exams, and
// passing it on as a template. Its ⋯ has its instructions and insights, and
// the lessons it noticed, waiting for a yes. Along the top, their use against
// their plan: public pages, replies at once, visitors today with the visitor
// pot, today's spend and their training allowance. The deck may let them
// open the full Captain from here (the kiosk, with a way back); otherwise
// Studio is all they see.
//
// A phone (and a narrow window) shows the list or one agent, with Back.

type View = 'page' | 'chat' | 'training'
type Panel = '' | 'inbox' | 'profile' | 'connections' | 'data'

const PICKED_KEY = 'fd:studio-agent'
const POLL_MS = 30_000

function readPicked(): string {
  try { return sessionStorage.getItem(PICKED_KEY) || '' } catch { return '' }
}

function writePicked(ref: string): void {
  try { sessionStorage.setItem(PICKED_KEY, ref) } catch { /* this page load only */ }
}

const fmt = (n: number) => n.toLocaleString()
/** Tokens, short: 1.5M, 350k. */
const fmtTokens = (n: number) => (n >= 1_000_000 ? `${(n / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`
  : n >= 1_000 ? `${Math.round(n / 1_000)}k` : String(n))
const usd = (n: number) => (n > 0 && n < 0.01 ? '<$0.01' : `$${n.toFixed(2)}`)

/** What visitors' turns cost (C8), in words: today and this week, at list prices. */
function costWords(c: VisitorsCost): string {
  const unpriced = c.week.unpriced_tokens ? `, and ${fmt(c.week.unpriced_tokens)} tokens on models with no price` : ''
  const own = c.week.own_usd ? `; ${usd(c.week.own_usd)} more on your own keys` : ''
  return `Visitors cost ${usd(c.today.usd)} today, ${usd(c.week.usd)} in the last 7 days${unpriced}${own}`
}

/** Whether visitors spent anything this week. */
const spent = (c?: VisitorsCost): c is VisitorsCost => !!c && (c.week.usd > 0 || c.week.unpriced_tokens > 0)

/** An agent's place in the list: its id, else (no id yet) its name on the deck. */
const keyOf = (a: StudioAgent) => a.ref || a.slug

/** A page's state, as the list and the agent's bar say it. */
function pageState(a: StudioAgent): { label: string; dot: string; text: string } {
  const p = a.public
  if (p?.taken_down) return { label: 'Taken down', dot: 'bg-red-500', text: 'text-red-700 dark:text-red-400' }
  if (!p || !p.on) return { label: 'Private', dot: 'bg-zinc-500', text: 'text-zinc-500' }
  if (p.held) return { label: 'Paused by the deck', dot: 'bg-amber-500', text: 'text-amber-700 dark:text-amber-400' }
  if (p.paused) return { label: 'Paused', dot: 'bg-amber-500', text: 'text-amber-700 dark:text-amber-400' }
  return { label: 'Public', dot: 'bg-emerald-500', text: 'text-emerald-700 dark:text-emerald-400' }
}

function AgentSquare({ a, size = 'md' }: { a: StudioAgent; size?: 'sm' | 'md' }) {
  const cls = size === 'md' ? 'h-10 w-10 rounded-xl text-sm' : 'h-8 w-8 rounded-[10px] text-xs'
  return (
    <span className={`relative flex shrink-0 items-center justify-center overflow-hidden font-semibold text-white shadow-sm ${cls}`}
      style={{ background: a.public?.accent || '#52525b' }} aria-hidden="true">
      {a.avatar_key ? <AgentPicture agentId={a.avatar_key} name={a.name} size={size} dim={a.status === 'stopped'} /> : initials(a.name)}
    </span>
  )
}

export function StudioLayout() {
  const [studio, setStudio] = useState<Studio | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState(readPicked)
  const [view, setView] = useState<View>('page')
  // Narrow screens: one agent instead of the list.
  const [detail, setDetail] = useState(false)
  const [creating, setCreating] = useState(false)
  const [editingPage, setEditingPage] = useState(false)
  const [panel, setPanel] = useState<Panel>('')
  // Way of working (documents to give it, or ones it keeps to read), from its Training.
  const [setupFor, setSetupFor] = useState<SetupRequest | null>(null)
  // Its instructions, insights & skills (the kiosk's dialog).
  const [instructionsFor, setInstructionsFor] = useState('')
  // Its model and key (the kiosk's Settings).
  const [settingsFor, setSettingsFor] = useState('')
  // Its name and its picture (the kiosk's Rename and Picture).
  const [renaming, setRenaming] = useState<StudioAgent | null>(null)
  const [picturing, setPicturing] = useState<StudioAgent | null>(null)
  const { isMobile: phone } = useIsMobile()
  const wsConnected = useAgentStore((s) => s.wsConnected)
  const fullCaptain = useAuthStore((s) => !!s.user?.studio?.full_captain)
  const byokOpen = useByokStore((s) => s.open)
  const lineUnread = useLineStore((s) => s.unread)
  const fetchProcesses = useProcessStore((s) => s.fetchProcesses)

  // Read again now (after a change here), and every POLL_MS while in view.
  const [tick, setTick] = useState(0)
  const reload = useCallback(() => setTick((n) => n + 1), [])
  useEffect(() => {
    let live = true
    const load = () => getStudio().then(
      (next) => { if (live) { setStudio(next); setError('') } },
      (e) => { if (live) setError(e instanceof Error ? e.message : 'Couldn’t load Studio') },
    )
    void load()
    const t = setInterval(() => { if (!document.hidden) void load() }, POLL_MS)
    return () => { live = false; clearInterval(t) }
  }, [tick])

  // The chat needs each agent's port: the process list, kept fresh as the kiosk does.
  useEffect(() => {
    void fetchProcesses()
    const t = setInterval(() => void fetchProcesses(), 10_000)
    return () => clearInterval(t)
  }, [fetchProcesses])

  const agents = useMemo(() => studio?.agents ?? [], [studio])
  const agent = agents.find((a) => keyOf(a) === picked) ?? agents[0] ?? null

  const pick = (a: StudioAgent, v?: View) => {
    setPicked(keyOf(a))
    writePicked(keyOf(a))
    if (v) setView(v)
    setDetail(true)
  }

  const made = (r: NewAgentResult) => {
    setCreating(false)
    setPicked(r.ref)
    writePicked(r.ref)
    // With documents (or Describe it's words) to read, its Training shows behind their reading.
    const toRead = r.files.length > 0 || !!r.instructions
    setView(toRead ? 'training' : r.public ? 'page' : 'chat')
    setDetail(true)
    if (toRead) setSetupFor({ slug: r.slug, name: r.name, role: '', files: r.files, instructions: r.instructions })
    reload()
  }

  if (!studio) {
    return (
      <div className="fd-shell flex h-[100dvh] flex-col items-center justify-center gap-3 text-sm text-zinc-500">
        {error ? (
          <>
            <p className="text-red-600 dark:text-red-400">{error}</p>
            <div className="flex gap-2">
              <Button icon={RotateCcw} onClick={reload}>Try again</Button>
              <Button variant="ghost" icon={LogOut} onClick={() => void logoutUser()}>Sign out</Button>
            </div>
          </>
        ) : <Loader2 className="h-5 w-5 animate-spin" />}
      </div>
    )
  }

  return (
    <div className="fd-shell flex h-[100dvh] flex-col overflow-hidden" data-testid="studio">
      <header className="flex h-14 shrink-0 items-center gap-1 border-b border-zinc-800 pl-4 pr-2">
        <div className="@container min-w-0 flex-1"><BrandMark connected={wsConnected} caption="Studio" compact /></div>
        <NotificationBell />
        <HeaderButton label="Inbox" onClick={() => setPanel('inbox')} badge={lineUnread}>
          <Inbox className="h-[18px] w-[18px]" />
        </HeaderButton>
        {fullCaptain && (
          <button type="button" onClick={() => useAuthStore.getState().setCaptainView(true)} data-testid="open-captain"
            title="Open full Captain — the deck’s usual layout, with a way back to Studio"
            className="ml-1 hidden items-center gap-1.5 rounded-xl border border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 hover:bg-zinc-800 sm:inline-flex">
            <LayoutGrid className="h-3.5 w-3.5" />Open full Captain
          </button>
        )}
        <AccountMenu fullCaptain={fullCaptain} onPanel={setPanel} />
      </header>

      {/* A narrow screen showing one agent gives it the room. */}
      <UsageStrip studio={studio} className={detail ? 'hidden lg:flex' : 'flex'} />
      {error && <div className="px-4 pt-2"><Notice tone="red">{error}</Notice></div>}

      <div className="flex min-h-0 flex-1">
        <aside className={`${detail ? 'hidden lg:flex' : 'flex'} w-full shrink-0 flex-col border-r border-zinc-800 lg:w-80`} aria-label="Your agents">
          <div className="space-y-2 p-3">
            <Button variant="primary" icon={Plus} className="w-full" onClick={() => setCreating(true)} data-testid="new-public-agent">
              New public agent
            </Button>
            {studio.page && <CreatorPageCard page={studio.page} onEdit={() => setEditingPage(true)} />}
          </div>
          <ul className="min-h-0 flex-1 space-y-0.5 overflow-y-auto px-2 pb-3">
            {agents.map((a) => {
              const st = pageState(a)
              const on = !!agent && keyOf(agent) === keyOf(a)
              const p = a.public
              return (
                <li key={keyOf(a)}>
                  <button type="button" onClick={() => pick(a)} aria-current={on ? 'true' : undefined} data-testid={`studio-agent-${a.slug}`}
                    className={`flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left transition-colors ${on ? 'bg-zinc-800/80' : 'hover:bg-zinc-900'}`}>
                    <AgentSquare a={a} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm font-medium text-zinc-100">{a.name}</span>
                      <span className="mt-0.5 flex min-w-0 items-center gap-1.5 text-[11px]">
                        <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${st.dot}`} />
                        <span className={`shrink-0 ${st.text}`}>{st.label}</span>
                        {a.status === 'asleep' && <span className="flex shrink-0 items-center gap-0.5 text-zinc-500"><Moon className="h-3 w-3" />asleep</span>}
                        {a.status === 'stopped' && <span className="shrink-0 text-zinc-500">· stopped</span>}
                      </span>
                    </span>
                    {p?.on && (
                      <span className="flex shrink-0 flex-col items-end gap-0.5 text-[11px] tabular-nums text-zinc-500">
                        <span title="Visitors today" className="flex items-center gap-1"><Users className="h-3 w-3" />{fmt(p.visitors_today)}</span>
                        {spent(p.visitors_cost) && (
                          <span title={costWords(p.visitors_cost)} data-testid="agent-visitors-cost" className="flex items-center gap-1">
                            <Wallet className="h-3 w-3" />{usd(p.visitors_cost.today.usd)}
                          </span>
                        )}
                        {p.replies.running > 0 && (
                          <span title={`Replying now${p.replies.waiting ? `, ${p.replies.waiting} waiting` : ''}`}
                            className="flex items-center gap-1 text-violet-600 dark:text-violet-400">
                            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-violet-500 motion-reduce:animate-none" />{p.replies.running}
                          </span>
                        )}
                      </span>
                    )}
                  </button>
                </li>
              )
            })}
          </ul>
        </aside>

        <section className={`${detail ? 'flex' : 'hidden lg:flex'} min-w-0 flex-1 flex-col`}>
          {agent ? (
            <>
              <div className="flex shrink-0 items-center gap-3 border-b border-zinc-800 px-3 py-2 sm:px-4">
                <button type="button" onClick={() => setDetail(false)} aria-label="Back to your agents" title="Your agents"
                  className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 lg:hidden">
                  <ArrowLeft className="h-4 w-4" />
                </button>
                <AgentSquare a={agent} size="sm" />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-semibold text-zinc-100">{agent.name}</div>
                  <div className="truncate text-[11px]">
                    <span className={pageState(agent).text}>{pageState(agent).label}</span>
                    {spent(agent.public?.visitors_cost) && agent.public && (
                      <span className="text-zinc-500" data-testid="visitors-cost-line"
                        title={costWords(agent.public.visitors_cost)}>
                        {' · '}Visitors cost {usd(agent.public.visitors_cost.today.usd)} today, {usd(agent.public.visitors_cost.week.usd)} this week
                      </span>
                    )}
                  </div>
                </div>
                <Segmented<View> label="Show" value={view} onChange={setView} options={[
                  { value: 'page', label: <span className="flex items-center gap-1.5"><Globe className="h-3.5 w-3.5" /><span className="hidden sm:inline">Public page</span></span> },
                  { value: 'chat', label: <span className="flex items-center gap-1.5"><MessageSquare className="h-3.5 w-3.5" /><span className="hidden sm:inline">Chat</span></span> },
                  { value: 'training', label: <span className="flex items-center gap-1.5" data-testid="training-tab"><GraduationCap className="h-3.5 w-3.5" /><span className="hidden sm:inline">Training</span></span> },
                ]} />
                {agent.runtime === 'process' && (
                  <AgentMenu agent={agent} onInstructions={() => setInstructionsFor(agent.slug)}
                    onTraining={() => setView('training')} onSettings={() => setSettingsFor(agent.slug)}
                    onRename={() => setRenaming(agent)} onPicture={() => setPicturing(agent)} />
                )}
              </div>
              <div className="flex min-h-0 flex-1 flex-col">
                {view === 'page'
                  ? (agent.ref
                    ? <PublicPanel key={agent.ref} agentRef={agent.ref} onChange={reload} readAgainOn={agent.name} />
                    : <div className="p-5"><Notice>This agent can’t have a page yet: start it once, then try again.</Notice></div>)
                  : view === 'training'
                    ? (agent.runtime === 'process'
                      ? <OnboardingDialog key={agent.slug} inline agent={{ slug: agent.slug, name: agent.name }} phone={phone}
                          onClose={() => setView('page')}
                          onSetup={(readDocs) => setSetupFor({ slug: agent.slug, name: agent.name, role: '', readDocs })} />
                      : <div className="p-5"><Notice>Train this agent in the full Captain.</Notice></div>)
                    : <StudioChat key={agent.slug} agent={agent} />}
              </div>
            </>
          ) : (
            <FirstAgent onNew={() => setCreating(true)} />
          )}
        </section>
      </div>

      {creating && <NewPublicAgentDialog studio={studio} onClose={() => setCreating(false)} onDone={made} />}
      {editingPage && studio.page && (
        <CreatorPageDialog page={studio.page} onClose={() => setEditingPage(false)}
          onSaved={(page) => { setStudio({ ...studio, page }); reload() }} />
      )}
      {panel === 'inbox' && (
        <Dialog title="Inbox" icon={Inbox} large onClose={() => setPanel('')}>
          <LinePanel onClose={() => setPanel('')} />
        </Dialog>
      )}
      {panel === 'profile' && <ProfileDialog onClose={() => setPanel('')} />}
      {panel === 'data' && <VisitorsDataDialog onClose={() => setPanel('')} />}
      {panel === 'connections' && (
        <Dialog title="Connections" icon={Plug} large onClose={() => setPanel('')}>
          <ConnectionsPage kiosk />
        </Dialog>
      )}
      {setupFor && <AgentSetupDialog agent={setupFor} onClose={() => { setSetupFor(null); reload() }} />}
      {instructionsFor && <StudioInstructions slug={instructionsFor} onClose={() => setInstructionsFor('')} />}
      {settingsFor && <StudioSettings slug={settingsFor} onClose={() => { setSettingsFor(''); reload() }} />}
      {renaming && (
        <KioskAgentRename agent={{ kind: 'process', name: renaming.name, key: renaming.slug }} pageNote={pageNameNote(renaming)}
          folder={false} onClose={() => { setRenaming(null); reload() }} />
      )}
      {picturing && (
        <KioskAgentPictureDialog agentId={picturing.avatar_key || `proc-${picturing.slug}`} agentName={picturing.name}
          hint={picturing.public ? 'Shown here and on its public page, to everyone who opens it.'
            : 'Shown here, and on its public page once it has one.'}
          onClose={() => { setPicturing(null); reload() }} />
      )}
      {byokOpen && <KioskByokDialog onClose={() => useByokStore.getState().close()} />}
    </div>
  )
}

// ── Usage against the plan ──

function UsageStrip({ studio, className = '' }: { studio: Studio; className?: string }) {
  const u = studio.usage
  const pot = u.pot
  const potLine = pot.exempt ? 'No visitor limit'
    : pot.byok ? 'On your own keys'
      : pot.messages.limit ? `${fmt(pot.messages.used)} / ${fmt(pot.messages.limit)} messages`
        : pot.tokens.limit ? `${fmt(pot.tokens.used)} / ${fmt(pot.tokens.limit)} tokens`
          : `${fmt(pot.messages.used)} messages`
  const potTone = pot.blocked || pot.busy ? 'amber' : 'zinc'
  return (
    <div className={`${className} shrink-0 gap-2 overflow-x-auto border-b border-zinc-800 px-3 py-2 sm:px-4`} role="list" aria-label="Your use today" data-testid="usage">
      <UsageTile icon={Globe} label="Public pages"
        value={<>{fmt(u.pages.public)}{u.pages.cap !== null && <span className="text-zinc-500"> / {fmt(u.pages.cap)}</span>}</>}
        sub={u.pages.cap === null ? 'No limit' : u.pages.public >= u.pages.cap ? 'All in use' : `${fmt(u.pages.cap - u.pages.public)} left`} />
      <UsageTile icon={Zap} label="Replies at once"
        value={<>{fmt(u.replies.running)}{u.replies.cap !== null && <span className="text-zinc-500"> / {fmt(u.replies.cap)}</span>}</>}
        sub={u.replies.waiting ? `${fmt(u.replies.waiting)} waiting` : 'Running now'} />
      <UsageTile icon={Users} label="Visitors today" value={fmt(u.visitors_today)}
        sub={pot.blocked ? 'Allowance spent until midnight UTC' : pot.busy ? 'The deck is busy today' : potLine} tone={potTone} />
      {u.visitors_cost && (
        <UsageTile icon={Wallet} label="Visitors cost today" value={usd(u.visitors_cost.today.usd)} title={costWords(u.visitors_cost)}
          sub={`${usd(u.visitors_cost.week.usd)} this week${u.visitors_cost.week.unpriced_tokens ? ' + unpriced' : ''}`} />
      )}
      <UsageTile icon={Coins} label="Spend today" value={`$${u.spend_today.usd.toFixed(2)}`}
        sub={u.spend_today.unpriced_tokens ? `+ ${fmt(u.spend_today.unpriced_tokens)} tokens unpriced` : studio.keys === 'byok' ? 'Some on your own keys' : 'At list prices'} />
      {u.training && <TrainingTile t={u.training} />}
    </div>
  )
}

/** What teaching their agents may still spend today: exams, practice, reading documents, drafting lessons. */
function TrainingTile({ t }: { t: TrainingAllowance }) {
  const { used, limit } = t.tokens
  const free = t.exempt || t.byok || !limit
  const sub = t.exempt ? 'No limit'
    : t.byok ? 'On your own keys'
      : !limit ? 'No limit'
        : t.blocked ? 'Used up until midnight UTC'
          : `${fmtTokens(Math.max(0, limit - used))} tokens left`
  return (
    <UsageTile icon={GraduationCap} label="Training today" tone={t.blocked ? 'amber' : 'zinc'}
      title="Exams, practice, reading your agents’ documents and drafting lessons spend from this, not from your own day’s allowance. It starts over at midnight UTC."
      value={<>{fmtTokens(used)}{!free && <span className="text-zinc-500"> / {fmtTokens(limit)}</span>}</>} sub={sub} />
  )
}

function UsageTile({ icon: Icon, label, value, sub, tone = 'zinc', title }: {
  icon: typeof Globe; label: string; value: ReactNode; sub: string; tone?: 'zinc' | 'amber'; title?: string
}) {
  return (
    <div role="listitem" title={title} className={`flex min-w-[10.5rem] flex-1 items-center gap-2.5 rounded-xl border px-3 py-2 ${tone === 'amber'
      ? 'border-amber-500/30 bg-amber-500/5' : 'border-zinc-800 bg-zinc-900/40'}`}>
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-zinc-800/80 text-zinc-400"><Icon className="h-4 w-4" /></span>
      <span className="min-w-0">
        <span className="block text-[11px] text-zinc-500">{label}</span>
        <span className="block text-sm font-semibold tabular-nums text-zinc-100">{value}</span>
        <span className={`block truncate text-[11px] ${tone === 'amber' ? 'text-amber-700 dark:text-amber-400' : 'text-zinc-500'}`}>{sub}</span>
      </span>
    </div>
  )
}

// ── The agent's chat (the kiosk's) ──

function StudioChat({ agent }: { agent: StudioAgent }) {
  const id = `proc-${agent.slug}`
  const proc = useProcessStore((s) => s.processes.find((p) => p.slug === agent.slug))
  const startProcess = useProcessStore((s) => s.startProcess)
  const openChat = useChatStore((s) => s.openChat)
  const active = useChatStore((s) => !!s.activeChatId && s.sessions.has(s.activeChatId)
    && parseLaneKey(s.activeChatId).containerId === id)
  const [starting, setStarting] = useState(false)
  const reachable = !!proc && (proc.status === 'running' || !!proc.asleep) && !!proc.web_port
  const port = proc?.web_port ?? 0
  const auth = proc?.web_auth ?? ''
  const name = proc?.name || agent.name

  // An asleep agent's chat opens too: the deck holds it and wakes the agent.
  useEffect(() => {
    if (reachable) openChat(id, name, 'localhost', port, auth)
  }, [id, name, reachable, port, auth, openChat])

  if (agent.runtime !== 'process') {
    return <div className="p-5"><Notice>Chat with this agent in the full Captain.</Notice></div>
  }
  if (active) return <ChatPanel variant="simple" />
  if (!proc) return <div className="flex flex-1 items-center justify-center"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>
  if (!reachable) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-6 text-center">
        <p className="text-sm text-zinc-400">{agent.name} is stopped.</p>
        <Button variant="primary" icon={Play} busy={starting}
          onClick={() => { setStarting(true); void startProcess(agent.slug).catch(() => setStarting(false)) }}>
          Start it
        </Button>
      </div>
    )
  }
  return <div className="flex flex-1 items-center justify-center"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>
}

// ── The agent's ⋯: its name and picture, what it keeps in mind, lessons waiting for a yes, its model ──

/** What a rename does to its public page's name: the page takes it, unless the page has a name of its own. */
function pageNameNote(a: StudioAgent): string {
  if (!a.public) return ''
  const own = a.public.title.trim()
  return own && own !== a.name
    ? `Its public page has a name of its own, “${own}”, which stays. Change that under Public page → Page.`
    : 'Its public page takes the new name too.'
}

function AgentMenu({ agent, onInstructions, onTraining, onSettings, onRename, onPicture }: {
  agent: StudioAgent; onInstructions: () => void; onTraining: () => void; onSettings: () => void
  onRename: () => void; onPicture: () => void
}) {
  const waiting = useLessonInbox((s) => s.data?.agents.find((x) => x.slug === agent.slug)?.waiting.length ?? 0)
  const showLessons = useLessonInbox((s) => s.show)
  const refresh = useLessonInbox((s) => s.refresh)
  const [open, setOpen] = useState(false)
  const btnRef = useRef<HTMLButtonElement>(null)
  const [at, setAt] = useState({ top: 0, right: 0 })
  useEffect(() => { void refresh() }, [refresh, agent.slug])

  const show = () => {
    const r = btnRef.current?.getBoundingClientRect()
    if (r) setAt({ top: r.bottom + 6, right: Math.max(8, window.innerWidth - r.right) })
    setOpen(true)
  }
  const item = (label: string, hint: string, Icon: typeof Globe, onClick: () => void, testId: string, badge = 0) => (
    <button type="button" role="menuitem" data-testid={testId} onClick={() => { setOpen(false); onClick() }}
      className="flex w-full items-start gap-2.5 rounded-lg px-3 py-2 text-left hover:bg-zinc-800">
      <Icon className="mt-0.5 h-4 w-4 shrink-0 text-zinc-500" />
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-2 text-sm text-zinc-200">{label}
          {badge > 0 && <span className="rounded-full bg-amber-500/15 px-1.5 text-[10px] font-semibold tabular-nums text-amber-700 dark:text-amber-400">{badge}</span>}
        </span>
        <span className="block text-[11px] leading-snug text-zinc-500">{hint}</span>
      </span>
    </button>
  )

  return (
    <>
      <button ref={btnRef} type="button" onClick={show} aria-haspopup="menu" aria-expanded={open} data-testid="agent-menu"
        aria-label={waiting ? `More for ${agent.name}, ${waiting} ${waiting === 1 ? 'lesson' : 'lessons'} waiting` : `More for ${agent.name}`} title="More"
        className="relative rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
        <MoreHorizontal className="h-4 w-4" />
        {waiting > 0 && <span className="absolute right-0.5 top-0.5 h-2 w-2 rounded-full bg-amber-500" />}
      </button>
      {open && createPortal(
        <div className="fixed inset-0 z-[60]" onClick={() => setOpen(false)}>
          <div role="menu" aria-label={`More for ${agent.name}`} onClick={(e) => e.stopPropagation()}
            className="absolute w-72 rounded-xl border border-zinc-800 bg-zinc-950 p-1.5 shadow-2xl" style={{ top: at.top, right: at.right }}>
            {item('Name', agent.public ? 'What it’s called, here and on its public page' : 'What it’s called', PencilLine, onRename,
              'menu-rename')}
            {item('Picture', agent.public ? 'Its icon or picture, here and on its public page' : 'Its icon or picture', Smile, onPicture,
              'menu-picture')}
            {item('Training', 'Its documents, lessons, practice and exams', GraduationCap, onTraining, 'menu-training')}
            {item('Instructions & insights', 'What it keeps in mind, has learned, and knows how to do', BookOpen, onInstructions,
              'menu-instructions')}
            {item('Lessons to approve', waiting ? `${waiting} ${waiting === 1 ? 'lesson waits' : 'lessons wait'} for you — noticed in its chats`
              : 'What it noticed in its chats, for you to approve', BookCheck,
            () => showLessons(agent.slug, { name: agent.name }), 'menu-lessons', waiting)}
            {item('Model & key', 'The model it thinks with: provider, model, API key and endpoint', SlidersHorizontal, onSettings,
              'menu-settings')}
          </div>
        </div>,
        document.body,
      )}
    </>
  )
}

/** The kiosk's Instructions, insights & skills, for one of their agents. */
function StudioInstructions({ slug, onClose }: { slug: string; onClose: () => void }) {
  const proc = useProcessStore((s) => s.processes.find((p) => p.slug === slug))
  if (!proc) return null
  const reachable = (proc.status === 'running' || !!proc.asleep) && !!proc.web_port
  return (
    <KioskAgentInstructionsDialog onClose={onClose} agent={{
      id: `proc-${slug}`, kind: 'process', name: proc.name || slug, state: proc.status, reachable,
      host: 'localhost', port: proc.web_port ?? 0, auth: proc.web_auth ?? '', startKey: slug,
    }} />
  )
}

/** The kiosk's Settings — its model, API key and endpoint first — for one of their agents. On a
 *  key of its own its visitors, chats and training aren't held to the creator's allowances. */
function StudioSettings({ slug, onClose }: { slug: string; onClose: () => void }) {
  const proc = useProcessStore((s) => s.processes.find((p) => p.slug === slug))
  const restartProcess = useProcessStore((s) => s.restartProcess)
  const [restarting, setRestarting] = useState(false)
  const [err, setErr] = useState('')
  if (!proc) return null
  const name = proc.name || slug
  const reachable = (proc.status === 'running' || !!proc.asleep) && !!proc.web_port
  // A new model is read when it starts.
  const restart = async () => {
    if (!confirm(`Restart ${name}? Anything it is doing will be interrupted.`)) return false
    setRestarting(true)
    setErr('')
    try {
      await restartProcess(slug)
      return true
    } catch (e) {
      setErr(`Couldn’t restart ${name}: ${e instanceof Error ? e.message : String(e)}`)
      return false
    } finally {
      setRestarting(false)
    }
  }
  return (
    <>
      <KioskAgentSettingsDialog onClose={onClose} restarting={restarting} onRestart={restart} agent={{
        id: `proc-${slug}`, kind: 'process', name, state: proc.status, reachable,
        host: 'localhost', port: proc.web_port ?? 0, auth: proc.web_auth ?? '', startKey: slug,
      }} />
      {err && (
        <div role="alert" className="fixed inset-x-0 bottom-4 z-[80] mx-auto w-fit max-w-[90vw]">
          <Notice tone="red">{err}</Notice>
        </div>
      )}
    </>
  )
}

// ── No agents yet ──

function FirstAgent({ onNew }: { onNew: () => void }) {
  const steps = ['Describe it, or pick a template', 'Check its name and welcome', 'Choose its model', 'Give it your documents, if you like',
    'Publish and share the link']
  return (
    <div className="flex flex-1 items-center justify-center overflow-y-auto p-6">
      <div className="w-full max-w-md text-center" data-testid="first-agent">
        <span className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
          <Globe className="h-7 w-7" />
        </span>
        <h1 className="mt-4 text-lg font-semibold text-zinc-100">Make your first public agent</h1>
        <p className="mt-1 text-sm text-zinc-500">An agent with a page of its own that anyone you share the link with can chat with. It takes a couple of minutes.</p>
        <ol className="mx-auto mt-5 max-w-xs space-y-2 text-left">
          {steps.map((s, i) => (
            <li key={s} className="flex items-center gap-3 text-sm text-zinc-300">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-zinc-800 text-[11px] font-semibold text-zinc-400">{i + 1}</span>{s}
            </li>
          ))}
        </ol>
        <Button variant="primary" icon={Plus} className="mt-6" onClick={onNew}>New public agent</Button>
      </div>
    </div>
  )
}

// ── Header bits ──

function HeaderButton({ label, onClick, badge = 0, children }: { label: string; onClick: () => void; badge?: number; children: ReactNode }) {
  return (
    <button type="button" onClick={onClick} aria-label={badge ? `${label}, ${badge} unread` : label} title={label}
      className="relative rounded-lg p-2 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
      {children}
      {badge > 0 && (
        <span className="absolute right-1 top-1 min-w-[1rem] rounded-full bg-violet-600 px-1 text-center text-[10px] font-semibold leading-4 text-white">
          {badge > 99 ? '99+' : badge}
        </span>
      )}
    </button>
  )
}

function AccountMenu({ fullCaptain, onPanel }: { fullCaptain: boolean; onPanel: (p: Panel) => void }) {
  const user = useAuthStore((s) => s.user)
  const signingOut = useAuthStore((s) => s.signingOut)
  const theme = useThemeStore((s) => s.theme)
  const toggleTheme = useThemeStore((s) => s.toggle)
  const [open, setOpen] = useState(false)
  const btnRef = useRef<HTMLButtonElement>(null)
  const [at, setAt] = useState({ top: 0, right: 0 })
  const who = user?.display_name || user?.email || ''

  const show = () => {
    const r = btnRef.current?.getBoundingClientRect()
    if (r) setAt({ top: r.bottom + 6, right: Math.max(8, window.innerWidth - r.right) })
    setOpen(true)
  }
  const item = (label: string, Icon: typeof Globe, onClick: () => void, testId?: string) => (
    <button type="button" role="menuitem" data-testid={testId} onClick={() => { setOpen(false); onClick() }}
      className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-sm text-zinc-300 hover:bg-zinc-800 hover:text-zinc-100">
      <Icon className="h-4 w-4 text-zinc-500" />{label}
    </button>
  )

  return (
    <>
      <button ref={btnRef} type="button" onClick={show} aria-haspopup="menu" aria-expanded={open} title={who} aria-label="Your account"
        className="ml-1 flex h-8 w-8 items-center justify-center rounded-full bg-[var(--fd-accent-soft)] text-[11px] font-semibold text-[var(--fd-accent-text)]">
        {initials(who || '?')}
      </button>
      {open && createPortal(
        <div className="fixed inset-0 z-[60]" onClick={() => setOpen(false)}>
          <div role="menu" aria-label="Your account" onClick={(e) => e.stopPropagation()}
            className="absolute w-60 rounded-xl border border-zinc-800 bg-zinc-950 p-1.5 shadow-2xl" style={{ top: at.top, right: at.right }}>
            <div className="truncate px-3 pb-2 pt-1.5 text-xs text-zinc-500">{who}</div>
            {fullCaptain && <div className="sm:hidden">{item('Open full Captain', LayoutGrid, () => useAuthStore.getState().setCaptainView(true))}</div>}
            {item('Profile', IdCard, () => onPanel('profile'))}
            {item('Connections', Plug, () => onPanel('connections'))}
            {item('Visitors’ data', ShieldCheck, () => onPanel('data'), 'visitors-data-menu')}
            {item('Your keys', KeyRound, () => useByokStore.getState().openDialog())}
            {item(theme === 'dark' ? 'Light theme' : 'Dark theme', theme === 'dark' ? Sun : Moon, toggleTheme)}
            <div className="my-1 border-t border-zinc-800" />
            <button type="button" role="menuitem" disabled={signingOut} onClick={() => void logoutUser()}
              className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-sm text-zinc-300 hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-60">
              {signingOut ? <Loader2 className="h-4 w-4 animate-spin text-zinc-500" /> : <LogOut className="h-4 w-4 text-zinc-500" />}
              {signingOut ? 'Signing out…' : 'Sign out'}
            </button>
          </div>
        </div>,
        document.body,
      )}
    </>
  )
}

// Long-form text: closing asks before it drops an unsaved edit.
function ProfileDialog({ onClose }: { onClose: () => void }) {
  const dirty = useRef(false)
  const close = useCallback(() => {
    if (dirty.current && !window.confirm('Discard your unsaved profile changes?')) return
    onClose()
  }, [onClose])
  return (
    <Dialog title="Profile" icon={IdCard} large onClose={close}>
      <ProfilePage kiosk onDirtyChange={(d) => { dirty.current = d }} />
    </Dialog>
  )
}
