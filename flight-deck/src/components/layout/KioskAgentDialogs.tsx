import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import {
  AlertTriangle,
  BookOpen,
  Brain,
  BrainCog,
  Check,
  CornerDownRight,
  Cpu,
  Database,
  Eye,
  Info,
  Leaf,
  LibraryBig,
  Loader2,
  Lock,
  Mail,
  MoreHorizontal,
  PackageSearch,
  PenLine,
  Compass,
  RotateCw,
  Shuffle,
  SlidersHorizontal,
  Gauge,
  Tags,
  Target,
  Trash2,
  Wand2,
  X,
} from 'lucide-react'
import { IntentionsPanel } from '../agents/IntentionsPanel'
import { FamilyPanel } from './AgentFamily'
import { AgentMailSetting } from '../agents/AgentMailSetting'
import { ToolSearchSetting } from '../agents/ToolSearchSetting'
import { AgentPicture } from '../agents/AgentPicture'
import { KioskInsightsPanel } from './KioskAgentInsights'
import { MenuSheet, type MenuItem, type MenuSection } from './KioskMenuSheet'
import { KioskSkillsPanel } from './KioskAgentSkills'
import { TopicsPanel } from '../agents/TopicsPanel'
import { TeamUpSetting } from '../agents/team/TeamUpSetting'
import { SwitchTrack } from '../common/SwitchTrack'
import {
  getAgentConfig, getAgentCourseCheck, getAgentDrive, getAgentEcoMode, getAgentMode, getAgentModelSwitch, getAgentTaskRephrase, setAgentMode, setAgentModel, setAgentModelSwitch,
  setAgentCourseCheck, setAgentDrive, setAgentDriveInitiative, setAgentEcoMode, setAgentTaskRephrase, setAgentVision,
} from '../../services/docker'
import { LLM_PROVIDERS } from '../../services/tierConfig'
import { fetchSharedTierSets } from '../../services/sharedTierSets'
import { endpointHost, endpointOf, sameTeamModel, teamModelsFrom, type TeamModel } from '../../services/teamModels'
import { VISION_OPTIONS, parseModelFromYaml } from '../../services/agentModel'
import { MODES } from '../../services/cognitiveModes'
import { DRIVE_LABEL, DRIVE_LEVELS, parseDrive, suggestedDriveFor, type DrivePick } from '../../services/driveLevels'
import { KioskReasoningSettings } from './KioskReasoningSettings'
import { useChatStore } from '../../stores/chatStore'
import { useContainerStore } from '../../stores/containerStore'
import { useNotificationStore } from '../../stores/notificationStore'
import { useProcessStore } from '../../stores/processStore'

// ── Kiosk: one agent's menu and dialogs ──────────────────────────────
//
// The "⋯" on a kiosk agent row opens what a kiosk user may do with one agent
// of theirs besides chatting and the power switch: look at what it means to
// do and what they talked about (Info: its intentions and topics), see its
// tasks (the Taskboard, filtered to it), open its files and data, give it
// standing instructions and see what it remembers and
// knows how to do (Instructions, insights & skills), change its model, how it
// thinks, whether it rewrites a request before starting and whether it sees
// images itself (Settings), or remove it for good,
// folder and all (Remove).

/** What these dialogs need of an agent row. */
export interface KioskAgent {
  id: string
  kind: 'docker' | 'process' | 'local' | 'shared'
  name: string
  state: string
  reachable: boolean
  host: string
  port: number
  auth: string
  startKey: string
}

/** Which row of an agent's menu a tile sits in. */
export type AgentMenuGroup = 'work' | 'knows' | 'who' | 'place'

export type AgentMenuItem = MenuItem & { group?: AgentMenuGroup }

// The rows, top to bottom. A menu whose tiles all have one — and more than a
// few of them — is laid out in these; any other stays one plain grid.
const AGENT_MENU_GROUPS: { key: AgentMenuGroup; title: string; caption: string }[] = [
  { key: 'work', title: 'At work', caption: 'What it’s doing, and what it did' },
  { key: 'knows', title: 'What it knows', caption: 'What it was taught, and what it learned' },
  { key: 'who', title: 'Who it is', caption: 'Its name, role, model and reach' },
  { key: 'place', title: 'Its place', caption: 'Where it sits, and a copy of it' },
]

// ── The "⋯" menu ──
//
// A modal of its own (MenuSheet): the agent at the top, what can be done with
// it as tiles, and Remove kept apart at the bottom. Esc gives focus back to the
// "⋯".

const initials = (name: string) => name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]?.toUpperCase()).join('') || '?'

export function AgentMenu({ agentId, agentName, items, subtitle = '', status, phone = false, shown = false }: {
  /** Its picture at the top, when it has one (else its initials). */
  agentId?: string
  agentName: string
  items: AgentMenuItem[]
  /** Under its name: what it does, or its state. */
  subtitle?: string
  /** Its state as a dot, on the corner of its picture. */
  status?: ReactNode
  /** Phone row: a 44px touch target, always shown — and the menu a sheet from the bottom. */
  phone?: boolean
  /** Shown all the time — otherwise only while its row is hovered (or on a touch screen). */
  shown?: boolean
}) {
  const [open, setOpen] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const close = useCallback(() => {
    setOpen(false)
    triggerRef.current?.focus()
  }, [])
  const closing = (item: AgentMenuItem): AgentMenuItem => ({
    ...item,
    onSelect: () => {
      setOpen(false)
      item.onSelect()
    },
  })
  const tiles = items.filter((x) => !x.danger).map(closing)
  const grouped = tiles.length > 4 && tiles.every((x) => x.group)
  const sections: MenuSection[] = grouped
    ? AGENT_MENU_GROUPS.map(({ key, title, caption }) => ({ title, caption, items: tiles.filter((x) => x.group === key) }))
    : [{ items: tiles }]
  // As many columns as the fullest row (three, mostly).
  const columns = grouped ? Math.min(4, Math.max(2, ...sections.map((s) => s.items.length))) as 2 | 3 | 4 : 2

  return (
    <>
      <button
        ref={triggerRef}
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`More for ${agentName}`}
        title={`More — ${agentName}`}
        className={phone
          ? 'flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-zinc-500 transition-colors active:bg-zinc-800'
          : `shrink-0 rounded p-1.5 transition-colors hover:bg-zinc-800 hover:text-zinc-200 focus:opacity-100 group-hover:opacity-100 pointer-coarse:opacity-100 ${
            open ? 'bg-zinc-800 text-zinc-200 opacity-100' : `text-zinc-500 ${shown ? '' : 'opacity-0'}`}`}
      >
        <MoreHorizontal className={phone ? 'h-5 w-5' : 'h-3.5 w-3.5'} />
      </button>
      {open && (
        <MenuSheet
          label={agentName}
          picture={agentId ? <AgentPicture agentId={agentId} name={agentName} size="lg" /> : initials(agentName)}
          status={status}
          title={agentName}
          subtitle={subtitle}
          sections={sections}
          apart={items.filter((x) => x.danger).map(closing)}
          columns={columns}
          aside={grouped}
          phone={phone}
          onClose={close}
        />
      )}
    </>
  )
}

// ── Dialog shell ──
//
// `lg` (Info) and `md` (Instructions): a panel on a larger screen, the whole
// screen on a phone. `sm`: a narrow panel — a bottom sheet on a phone — like
// kiosk Settings.

const DIALOG_SIZE = {
  sm: 'max-h-[100dvh] max-w-md rounded-t-2xl border border-zinc-800 wide:max-h-[88vh]',
  // A sheet on a phone like `sm`; on a big screen wide enough for two columns,
  // and one height, so switching tabs doesn't move it.
  // (Plain sm:/lg: widths: a `wide:` one would outrank lg: in the stylesheet.)
  wide: 'max-h-[100dvh] rounded-t-2xl border border-zinc-800 wide:h-[min(88vh,60rem)] sm:max-w-2xl lg:max-w-5xl',
  md: 'h-[100dvh] wide:h-[80vh] wide:max-w-2xl wide:border wide:border-zinc-800',
  lg: 'h-[100dvh] wide:h-[88vh] wide:max-w-5xl wide:border wide:border-zinc-800',
}

// The open AgentDialogs, oldest first: Esc goes to the last one.
const ESC_STACK: symbol[] = []

export function AgentDialog({ title, icon: Icon, agentName, size = 'sm', onClose, children }: {
  title: string
  icon: typeof Info
  agentName: string
  size?: keyof typeof DIALOG_SIZE
  onClose: () => void
  children: ReactNode
}) {
  const closeRef = useRef(onClose)
  closeRef.current = onClose
  useEffect(() => {
    // One Esc closes one dialog: the one opened last (a dialog opened from
    // inside another, e.g. Identity & email from Agent settings → Email).
    const me = Symbol('agent-dialog')
    ESC_STACK.push(me)
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || ESC_STACK[ESC_STACK.length - 1] !== me) return
      // Wait for every listener: a file viewer, public link dialog or table
      // open inside (Files & data) marks the Esc it used to close itself.
      setTimeout(() => { if (!e.defaultPrevented) closeRef.current() }, 0)
    }
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('keydown', onKey)
      const i = ESC_STACK.indexOf(me)
      if (i >= 0) ESC_STACK.splice(i, 1)
    }
  }, [])

  return createPortal(
    <div
      className={`fixed inset-0 z-50 flex justify-center bg-black/60 wide:items-center wide:p-4 ${size === 'sm' || size === 'wide' ? 'items-end' : 'items-stretch'}`}
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-label={`${title} — ${agentName}`}
        className={`relative flex w-full flex-col overflow-hidden bg-zinc-950 pb-[env(safe-area-inset-bottom)] shadow-2xl wide:rounded-2xl wide:pb-0 ${DIALOG_SIZE[size]}`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex h-14 shrink-0 items-center justify-between gap-2 border-b border-zinc-800 pl-5 pr-3">
          <div className="flex min-w-0 items-center gap-2.5">
            <Icon className="h-4 w-4 shrink-0 text-violet-400" />
            <div className="min-w-0">
              <h2 className="truncate text-sm font-semibold text-zinc-100">{title}</h2>
              <div className="truncate text-[11px] text-zinc-500">{agentName}</div>
            </div>
          </div>
          <button onClick={onClose} title="Close" aria-label="Close" className="rounded-lg p-2 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <X className="h-5 w-5 wide:h-4 wide:w-4" />
          </button>
        </div>
        {children}
      </div>
    </div>,
    document.body,
  )
}

// ── Info: intentions and topics ──

type InfoTab = 'intentions' | 'topics' | 'family'
const INFO_TABS: { id: InfoTab; label: string; icon: typeof Info }[] = [
  { id: 'intentions', label: 'Intentions', icon: Target },
  { id: 'topics', label: 'Topics', icon: Tags },
  { id: 'family', label: 'Family', icon: CornerDownRight },
]

export function KioskAgentInfoDialog({ agent, phone, onClose }: { agent: KioskAgent; phone: boolean; onClose: () => void }) {
  // Both read the agent itself, through Flight Deck: a stopped one has nothing to say
  // (its family, the deck's, it has: Info opens on it then).
  const up = agent.reachable && agent.port > 0
  const [tab, setTab] = useState<InfoTab>(() => (!up && agent.kind === 'process' ? 'family' : 'intentions'))
  // Family is the deck's to say (agent_family), for its process agents, on or off.
  const tabs = INFO_TABS.filter((t) => t.id !== 'family' || agent.kind === 'process')

  return (
    <AgentDialog title="Info" icon={Info} agentName={agent.name} size="lg" onClose={onClose}>
      <div className="shrink-0 border-b border-zinc-800 p-2">
        <div className={`grid ${tabs.length === 3 ? 'grid-cols-3 wide:max-w-sm' : 'grid-cols-2 wide:max-w-xs'} rounded-xl bg-zinc-900 p-1`} role="tablist">
          {tabs.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              role="tab"
              aria-selected={tab === id}
              onClick={() => setTab(id)}
              className={`flex h-9 items-center justify-center gap-1.5 rounded-lg text-sm font-medium transition-colors ${
                tab === id ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-300'
              }`}
            >
              <Icon className={`h-4 w-4 ${id === 'intentions' ? 'text-amber-400' : id === 'family' ? 'text-violet-400' : 'text-sky-400'}`} />
              {label}
            </button>
          ))}
        </div>
      </div>
      <div className="min-h-0 flex-1 overflow-hidden">
        {tab === 'family' ? (
          <FamilyPanel slug={agent.startKey} name={agent.name} />
        ) : !up ? (
          <div className="flex h-full items-center justify-center px-8 text-center text-sm text-zinc-500">
            Power {agent.name} on to see its intentions and topics.
          </div>
        ) : tab === 'intentions' ? (
          <IntentionsPanel key={agent.id} embedded host={agent.host} port={agent.port} auth={agent.auth} agentName={agent.name} />
        ) : (
          <TopicsPanel key={agent.id} embedded phone={phone} host={agent.host} port={agent.port} auth={agent.auth} agentName={agent.name} />
        )}
      </div>
    </AgentDialog>
  )
}

// ── Settings: model, vision, cognitive mode, task rephrase and reasoning effort ──
//
// Two tabs: what it runs on and how it thinks, then its reasoning effort per
// source (KioskReasoningSettings). Both stay mounted, so switching keeps a
// model change being typed.

type SettingsTab = 'model' | 'reasoning'

const VISION_CHOICES = VISION_OPTIONS.map((o) => {
  const [title, detail = ''] = o.label.split(' — ')
  return { value: o.value, title, detail: detail.charAt(0).toUpperCase() + detail.slice(1) }
})

// Providers that sign in on their own — no key, no endpoint.
const SIGN_IN_PROVIDERS = new Set(['antigravity-cli', 'antigravity', 'google-subscription'])

// Providers on the owner's own machine: no key to give.
const LOCAL_PROVIDERS = new Set(['ollama', 'litert'])

/** The endpoint a provider gets when nobody names one — as the server writes it. */
function defaultEndpoint(provider: string): string {
  return provider === 'ollama' ? 'http://127.0.0.1:11434' : ''
}

interface ModelSetting { provider: string; model: string; baseUrl: string }

export function KioskAgentSettingsDialog({ agent, restarting, onRestart, onClose }: {
  agent: KioskAgent & { kind: 'docker' | 'process' }
  /** Being restarted right now (or switched on/off). */
  restarting: boolean
  /** Restart it so a start-up setting (model, vision) applies. Resolves once it's on its way back. */
  onRestart: () => Promise<boolean>
  onClose: () => void
}) {
  const { kind, startKey: key } = agent
  const [tab, setTab] = useState<SettingsTab>('model')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [mode, setMode] = useState('neutra')
  const [modeSaved, setModeSaved] = useState(false)
  const [vision, setVision] = useState('auto')
  // Its own Drive default (drive.py), 'auto' = none: null when the deck couldn't say.
  const [drive, setDrive] = useState<DrivePick | null>(null)
  const [driveSaved, setDriveSaved] = useState(false)
  // Whether Ambitious may add a step nobody asked for (on unless turned off).
  const [driveExtra, setDriveExtra] = useState(true)
  // Task rephrase (task_rephrase.py): null when the deck couldn't say.
  const [rephrase, setRephrase] = useState<boolean | null>(null)
  const [rephraseSaved, setRephraseSaved] = useState(false)
  // Course check with Jev (jev_course.py): null when the deck couldn't say.
  const [course, setCourse] = useState<{ enabled: boolean; jevConnected: boolean } | null>(null)
  const [courseSaved, setCourseSaved] = useState(false)
  // Switching models on its own (llm/model_switch.py): null when the deck couldn't say.
  const [selfSwitch, setSelfSwitch] = useState<boolean | null>(null)
  const [selfSwitchSaved, setSelfSwitchSaved] = useState(false)
  // Eco mode (instructions.py): null when the deck couldn't say. `locked`: why
  // it stays on whatever the switch says ("nano", "config"; "" when it decides).
  const [eco, setEco] = useState<{ enabled: boolean; locked: string } | null>(null)
  const [ecoSaved, setEcoSaved] = useState(false)
  // What its config holds, and the change being typed.
  const [model, setModel] = useState<ModelSetting>({ provider: '', model: '', baseUrl: '' })
  const [draft, setDraft] = useState({ provider: '', model: '', baseUrl: '' })
  const [apiKey, setApiKey] = useState('')
  // On the team's tiers a non-admin runs one of the team's models (the deck
  // says so); a key or server of their own frees it — `ownKey` while they're
  // giving one.
  const [locked, setLocked] = useState('')
  const [ownKey, setOwnKey] = useState(false)
  // The models the team's published tiers run: any of them is a pick, on the
  // team's key and within the deck's daily limits.
  const [teamModels, setTeamModels] = useState<TeamModel[]>([])
  // The one picked from that list (typing a model of their own drops it).
  const [teamChoice, setTeamChoice] = useState<TeamModel | null>(null)
  // The endpoint follows the provider until it is typed in.
  const [urlTouched, setUrlTouched] = useState(false)
  const [modelSaved, setModelSaved] = useState(false)
  // The reasoning levels are the model's: a saved change reads them afresh.
  const [modelRev, setModelRev] = useState(0)
  const [saving, setSaving] = useState<'' | 'mode' | 'vision' | 'model' | 'rephrase' | 'course' | 'switch' | 'eco' | 'drive'>('')
  // Model and vision are read when the agent starts: changed since it last did.
  const [pendingRestart, setPendingRestart] = useState(false)
  const [restarted, setRestarted] = useState(false)
  const running = agent.state === 'running'

  useEffect(() => {
    let live = true
    Promise.all([
      getAgentMode(kind, key), getAgentConfig(kind, key),
      getAgentTaskRephrase(kind, key).catch(() => null),
      getAgentModelSwitch(kind, key).catch(() => null),
      getAgentEcoMode(kind, key).catch(() => null),
      getAgentDrive(kind, key).catch(() => null),
      getAgentCourseCheck(kind, key).catch(() => null),
      fetchSharedTierSets(),
    ])
      .then(([m, cfg, tr, ms, ec, dr, cc, team]) => {
        if (!live) return
        setTeamModels(teamModelsFrom(team.sets))
        setCourse(cc ? { enabled: cc.enabled, jevConnected: cc.jev_connected } : null)
        setDrive(dr ? parseDrive(dr.default) : null)
        setDriveExtra(dr ? dr.initiative !== false : true)
        const info = parseModelFromYaml(cfg.config_yaml || '')
        setMode(m.mode || 'neutra')
        setRephrase(tr ? tr.enabled : null)
        setSelfSwitch(ms ? ms.enabled : null)
        setEco(ec ? { enabled: ec.enabled, locked: ec.locked || '' } : null)
        setVision(info.vision)
        setLocked(cfg.model_locked || '')
        setModel({ provider: info.provider, model: info.model, baseUrl: info.base_url })
        setDraft({ provider: info.provider, model: info.model, baseUrl: info.base_url })
      })
      .catch((e) => { if (live) setError(`Couldn't load its settings: ${e instanceof Error ? e.message : String(e)}`) })
      .finally(() => { if (live) setLoading(false) })
    return () => { live = false }
  }, [kind, key])

  const provider = draft.provider.trim()
  const switched = provider !== model.provider
  const modelDirty = switched || draft.model.trim() !== model.model || draft.baseUrl.trim() !== model.baseUrl || !!apiKey.trim()
  const signIn = SIGN_IN_PROVIDERS.has(provider)
  const fieldsLocked = !!locked && !ownKey
  // The team model the change picks: chosen from the list, never typed.
  const teamPick = teamChoice && !ownKey && sameTeamModel({ provider, model: draft.model, baseUrl: draft.baseUrl }, teamChoice)
    ? teamChoice : undefined
  const onTeamModel = teamModels.some((t) => sameTeamModel(model, t))
  // A server of their own (one the team's tiers don't use) may need no key.
  const ownServer = LOCAL_PROVIDERS.has(provider) || (!!draft.baseUrl.trim()
    && !teamModels.some((t) => endpointOf(t.provider, t.baseUrl) === endpointOf(provider, draft.baseUrl)))
  // Off the team's tiers only on a key or a server of their own.
  const needsKey = !!locked && ownKey && !signIn && !ownServer

  const pickProvider = (next: string) => {
    setTeamChoice(null)
    setDraft((d) => ({ ...d, provider: next, baseUrl: urlTouched ? d.baseUrl : next.trim() === model.provider ? model.baseUrl : defaultEndpoint(next.trim()) }))
  }

  const saveModel = async () => {
    if (!modelDirty || !provider || !draft.model.trim() || saving || (fieldsLocked && !teamPick) || (needsKey && !apiKey.trim())) return
    setSaving('model'); setError(''); setModelSaved(false)
    const next = teamPick
      ? { provider: teamPick.provider, model: teamPick.model, baseUrl: teamPick.baseUrl || defaultEndpoint(teamPick.provider) }
      : { provider, model: draft.model.trim(), baseUrl: signIn ? '' : draft.baseUrl.trim() }
    try {
      await setAgentModel(kind, key, teamPick
        ? { provider: teamPick.provider, model: teamPick.model, base_url: teamPick.baseUrl, team_tier: true }
        : {
            provider: next.provider, model: next.model,
            ...(signIn ? {} : { base_url: next.baseUrl, ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}) }),
          })
      // The agent list shows the new model at once (and no older label of it hides it).
      if (kind === 'process') useProcessStore.getState().setModelOverride(key, next.provider, next.model)
      setModel(next)
      setDraft(next)
      setModelRev((n) => n + 1)
      setApiKey(''); setUrlTouched(false); setTeamChoice(null)
      if (ownKey) { setLocked(''); setOwnKey(false) }  // on their own key or server now
      // Onto the team's tiers: held to them again, as the deck says.
      if (teamPick) getAgentConfig(kind, key).then((cfg) => setLocked(cfg.model_locked || '')).catch(() => {})
      setPendingRestart(true); setRestarted(false)
      setModelSaved(true)
      setTimeout(() => setModelSaved(false), 2000)
    } catch (e) {
      setError(`Couldn't change its model: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  const undoModel = () => {
    setDraft({ provider: model.provider, model: model.model, baseUrl: model.baseUrl })
    setApiKey(''); setUrlTouched(false); setOwnKey(false); setTeamChoice(null)
  }

  const pickTeamModel = (t: TeamModel) => {
    setDraft({ provider: t.provider, model: t.model, baseUrl: t.baseUrl || defaultEndpoint(t.provider) })
    setApiKey(''); setUrlTouched(false); setOwnKey(false); setTeamChoice(t)
  }

  // The mode applies on its next reply — no restart.
  const pickMode = async (next: string) => {
    if (next === mode || saving) return
    const was = mode
    setMode(next); setSaving('mode'); setError(''); setModeSaved(false)
    try {
      await setAgentMode(kind, key, next)
      // …and the agent cards' copy of it.
      const cards = kind === 'docker' ? useContainerStore.getState() : useProcessStore.getState()
      cards.setCognitiveMode(key, next)
      setModeSaved(true)
      setTimeout(() => setModeSaved(false), 2000)
    } catch (e) {
      setMode(was)
      setError(`Couldn't change how it thinks: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  const pickVision = async (next: string) => {
    if (next === vision || saving) return
    const was = vision
    setVision(next); setSaving('vision'); setError('')
    try {
      await setAgentVision(kind, key, next)
      setPendingRestart(true)
      setRestarted(false)
    } catch (e) {
      setVision(was)
      setError(`Couldn't change vision: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  // Read on every message — no restart.
  const pickDrive = async (next: DrivePick) => {
    if (drive === null || next === drive || saving) return
    const was = drive
    setDrive(next); setSaving('drive'); setError(''); setDriveSaved(false)
    try {
      await setAgentDrive(kind, key, next === 'auto' ? '' : next)
      setDriveSaved(true)
      setTimeout(() => setDriveSaved(false), 2000)
    } catch (e) {
      setDrive(was)
      setError(`Couldn't change its drive: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  // Read on every message — no restart.
  const toggleDriveExtra = async () => {
    if (drive === null || saving) return
    const next = !driveExtra
    setDriveExtra(next); setSaving('drive'); setError(''); setDriveSaved(false)
    try {
      await setAgentDriveInitiative(kind, key, next)
      setDriveSaved(true)
      setTimeout(() => setDriveSaved(false), 2000)
    } catch (e) {
      setDriveExtra(!next)
      setError(`Couldn't change it: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  const toggleRephrase = async () => {
    if (rephrase === null || saving) return
    const next = !rephrase
    setRephrase(next); setSaving('rephrase'); setError(''); setRephraseSaved(false)
    try {
      await setAgentTaskRephrase(kind, key, next)
      setRephraseSaved(true)
      setTimeout(() => setRephraseSaved(false), 2000)
    } catch (e) {
      setRephrase(!next)
      setError(`Couldn't change request rewriting: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  // Read on every message — no restart.
  const toggleCourse = async () => {
    if (course === null || !course.jevConnected || saving) return
    const next = !course.enabled
    setCourse({ ...course, enabled: next }); setSaving('course'); setError(''); setCourseSaved(false)
    try {
      await setAgentCourseCheck(kind, key, next)
      setCourseSaved(true)
      setTimeout(() => setCourseSaved(false), 2000)
    } catch (e) {
      setCourse({ ...course, enabled: !next })
      setError(`Couldn't change the course check: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  // Read on every message — no restart.
  const toggleSelfSwitch = async () => {
    if (selfSwitch === null || saving) return
    const next = !selfSwitch
    setSelfSwitch(next); setSaving('switch'); setError(''); setSelfSwitchSaved(false)
    try {
      await setAgentModelSwitch(kind, key, next)
      setSelfSwitchSaved(true)
      setTimeout(() => setSelfSwitchSaved(false), 2000)
    } catch (e) {
      setSelfSwitch(!next)
      setError(`Couldn't change model switching: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  // Read on every message — no restart.
  const toggleEco = async () => {
    if (!eco || eco.locked || saving) return
    const next = !eco.enabled
    setEco({ ...eco, enabled: next }); setSaving('eco'); setError(''); setEcoSaved(false)
    try {
      await setAgentEcoMode(kind, key, next)
      // …and the agent cards' copy of it.
      const cards = kind === 'docker' ? useContainerStore.getState() : useProcessStore.getState()
      cards.setEcoMode(key, next)
      setEcoSaved(true)
      setTimeout(() => setEcoSaved(false), 2000)
    } catch (e) {
      setEco({ ...eco, enabled: !next })
      setError(`Couldn't change Eco mode: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving('')
    }
  }

  const restart = async () => {
    if (await onRestart()) { setPendingRestart(false); setRestarted(true) }
  }

  // A model change being typed isn't thrown away without asking.
  const close = () => {
    if (modelDirty && !confirm('Discard the model change you have not saved?')) return
    onClose()
  }

  const textOnly = SIGN_IN_PROVIDERS.has(model.provider)
  const current = MODES.find((m) => m.id === mode) ?? MODES[0]
  const providerLabel = LLM_PROVIDERS.find((p) => p.value === provider)?.label || provider || 'the new provider'
  const keyHint = needsKey
    ? `Your own key for ${providerLabel} — the agent leaves your team's tiers and runs on it.`
    : locked && ownKey
      ? 'Your own server: a key only if it needs one.'
      : switched
      ? `The key for ${providerLabel}. Leave it empty to use your team's key, if your deck has one.`
      : 'Leave it empty to keep the key it uses now.'

  return (
    <AgentDialog title="Agent settings" icon={SlidersHorizontal} agentName={agent.name} size="wide" onClose={close}>
      <div className="shrink-0 border-b border-zinc-800 p-2">
        <div className="grid grid-cols-2 rounded-xl bg-zinc-900 p-1 wide:max-w-md" role="tablist">
          <TabButton on={tab === 'model'} onClick={() => setTab('model')} icon={Cpu} iconClass="text-violet-400" label="Model & thinking">
            {modelDirty && <span className="h-1.5 w-1.5 rounded-full bg-amber-500" title="Not saved yet" />}
          </TabButton>
          <TabButton on={tab === 'reasoning'} onClick={() => setTab('reasoning')} icon={Brain} iconClass="text-amber-400" label="Reasoning effort" />
        </div>
      </div>

      <div role="tabpanel" className={tab === 'model' ? 'min-h-0 flex-1 space-y-6 overflow-y-auto overscroll-contain p-5 lg:p-6' : 'hidden'}>
        {loading ? (
          <div className="flex items-center justify-center py-10 text-sm text-zinc-500">
            <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading…
          </div>
        ) : (
          // Two columns on a big screen: what it runs on (model, vision) on
          // the left, how it thinks on the right.
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2 lg:gap-8">
            <div className="min-w-0 space-y-6">
              <section>
                <SectionTitle icon={Cpu} title="Model" saving={saving === 'model'} saved={modelSaved} />
                <p className="mb-2.5 text-[11px] leading-relaxed text-zinc-500">
                  The AI model it runs on, and the key that pays for it. Applies once the agent restarts.
                </p>
                {locked && (
                  <div className="mb-2.5 flex items-start gap-2.5 rounded-lg border border-zinc-800 bg-zinc-900/60 px-3 py-2.5">
                    <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-zinc-500" />
                    <div className="min-w-0 text-xs leading-relaxed text-zinc-400">
                      {ownKey
                        ? 'With your own API key or server below, you pick the model and pay for it.'
                        : !teamModels.length
                          ? 'Your team\'s admin picks this agent\'s model, because it runs on your team\'s tiers. Ask an admin to change it.'
                          : onTeamModel
                            ? 'It runs on your team\'s tiers, so it runs one of your team\'s models — pick another below.'
                            : `Your team's tiers have changed: ${model.model || 'its model'} isn't one of them any more. Pick one of your team's models below.`}
                      {!ownKey && !signIn && (
                        <button
                          type="button"
                          onClick={() => setOwnKey(true)}
                          className="mt-1 block text-xs font-medium text-violet-400 transition-colors hover:text-violet-300"
                        >
                          Use my own API key or server instead
                        </button>
                      )}
                    </div>
                  </div>
                )}
                {teamModels.length > 0 && !ownKey && (
                  <div className="mb-3">
                    <span className="mb-1 block text-[11px] font-medium text-zinc-400">Your team's models</span>
                    <div className="space-y-1" role="radiogroup" aria-label="Your team's models">
                      {teamModels.map((t) => {
                        const picked = !!teamPick && sameTeamModel(teamPick, t)
                        const inUse = sameTeamModel(model, t)
                        const host = t.baseUrl ? endpointHost(t.baseUrl) : ''
                        return (
                          <button
                            key={`${endpointOf(t.provider, t.baseUrl)}|${t.model}`}
                            type="button" role="radio" aria-checked={picked || (inUse && !modelDirty)}
                            onClick={() => pickTeamModel(t)}
                            className={`flex w-full items-center gap-2.5 rounded-lg border px-3 py-2 text-left transition-colors ${
                              picked || (inUse && !modelDirty)
                                ? 'border-violet-500/60 bg-violet-500/10'
                                : 'border-zinc-800 bg-zinc-900/40 hover:border-zinc-700 hover:bg-zinc-900'}`}
                          >
                            <span className="min-w-0 flex-1">
                              <span className="block truncate text-sm text-zinc-200">{t.model}</span>
                              <span className="block truncate text-[11px] text-zinc-500">
                                {LLM_PROVIDERS.find((p) => p.value === t.provider)?.label || t.provider}
                                {host ? ` at ${host}` : ''} · {t.where}
                              </span>
                            </span>
                            {inUse && <span className="shrink-0 text-[11px] font-medium text-zinc-500">In use</span>}
                          </button>
                        )
                      })}
                    </div>
                    <p className="mt-1.5 text-[11px] text-zinc-500">
                      Your team pays for these, so your daily limits apply. A model your admin publishes later shows up here too.
                    </p>
                  </div>
                )}
                <div className="grid grid-cols-1 gap-2 wide:grid-cols-[2fr_3fr]">
                  <label className="block min-w-0">
                    <span className="mb-1 block text-[11px] font-medium text-zinc-400">Provider</span>
                    <select
                      value={draft.provider}
                      onChange={(e) => pickProvider(e.target.value)}
                      disabled={fieldsLocked}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-200 focus:border-violet-500/60 focus:outline-none disabled:cursor-not-allowed disabled:text-zinc-400 disabled:opacity-70"
                    >
                      {/* What it runs on now, even if it isn't one of the list. */}
                      {!LLM_PROVIDERS.some((p) => p.value === model.provider) && (
                        <option value={model.provider}>{model.provider || '— choose —'}</option>
                      )}
                      {LLM_PROVIDERS.map((p) => <option key={p.value} value={p.value}>{p.label}</option>)}
                    </select>
                  </label>
                  <TextField label="Model" value={draft.model} onChange={(v) => { setTeamChoice(null); setDraft((d) => ({ ...d, model: v })) }} placeholder="e.g. gpt-4.1-mini" disabled={fieldsLocked} />
                </div>
                {signIn ? (
                  <p className="mt-2 text-[11px] text-zinc-500">Local Google sign-in — no API key or endpoint.</p>
                ) : (
                  <div className="mt-2 space-y-2">
                    {!fieldsLocked && (
                      <TextField
                        label="API key" type="password" value={apiKey} onChange={(v) => { setTeamChoice(null); setApiKey(v) }}
                        placeholder={switched || needsKey ? 'sk-…' : 'Unchanged'} hint={keyHint}
                      />
                    )}
                    <TextField
                      label="Endpoint (optional)" value={draft.baseUrl}
                      onChange={(v) => { setTeamChoice(null); setUrlTouched(true); setDraft((d) => ({ ...d, baseUrl: v })) }}
                      placeholder="The provider's own" disabled={fieldsLocked}
                      hint={fieldsLocked ? undefined : 'Only for a self-hosted or local server, e.g. http://127.0.0.1:8000/v1'}
                    />
                  </div>
                )}
                {(modelDirty || ownKey) && (
                  <div className="mt-2.5 flex items-center justify-end gap-2">
                    <button
                      onClick={undoModel}
                      disabled={saving === 'model'}
                      className="rounded-lg px-3 py-1.5 text-xs font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-50"
                    >
                      {modelDirty ? 'Undo' : 'Cancel'}
                    </button>
                    <button
                      onClick={saveModel}
                      disabled={!!saving || !modelDirty || !provider || !draft.model.trim() || (fieldsLocked && !teamPick) || (needsKey && !apiKey.trim())}
                      className="flex items-center gap-1.5 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-violet-500 disabled:opacity-50"
                    >
                      {saving === 'model' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
                      Save model
                    </button>
                  </div>
                )}
              </section>

              <section>
                <SectionTitle icon={Eye} title="Vision" saving={saving === 'vision'} />
                <p className="mb-2.5 text-[11px] leading-relaxed text-zinc-500">
                  Whether its own model looks at the pictures you send.
                  {model.provider && <> It runs on <span className="text-zinc-400">{model.provider}{model.model ? ` / ${model.model}` : ''}</span>.</>}
                </p>
                {textOnly ? (
                  <p className="rounded-lg border border-zinc-800 bg-zinc-900/60 px-3 py-2.5 text-xs text-zinc-400">
                    This model reads text only.
                  </p>
                ) : (
                  <div role="radiogroup" aria-label="Vision" className="space-y-1.5">
                    {VISION_CHOICES.map((o) => {
                      const on = o.value === vision
                      return (
                        <button
                          key={o.value}
                          role="radio"
                          aria-checked={on}
                          onClick={() => pickVision(o.value)}
                          disabled={!!saving}
                          className={`flex w-full items-center gap-2.5 rounded-lg border px-3 py-2 text-left transition-colors disabled:cursor-wait ${
                            on ? 'border-violet-500/50 bg-violet-500/10' : 'border-zinc-800 hover:border-zinc-700 hover:bg-zinc-900'
                          }`}
                        >
                          <span className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${on ? 'border-violet-400 bg-violet-500' : 'border-zinc-600'}`}>
                            {on && <span className="h-1.5 w-1.5 rounded-full bg-white" />}
                          </span>
                          <span className="min-w-0">
                            <span className="block text-xs font-medium text-zinc-200">{o.title}</span>
                            <span className="block text-[11px] text-zinc-500">{o.detail}</span>
                          </span>
                        </button>
                      )
                    })}
                  </div>
                )}
              </section>
            </div>
            <div className="min-w-0 space-y-6">
              <section>
                <SectionTitle icon={BrainCog} title="How it thinks" saving={saving === 'mode'} saved={modeSaved} />
                <p className="mb-2.5 text-[11px] leading-relaxed text-zinc-500">
                  Its cognitive mode — the way it reasons. Applies from its next reply.
                </p>
                <div role="radiogroup" aria-label="Cognitive mode" className="grid grid-cols-2 gap-1.5">
                  {MODES.map((m) => {
                    const on = m.id === mode
                    return (
                      <button
                        key={m.id}
                        role="radio"
                        aria-checked={on}
                        onClick={() => pickMode(m.id)}
                        disabled={!!saving}
                        className={`flex min-w-0 items-start gap-2 rounded-lg border px-2.5 py-2 text-left transition-colors disabled:cursor-wait ${
                          on ? `border-violet-500/50 ${m.bgActive}` : 'border-zinc-800 hover:border-zinc-700 hover:bg-zinc-900'
                        }`}
                      >
                        <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${m.color}`} />
                        <span className="min-w-0">
                          <span className={`block truncate text-xs font-medium ${on ? m.textColor : 'text-zinc-200'}`}>{m.label}</span>
                          <span className="block truncate text-[10px] text-zinc-500">{m.character}</span>
                        </span>
                      </button>
                    )
                  })}
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-zinc-500">{current.description}</p>
              </section>
              {drive !== null && (
                <section>
                  <SectionTitle icon={Gauge} title="How far it pushes" saving={saving === 'drive'} saved={driveSaved} />
                  <p className="mb-2.5 text-[11px] leading-relaxed text-zinc-500">
                    Its Drive — how many steps it takes and how often a weak answer is sent back, when nobody picked a
                    level in the chat box. Higher levels are slower and cost more. Applies from its next message.
                  </p>
                  <div role="radiogroup" aria-label="Drive" className="grid grid-cols-1 gap-1.5">
                    {([{ id: 'auto' as DrivePick, label: 'Not set', hint: (() => {
                      const s = suggestedDriveFor(mode)
                      return s ? `Follows its cognitive mode: ${DRIVE_LABEL[s]}` : 'Diligent, the everyday level'
                    })() }, ...DRIVE_LEVELS.map((l) => ({ id: l.id as DrivePick, label: l.label, hint: l.hint }))]).map((o) => {
                      const on = o.id === drive
                      return (
                        <button
                          key={o.id}
                          role="radio"
                          aria-checked={on}
                          onClick={() => pickDrive(o.id)}
                          disabled={!!saving}
                          className={`flex min-w-0 items-baseline gap-2 rounded-lg border px-2.5 py-1.5 text-left transition-colors disabled:cursor-wait ${
                            on ? 'border-amber-500/50 bg-amber-500/10' : 'border-zinc-800 hover:border-zinc-700 hover:bg-zinc-900'
                          }`}
                        >
                          <span className={`shrink-0 text-xs font-medium ${on ? 'text-amber-400' : 'text-zinc-200'}`}>{o.label}</span>
                          <span className="min-w-0 truncate text-[10px] text-zinc-500">{o.hint}</span>
                        </button>
                      )
                    })}
                  </div>
                  <button
                    type="button" role="switch" aria-checked={driveExtra} aria-label="Extra work at Ambitious"
                    onClick={toggleDriveExtra} disabled={!!saving}
                    className="mt-2 flex w-full items-start gap-3 rounded-lg border border-zinc-800 px-3 py-2.5 text-left transition-colors hover:border-zinc-700 hover:bg-zinc-900 disabled:cursor-wait"
                  >
                    <span className="mt-0.5"><SwitchTrack on={driveExtra} /></span>
                    <span className="min-w-0">
                      <span className="block text-xs font-medium text-zinc-200">At Ambitious, add the obvious next step</span>
                      <span className="block text-[11px] leading-relaxed text-zinc-500">
                        Once the asked work is done, it may do one more thing nobody asked for — reading and writing
                        files only, nothing sent, run or scheduled — and lists it under the answer. Off: Ambitious
                        works like Persistent.
                      </span>
                    </span>
                  </button>
                </section>
              )}
              {rephrase !== null && (
                <section>
                  <SectionTitle icon={PenLine} title="Rewrite requests" saving={saving === 'rephrase'} saved={rephraseSaved} />
                  <button
                    type="button" role="switch" aria-checked={rephrase} onClick={toggleRephrase} disabled={!!saving}
                    className="mt-1.5 flex w-full items-start gap-3 rounded-lg border border-zinc-800 px-3 py-2.5 text-left transition-colors hover:border-zinc-700 hover:bg-zinc-900 disabled:cursor-wait"
                  >
                    <span className="mt-0.5"><SwitchTrack on={rephrase} /></span>
                    <span className="min-w-0">
                      <span className="block text-xs font-medium text-zinc-200">Rewrite a long request before starting</span>
                      <span className="block text-[11px] leading-relaxed text-zinc-500">
                        An extra AI call tidies a long, mixed request (links, columns, file names) into a structured brief first.
                        Older models needed it; current ones follow your words as written, so it's off unless you turn it on.
                        Applies from its next message.
                      </span>
                    </span>
                  </button>
                </section>
              )}
              {course !== null && (
                <section>
                  <SectionTitle icon={Compass} title="Keep on course" saving={saving === 'course'} saved={courseSaved} />
                  <button
                    type="button" role="switch" aria-checked={course.jevConnected && course.enabled}
                    onClick={toggleCourse} disabled={!!saving || !course.jevConnected}
                    className="mt-1.5 flex w-full items-start gap-3 rounded-lg border border-zinc-800 px-3 py-2.5 text-left transition-colors hover:border-zinc-700 hover:bg-zinc-900 disabled:cursor-not-allowed disabled:opacity-70"
                  >
                    <span className="mt-0.5"><SwitchTrack on={course.jevConnected && course.enabled} /></span>
                    <span className="min-w-0">
                      <span className="block text-xs font-medium text-zinc-200">Check progress with Jev</span>
                      <span className="block text-[11px] leading-relaxed text-zinc-500">
                        Every few steps of a long task Jev checks whether the work still serves your request and how far
                        along it is, and reminds the agent when it drifts. The agent always gets a reminder of your request
                        either way. Applies from its next message.
                      </span>
                      {!course.jevConnected && (
                        <span className="mt-1 block text-[11px] leading-relaxed text-zinc-400">
                          Needs a Jev key — Connections → Jev.
                        </span>
                      )}
                    </span>
                  </button>
                </section>
              )}
              {selfSwitch !== null && !locked && (
                <section>
                  <SectionTitle icon={Shuffle} title="Switch models" saving={saving === 'switch'} saved={selfSwitchSaved} />
                  <button
                    type="button" role="switch" aria-checked={selfSwitch} onClick={toggleSelfSwitch} disabled={!!saving}
                    className="mt-1.5 flex w-full items-start gap-3 rounded-lg border border-zinc-800 px-3 py-2.5 text-left transition-colors hover:border-zinc-700 hover:bg-zinc-900 disabled:cursor-wait"
                  >
                    <span className="mt-0.5"><SwitchTrack on={selfSwitch} /></span>
                    <span className="min-w-0">
                      <span className="block text-xs font-medium text-zinc-200">Pick a smarter or cheaper model on its own</span>
                      <span className="block text-[11px] leading-relaxed text-zinc-500">
                        For one task at a time it may move to another model of the same provider and key — a smarter one for
                        hard work, a cheaper one for simple work — and tells you when it does. Off, it switches only when you
                        ask or pick a model in the chat box. Applies from its next message.
                      </span>
                    </span>
                  </button>
                </section>
              )}
              {!locked && (kind === 'docker' || kind === 'process') && (
                <section>
                  <TeamUpSetting kind={kind} identifier={key} title />
                </section>
              )}
              {eco !== null && (
                <section>
                  <SectionTitle icon={Leaf} title="Eco mode" saving={saving === 'eco'} saved={ecoSaved} />
                  <button
                    type="button" role="switch" aria-checked={eco.enabled || !!eco.locked} onClick={toggleEco}
                    disabled={!!saving || !!eco.locked}
                    className={`mt-1.5 flex w-full items-start gap-3 rounded-lg border border-zinc-800 px-3 py-2.5 text-left transition-colors hover:border-zinc-700 hover:bg-zinc-900 disabled:cursor-not-allowed ${
                      eco.locked ? 'opacity-60 hover:border-zinc-800 hover:bg-transparent' : ''}`}
                  >
                    <span className="mt-0.5"><SwitchTrack on={eco.enabled || !!eco.locked} /></span>
                    <span className="min-w-0">
                      <span className="block text-xs font-medium text-zinc-200">Compact instructions and a small set of tools</span>
                      <span className="block text-[11px] leading-relaxed text-zinc-500">
                        About two-thirds shorter instructions and only the everyday tools: suits small and local models,
                        and costs less. Strong models do better with it off — full instructions, with tool search below
                        keeping the tool descriptions in check. Applies from its next message.
                      </span>
                    </span>
                  </button>
                  {eco.locked && (
                    <p className="mt-1.5 text-[11px] leading-snug text-zinc-500">
                      {eco.locked === 'nano'
                        ? 'Nano mode is on, and it includes Eco mode.'
                        : "Turned on in this agent's config.yaml (context.micro_instructions), so it stays on."}
                    </p>
                  )}
                </section>
              )}
              <section>
                {/* Tool search (tool_search.py): saved at once, read on every message. */}
                <SectionTitle icon={PackageSearch} title="Tool search" saving={false} />
                <div className="mt-1.5">
                  <ToolSearchSetting kind={kind} identifier={key} eco={eco ? eco.enabled || !!eco.locked : undefined} />
                </div>
              </section>
              {kind === 'process' && (
                // The email meant for it (colleagues.py): saved at once, no restart.
                <section>
                  <SectionTitle icon={Mail} title="Email" saving={false} />
                  <AgentMailSetting slug={key} agentName={agent.name} compact />
                </section>
              )}
            </div>
          </div>
        )}
        {error && (
          <div className="flex items-start gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" /> {error}
          </div>
        )}
      </div>

      <div role="tabpanel" className={tab === 'reasoning' ? 'min-h-0 flex-1 overflow-y-auto overscroll-contain p-5 lg:p-6' : 'hidden'}>
        <KioskReasoningSettings key={modelRev} kind={kind} agentKey={key} />
      </div>

      {(pendingRestart || restarted) && (
        <div className="shrink-0 border-t border-zinc-800 px-5 py-3">
          {pendingRestart ? (
            <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300">
              <span className="min-w-0 flex-1">
                {running ? 'Saved. It applies once the agent restarts.' : 'Saved. It applies the next time the agent starts.'}
              </span>
              {running && (
                <button
                  onClick={restart}
                  disabled={restarting}
                  className="flex shrink-0 items-center gap-1 rounded-md bg-amber-500/20 px-2 py-1 font-medium hover:bg-amber-500/30 disabled:opacity-60"
                >
                  {restarting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RotateCw className="h-3.5 w-3.5" />}
                  Restart now
                </button>
              )}
            </div>
          ) : (
            <p className="flex items-center gap-1.5 text-xs text-emerald-700 dark:text-emerald-400">
              <Check className="h-3.5 w-3.5" /> Restarting — it's back in a moment.
            </p>
          )}
        </div>
      )}
    </AgentDialog>
  )
}

function TextField({ label, value, onChange, placeholder, hint, type = 'text', disabled = false }: {
  label: string
  value: string
  onChange: (v: string) => void
  placeholder?: string
  hint?: string
  type?: 'text' | 'password'
  disabled?: boolean
}) {
  return (
    <label className="block min-w-0">
      <span className="mb-1 block text-[11px] font-medium text-zinc-400">{label}</span>
      <input
        type={type}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        disabled={disabled}
        spellCheck={false}
        autoComplete={type === 'password' ? 'new-password' : 'off'}
        className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-200 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none disabled:cursor-not-allowed disabled:text-zinc-400 disabled:opacity-70"
      />
      {hint && <span className="mt-1 block text-[11px] leading-snug text-zinc-500">{hint}</span>}
    </label>
  )
}

function SectionTitle({ icon: Icon, title, saving, saved = false }: { icon: typeof Info; title: string; saving: boolean; saved?: boolean }) {
  return (
    <h3 className="mb-1 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-zinc-400">
      <Icon className="h-3.5 w-3.5" />
      {title}
      {saving && <Loader2 className="h-3 w-3 animate-spin text-zinc-500" />}
      {saved && <span className="flex items-center gap-0.5 normal-case tracking-normal text-emerald-600 dark:text-emerald-400"><Check className="h-3 w-3" />saved</span>}
    </h3>
  )
}

// ── Instructions, insights & skills ──
//
// Three tabs. Instructions: the owner's standing instructions, added to the
// agent's system prompt in every conversation — saved where the agent cards
// keep them; open chats are told at once, so they apply from its next reply.
// Insights: what the agent remembers between conversations; Skills: the
// procedures it follows — both read from the agent itself
// (KioskInsightsPanel, KioskSkillsPanel). All stay mounted, so switching
// keeps unsaved text and a search.

const MAX_INSTRUCTIONS = 64_000  // the server's limit

type MindTab = 'instructions' | 'insights' | 'skills'

export function KioskAgentInstructionsDialog({ agent, initialTab = 'instructions', onClose }: {
  agent: KioskAgent & { kind: 'docker' | 'process' }
  initialTab?: MindTab
  onClose: () => void
}) {
  const { kind, startKey: key } = agent
  const cards = () => (kind === 'docker' ? useContainerStore.getState() : useProcessStore.getState())
  const [saved] = useState(() => cards().getFleetInstructions(key))
  const [text, setText] = useState(saved)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [tab, setTab] = useState<MindTab>(initialTab)
  const [total, setTotal] = useState<number | null>(null)
  const [skillCount, setSkillCount] = useState<number | null>(null)
  const dirty = text.trim() !== saved.trim()
  // Insights live in the agent: a stopped one has none to show.
  const up = agent.reachable && agent.port > 0
  const address = useMemo(() => (up ? { host: agent.host, port: agent.port, auth: agent.auth } : null),
    [up, agent.host, agent.port, agent.auth])
  const onTotal = useCallback((n: number) => setTotal(n), [])
  const onSkills = useCallback((n: number) => setSkillCount(n), [])

  const save = async () => {
    setSaving(true); setError('')
    try {
      await cards().setFleetInstructions(key, text.trim())
      useChatStore.getState().resendFleetIdentity(agent.id)
      useNotificationStore.getState().add('info', 'Instructions saved', `${agent.name} follows them from its next reply.`)
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setSaving(false)
    }
  }

  const close = () => {
    if (saving) return
    if (dirty && !confirm('Discard the changes to its instructions?')) return
    onClose()
  }

  return (
    <AgentDialog title="Instructions, insights & skills" icon={BookOpen} agentName={agent.name} size="lg" onClose={close}>
      <div className="shrink-0 border-b border-zinc-800 p-2">
        <div className="grid grid-cols-3 rounded-xl bg-zinc-900 p-1 wide:max-w-md" role="tablist">
          <TabButton on={tab === 'instructions'} onClick={() => setTab('instructions')} icon={BookOpen} iconClass="text-violet-400" label="Instructions">
            {dirty && <span className="h-1.5 w-1.5 rounded-full bg-amber-500" title="Not saved yet" />}
          </TabButton>
          <TabButton on={tab === 'insights'} onClick={() => setTab('insights')} icon={Brain} iconClass="text-amber-400" label="Insights">
            {total !== null && <TabCount n={total} />}
          </TabButton>
          <TabButton on={tab === 'skills'} onClick={() => setTab('skills')} icon={Wand2} iconClass="text-sky-400" label="Skills">
            {skillCount !== null && <TabCount n={skillCount} />}
          </TabButton>
        </div>
      </div>

      <div role="tabpanel" className={tab === 'instructions' ? 'flex min-h-0 flex-1 flex-col' : 'hidden'}>
        <div className="flex min-h-0 flex-1 flex-col gap-3 px-5 pb-4 pt-4">
          <p className="shrink-0 text-xs leading-relaxed text-zinc-500">
            What {agent.name} should always keep in mind — tone, format, house rules, or things about
            you and your work. They go with every conversation and apply from its next reply.
          </p>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={MAX_INSTRUCTIONS}
            autoFocus={initialTab === 'instructions'}
            placeholder={'For example:\n- Answer in British English\n- Keep answers short, with bullet points\n- Cite your sources\n- I run a small bakery in Zagreb'}
            className="min-h-[12rem] w-full flex-1 resize-none rounded-xl border border-zinc-700 bg-zinc-950 px-4 py-3 text-sm leading-relaxed text-zinc-200 placeholder-zinc-600 focus:border-violet-500/60 focus:outline-none wide:font-mono wide:text-[13px]"
          />
          {text.length > MAX_INSTRUCTIONS * 0.9 && (
            <p className="shrink-0 text-right text-[11px] text-amber-700 dark:text-amber-400">
              {text.length.toLocaleString()} / {MAX_INSTRUCTIONS.toLocaleString()} characters
            </p>
          )}
          {error && (
            <div className="flex shrink-0 items-start gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" /> Couldn't save them: {error}
            </div>
          )}
        </div>
        <div className="flex shrink-0 items-center justify-end gap-2 border-t border-zinc-800 px-5 py-3.5">
          <span className="mr-auto hidden text-[11px] text-zinc-500 wide:inline">
            {dirty ? 'Not saved yet' : `${text.trim().length.toLocaleString()} characters`}
          </span>
          <button
            onClick={close}
            disabled={saving}
            className="rounded-lg px-3.5 py-2 text-sm font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            onClick={save}
            disabled={saving || !dirty}
            className="flex items-center gap-1.5 rounded-lg bg-violet-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-violet-500 disabled:opacity-50"
          >
            {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
            Save
          </button>
        </div>
      </div>

      <div role="tabpanel" className={tab === 'insights' ? 'min-h-0 flex-1' : 'hidden'}>
        <KioskInsightsPanel address={address} agentName={agent.name} onTotal={onTotal} />
      </div>
      <div role="tabpanel" className={tab === 'skills' ? 'min-h-0 flex-1' : 'hidden'}>
        <KioskSkillsPanel address={address} agentName={agent.name} onTotal={onSkills} />
      </div>
    </AgentDialog>
  )
}

function TabCount({ n }: { n: number }) {
  return <span className="rounded-full bg-zinc-700/70 px-1.5 text-[10px] font-semibold tabular-nums text-zinc-300">{n}</span>
}

function TabButton({ on, onClick, icon: Icon, iconClass, label, children }: {
  on: boolean
  onClick: () => void
  icon: typeof Info
  iconClass: string
  label: string
  children?: ReactNode
}) {
  return (
    <button
      role="tab"
      aria-selected={on}
      onClick={onClick}
      className={`flex h-9 items-center justify-center gap-1.5 rounded-lg text-sm font-medium transition-colors ${
        on ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-300'
      }`}
    >
      <Icon className={`h-4 w-4 ${iconClass}`} />
      {label}
      {children}
    </button>
  )
}

// ── Remove ──

export function KioskRemoveAgentDialog({ agent, busy, under, onRemove, onOpenLibrary, onOpenData, onClose }: {
  agent: KioskAgent
  /** At work right now (in a chat open here). */
  busy: boolean
  /** The agents under it (agent_family), and where they would move up to. */
  under?: { names: string[]; upTo: string }
  /** Removes it (and, with "remove", the agents under it); rejects with what went wrong. */
  onRemove: (family: 'up' | 'remove') => Promise<void>
  /** Opens the File library on its files — to keep some before they go. */
  onOpenLibrary?: () => void
  /** Opens the Data library on its tables — likewise. */
  onOpenData?: () => void
  onClose: () => void
}) {
  const [removing, setRemoving] = useState(false)
  const [error, setError] = useState('')
  const [family, setFamily] = useState<'up' | 'remove'>('up')
  const cancelRef = useRef<HTMLButtonElement>(null)
  useEffect(() => { cancelRef.current?.focus() }, [])
  const n = under?.names.length ?? 0

  const remove = async () => {
    setRemoving(true); setError('')
    try {
      await onRemove(n ? family : 'up')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setRemoving(false)
    }
  }

  return (
    <AgentDialog title="Remove agent" icon={Trash2} agentName={agent.name} onClose={removing ? () => {} : onClose}>
      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain p-5">
        <div className="flex items-start gap-3">
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-red-500/10 text-red-600 dark:text-red-400">
            <AlertTriangle className="h-[18px] w-[18px]" />
          </span>
          <div className="min-w-0 text-sm text-zinc-300">
            <p className="font-medium text-zinc-100">Remove {agent.name} for good?</p>
            <p className="mt-1 text-zinc-400">
              {busy ? 'It is working right now — that stops. ' : ''}
              It is switched off and deleted from this deck, with everything it keeps:
            </p>
            <ul className="mt-2 list-disc space-y-0.5 pl-5 text-[13px] text-zinc-400">
              <li>its conversations and what it remembers</li>
              <li>its files and datastore tables</li>
              <li>its settings, and the scheduled tasks that run it</li>
            </ul>
            <p className="mt-2 font-medium text-red-600 dark:text-red-400">This can't be undone.</p>
          </div>
        </div>
        {under && n > 0 && (
          <fieldset className="space-y-1.5 rounded-xl border border-zinc-800 p-3">
            <legend className="px-1 text-xs font-medium text-zinc-400">
              {n === 1 ? `${under.names[0]} sits under ${agent.name}` : `${n} agents sit under ${agent.name}: ${under.names.join(', ')}`}
            </legend>
            {([
              ['up', n === 1 ? `Keep it: it moves up to ${under.upTo}` : `Keep them: they move up to ${under.upTo}`],
              ['remove', n === 1 ? 'Remove it too, with everything it keeps' : `Remove all ${n} too, with everything they keep`],
            ] as const).map(([value, label]) => (
              <label key={value} className="flex cursor-pointer items-start gap-2.5 rounded-lg px-2 py-1.5 text-sm text-zinc-300 hover:bg-zinc-800/50">
                <input type="radio" name="family" value={value} checked={family === value} onChange={() => setFamily(value)}
                  disabled={removing} className="mt-0.5 accent-violet-600" />
                <span className={value === 'remove' ? 'text-red-700 dark:text-red-300' : ''}>{label}</span>
              </label>
            ))}
          </fieldset>
        )}
        {(onOpenLibrary || onOpenData) && (
          <div className="space-y-2">
            {onOpenLibrary && (
              <KeepLink icon={LibraryBig} iconClass="text-violet-600 dark:text-violet-400" onClick={onOpenLibrary} disabled={removing}>
                Want to keep a file? Download it from the <span className="font-medium text-zinc-200">File library</span> first.
              </KeepLink>
            )}
            {onOpenData && (
              <KeepLink icon={Database} iconClass="text-emerald-600 dark:text-emerald-400" onClick={onOpenData} disabled={removing}>
                Want to keep a table? Download it from the <span className="font-medium text-zinc-200">Data library</span> first.
              </KeepLink>
            )}
          </div>
        )}
        {error && (
          <div className="flex items-start gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" /> Couldn't remove it: {error}
          </div>
        )}
      </div>
      <div className="flex shrink-0 items-center justify-end gap-2 border-t border-zinc-800 px-5 py-3.5">
        <button
          ref={cancelRef}
          onClick={onClose}
          disabled={removing}
          className="rounded-lg px-3.5 py-2 text-sm font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-50"
        >
          Cancel
        </button>
        <button
          onClick={remove}
          disabled={removing}
          className="flex items-center gap-1.5 rounded-lg bg-red-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-red-500 disabled:opacity-60"
        >
          {removing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Trash2 className="h-4 w-4" />}
          {removing ? 'Removing…' : n && family === 'remove' ? `Remove ${n + 1} agents` : 'Remove agent'}
        </button>
      </div>
    </AgentDialog>
  )
}

/** A way from the removal to the library that holds something of the agent's. */
function KeepLink({ icon: Icon, iconClass, onClick, disabled, children }: {
  icon: typeof Info
  iconClass: string
  onClick: () => void
  disabled: boolean
  children: ReactNode
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className="flex w-full items-center gap-2.5 rounded-xl border border-zinc-800 bg-zinc-900/60 px-3.5 py-2.5 text-left text-xs text-zinc-400 transition-colors hover:border-violet-500/40 hover:bg-zinc-800/60 disabled:opacity-50"
    >
      <Icon className={`h-4 w-4 shrink-0 ${iconClass}`} />
      <span>{children}</span>
    </button>
  )
}
