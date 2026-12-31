import { useEffect, useRef, useState, type ComponentType } from 'react'
import { Brain, ChevronDown, ChevronLeft, ChevronRight, Cpu, Gauge, Smile, SlidersHorizontal } from 'lucide-react'
import { useDriveStore } from '../../stores/driveStore'
import { useFeelStore } from '../../stores/feelStore'
import { useReasoningStore } from '../../stores/reasoningStore'
import { DRIVE_LABEL, type DrivePick } from '../../services/driveLevels'
import { feelInfo } from '../../services/feels'
import { EFFORT_SHORT, LEVEL_LABEL, autoLevel, effortNow, type ReasoningProfile } from '../../utils/reasoningEffort'
import { modelNow, type ModelSwitchInfo } from '../../utils/modelSwitch'
import { ModelOptions } from './ModelMenu'
import { EffortOptions } from './EffortMenu'
import { DriveOptions } from './DriveMenu'
import { FeelOptions } from './FeelMenu'

type Sub = 'model' | 'effort' | 'drive' | 'feel'

/** Below this width a submenu opens in the menu's place, not beside it. */
const SIDE_BY_SIDE_MIN = 900

const TONE: Record<Sub, string> = {
  model: 'text-sky-500', effort: 'text-violet-500', drive: 'text-amber-500', feel: 'text-pink-500',
}

// How the agent runs this conversation, in one button of the composer: the
// model, how hard it thinks (reasoning effort), how far it pushes to finish
// (Drive) and how it talks with you ("I feel…"). Each opens as a submenu —
// beside the menu on a wide screen, in its place on a phone. The button names
// the model and adds the picks that aren't Auto.
export function RunMenu({ agentId, modelSwitch, reasoning, disabled, compact }: {
  agentId: string
  modelSwitch?: ModelSwitchInfo | null
  reasoning?: ReasoningProfile | null
  disabled?: boolean
  /** Phone: the icon only; the menu spans the composer box. */
  compact?: boolean
}) {
  const [open, setOpen] = useState(false)
  const [sub, setSub] = useState<Sub | null>(null)
  // A submenu in the menu's place (a phone, or no room beside it).
  const [stacked, setStacked] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const storedEffort = useReasoningStore((s) => s.byAgent[agentId])
  const drive: DrivePick = useDriveStore((s) => s.byAgent[agentId]) ?? 'auto'
  const mood = feelInfo(useFeelStore((s) => s.byAgent[agentId]) ?? 'auto')

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) { setOpen(false); setSub(null) }
    }
    // Esc: out of a submenu first, then the menu.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.preventDefault()
      if (sub) setSub(null)
      else setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open, sub])

  const model = modelSwitch ? modelNow(modelSwitch) : null
  const effort = reasoning ? effortNow(storedEffort, reasoning) : null
  const effortLabel = !effort || !reasoning ? ''
    : effort.pick === 'auto' ? `Auto · ${LEVEL_LABEL[autoLevel(reasoning, mood?.thinkAtLeast)]}` : LEVEL_LABEL[effort.pick]
  const driveLabel = drive === 'auto' ? 'Auto' : DRIVE_LABEL[drive]
  const feelLabel = mood?.label ?? 'The usual'
  const changed = (!!model && !model.onDefault) || (!!effort && effort.pick !== 'auto') || drive !== 'auto' || !!mood
  const extras = [
    effort && effort.pick !== 'auto' ? EFFORT_SHORT[effort.pick] : '',
    drive !== 'auto' ? DRIVE_LABEL[drive] : '',
    mood ? mood.short ?? mood.label : '',
  ].filter(Boolean)
  const summary = [
    model ? `Model: ${model.name}` : '',
    effort ? `Reasoning effort: ${effortLabel}` : '',
    `Drive: ${driveLabel}`,
    `I feel: ${feelLabel}`,
  ].filter(Boolean).join(' · ')

  const close = () => { setOpen(false); setSub(null) }
  const toggle = () => {
    if (open) { close(); return }
    setStacked(!!compact || window.innerWidth < SIDE_BY_SIDE_MIN)
    setSub(null)
    setOpen(true)
  }
  const panel = 'overflow-hidden rounded-2xl border border-zinc-700 bg-zinc-900 shadow-2xl'

  return (
    // Phone: the menu spans the composer box (its positioned ancestor), as
    // the skills menu does — anchored to the button it would run off-screen.
    <div className={compact ? 'shrink-0' : 'relative min-w-0 shrink'} ref={ref}>
      <button
        type="button"
        onClick={toggle}
        disabled={disabled}
        aria-expanded={open}
        aria-haspopup="menu"
        aria-label={`How it runs — ${summary}`}
        title={`${summary} — click to change`}
        data-run-menu
        className={`relative flex h-9 max-w-full items-center rounded-lg border text-sm transition-colors disabled:opacity-40 ${
          compact ? 'w-9 justify-center' : 'gap-1.5 px-2.5'
        } ${
          open ? 'border-violet-500/40 bg-violet-500/10 text-zinc-100'
            : changed ? 'border-violet-500/30 text-zinc-200 hover:bg-zinc-800'
            : 'border-zinc-700 text-zinc-300 hover:bg-zinc-800'
        }`}
      >
        <SlidersHorizontal className={`h-4 w-4 shrink-0 ${changed ? 'text-violet-500' : 'text-zinc-500'}`} />
        {compact ? (
          changed && <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-violet-500" />
        ) : <>
          <span className="min-w-0 truncate">{model ? model.name : effort ? effortLabel : `Drive: ${driveLabel}`}</span>
          {extras.length > 0 && <span className="shrink-0 whitespace-nowrap text-zinc-500">· {extras.join(' · ')}</span>}
          <ChevronDown className={`h-3.5 w-3.5 shrink-0 text-zinc-500 transition-transform ${open ? 'rotate-180' : ''}`} />
        </>}
      </button>
      {open && (
        <div className={`absolute bottom-full z-40 mb-2 ${compact ? 'inset-x-0' : 'left-0'}`}>
          <div className="relative">
            {(!sub || !stacked) && (
              <div role="menu" aria-label="How it runs" className={`${panel} ${compact ? '' : 'w-72'}`} data-run-menu-list>
                <div className="border-b border-zinc-800 px-4 py-2.5">
                  <div className="text-sm font-medium text-zinc-200">How it runs</div>
                  <div className="text-xs text-zinc-500">For this conversation, until you change it</div>
                </div>
                <div className="p-1.5">
                  {model && (
                    <RunRow kind="model" icon={Cpu} label="Model" value={model.name} changed={!model.onDefault}
                      active={sub === 'model'} hover={!stacked} onOpen={setSub} />
                  )}
                  {effort && (
                    <RunRow kind="effort" icon={Brain} label="Reasoning effort" value={effortLabel}
                      changed={effort.pick !== 'auto'} active={sub === 'effort'} hover={!stacked} onOpen={setSub} />
                  )}
                  <RunRow kind="drive" icon={Gauge} label="Drive" value={driveLabel} changed={drive !== 'auto'}
                    active={sub === 'drive'} hover={!stacked} onOpen={setSub} />
                  <RunRow kind="feel" icon={Smile} label="I feel…" value={feelLabel} changed={!!mood}
                    active={sub === 'feel'} hover={!stacked} onOpen={setSub} />
                </div>
              </div>
            )}
            {sub && (
              <div
                className={`${panel} ${stacked ? (compact ? '' : 'w-80') : 'absolute bottom-0 left-full ml-2 w-80'}`}
                data-run-submenu={sub}
              >
                {stacked && (
                  <button
                    type="button"
                    onClick={() => setSub(null)}
                    className="flex w-full items-center gap-1 border-b border-zinc-800 px-3 py-2 text-xs font-medium text-zinc-400 hover:text-zinc-200"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" /> How it runs
                  </button>
                )}
                {sub === 'model' && modelSwitch && <ModelOptions containerId={agentId} info={modelSwitch} onDone={close} />}
                {sub === 'effort' && reasoning && <EffortOptions agentId={agentId} profile={reasoning} onDone={close} />}
                {sub === 'drive' && <DriveOptions agentId={agentId} onDone={close} />}
                {sub === 'feel' && <FeelOptions agentId={agentId} onDone={close} />}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function RunRow({ kind, icon: Icon, label, value, changed, active, hover, onOpen }: {
  kind: Sub
  icon: ComponentType<{ className?: string }>
  label: string
  value: string
  changed: boolean
  active: boolean
  /** Side by side: pointing at a row opens its submenu. */
  hover: boolean
  onOpen: (kind: Sub) => void
}) {
  return (
    <button
      type="button"
      role="menuitem"
      aria-haspopup="listbox"
      aria-expanded={active}
      onClick={() => onOpen(kind)}
      onMouseEnter={hover ? () => onOpen(kind) : undefined}
      data-run-row={kind}
      className={`flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left transition-colors ${
        active ? 'bg-zinc-800' : 'hover:bg-zinc-800'
      }`}
    >
      <Icon className={`h-4 w-4 shrink-0 ${changed ? TONE[kind] : 'text-zinc-500'}`} />
      <span className="min-w-0 flex-1">
        <span className="block text-[15px] font-medium text-zinc-100">{label}</span>
        <span className="block truncate text-sm text-zinc-400">{value}</span>
      </span>
      <ChevronRight className="h-4 w-4 shrink-0 text-zinc-500" />
    </button>
  )
}
