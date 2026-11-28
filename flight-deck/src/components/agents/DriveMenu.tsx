import { Check } from 'lucide-react'
import { useDriveStore } from '../../stores/driveStore'
import { DRIVE_LEVELS, type DrivePick } from '../../services/driveLevels'

// The Drive list in the composer's run menu (RunMenu): how far Captain pushes
// to finish this turn, next to reasoning effort (how hard the model thinks).
// Auto leaves it to the agent's own default; the pick is kept per agent and
// travels with every message sent to it.
export function DriveOptions({ agentId, onDone }: { agentId: string; onDone: () => void }) {
  const pick: DrivePick = useDriveStore((s) => s.byAgent[agentId]) ?? 'auto'
  const setDrive = useDriveStore((s) => s.setDrive)
  const choose = (p: DrivePick) => { setDrive(agentId, p); onDone() }
  return (
    <div role="listbox" aria-label="Drive">
      <div className="border-b border-zinc-800 px-4 py-2.5">
        <div className="text-sm font-medium text-zinc-200">Drive</div>
        <div className="text-xs text-zinc-500">How far it pushes to finish what you asked</div>
      </div>
      <div className="max-h-[min(50vh,24rem)] overflow-y-auto p-1.5">
        <DriveRow active={pick === 'auto'} title="Auto" hint="The agent's own default" onClick={() => choose('auto')} />
        {DRIVE_LEVELS.map((lvl) => (
          <DriveRow key={lvl.id} active={pick === lvl.id} title={lvl.label} hint={lvl.hint} onClick={() => choose(lvl.id)} />
        ))}
      </div>
      <div className="border-t border-zinc-800 px-4 py-2 text-xs text-zinc-500">
        Higher levels take more steps and more tokens.
      </div>
    </div>
  )
}

function DriveRow({ active, title, hint, onClick }: {
  active: boolean
  title: string
  hint: string
  onClick: () => void
}) {
  return (
    <button
      type="button"
      role="option"
      aria-selected={active}
      onClick={onClick}
      className={`flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left transition-colors ${
        active ? 'bg-amber-500/10' : 'hover:bg-zinc-800'
      }`}
    >
      <span className="min-w-0 flex-1">
        <span className="block text-[15px] font-medium text-zinc-100">{title}</span>
        <span className="block text-sm text-zinc-400">{hint}</span>
      </span>
      {active && <Check className="h-4 w-4 shrink-0 text-amber-500" />}
    </button>
  )
}
