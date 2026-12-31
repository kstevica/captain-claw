import { Check } from 'lucide-react'
import { useFeelStore } from '../../stores/feelStore'
import { useReasoningStore } from '../../stores/reasoningStore'
import { feelInfo } from '../../services/feels'
import {
  LEVEL_HINT, LEVEL_LABEL, autoLevel, effortNow, sortLevels, type EffortPick, type ReasoningProfile,
} from '../../utils/reasoningEffort'

// The reasoning-effort list in the composer's run menu (RunMenu): how hard
// the agent thinks before answering. It offers the levels the agent's model
// has, plus Auto (the model's own default); the pick is kept per agent and
// travels with every message sent to it.

export function EffortOptions({ agentId, profile, onDone }: {
  agentId: string
  profile: ReasoningProfile
  onDone: () => void
}) {
  const stored = useReasoningStore((s) => s.byAgent[agentId])
  const setEffort = useReasoningStore((s) => s.setEffort)
  const { pick } = effortNow(stored, profile)
  const levels = sortLevels(profile.levels)
  // Miss(ter) Know-It-All thinks harder than the model would by itself.
  const mood = feelInfo(useFeelStore((s) => s.byAgent[agentId]) ?? 'auto')
  const auto = autoLevel(profile, mood?.thinkAtLeast)
  const autoHint = auto === profile.default
    ? `The model's default — ${LEVEL_LABEL[auto].toLowerCase()}`
    : `${LEVEL_LABEL[auto]}, for ${mood?.label}`
  const choose = (p: EffortPick) => { setEffort(agentId, p); onDone() }
  return (
    <div role="listbox" aria-label="Reasoning effort">
      <div className="border-b border-zinc-800 px-4 py-2.5">
        <div className="text-sm font-medium text-zinc-200">Reasoning effort</div>
        <div className="text-xs text-zinc-500">How hard the agent thinks before it answers</div>
      </div>
      <div className="max-h-[min(50vh,24rem)] overflow-y-auto p-1.5">
        <EffortRow
          active={pick === 'auto'}
          title="Auto"
          hint={autoHint}
          onClick={() => choose('auto')}
        />
        {levels.map((lvl) => (
          <EffortRow
            key={lvl}
            active={pick === lvl}
            title={LEVEL_LABEL[lvl]}
            hint={LEVEL_HINT[lvl]}
            tag={lvl === profile.default ? 'default' : undefined}
            onClick={() => choose(lvl)}
          />
        ))}
      </div>
      {profile.note && (
        <div className="border-t border-zinc-800 px-4 py-2 text-xs text-zinc-500">{profile.note}</div>
      )}
    </div>
  )
}

function EffortRow({ active, title, hint, tag, onClick }: {
  active: boolean
  title: string
  hint: string
  tag?: string
  onClick: () => void
}) {
  return (
    <button
      type="button"
      role="option"
      aria-selected={active}
      onClick={onClick}
      className={`flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left transition-colors ${
        active ? 'bg-violet-500/10' : 'hover:bg-zinc-800'
      }`}
    >
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-2 text-[15px] font-medium text-zinc-100">
          {title}
          {tag && <span className="rounded bg-zinc-800 px-1.5 py-px text-[10px] font-normal uppercase tracking-wide text-zinc-400">{tag}</span>}
        </span>
        <span className="block truncate text-sm text-zinc-400">{hint}</span>
      </span>
      {active && <Check className="h-4 w-4 shrink-0 text-violet-500" />}
    </button>
  )
}
