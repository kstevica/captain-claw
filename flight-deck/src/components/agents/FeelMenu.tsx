import { Check } from 'lucide-react'
import { useFeelStore } from '../../stores/feelStore'
import { FEELS, type FeelPick } from '../../services/feels'

// The "I feel…" list in the composer's run menu (RunMenu): how Captain talks
// with you, from a quick chat to everything it knows. The pick is kept per
// agent and travels with every message sent to it.
export function FeelOptions({ agentId, onDone }: { agentId: string; onDone: () => void }) {
  const pick: FeelPick = useFeelStore((s) => s.byAgent[agentId]) ?? 'auto'
  const setFeel = useFeelStore((s) => s.setFeel)
  const choose = (p: FeelPick) => { setFeel(agentId, p); onDone() }
  return (
    <div role="listbox" aria-label="I feel…">
      <div className="border-b border-zinc-800 px-4 py-2.5">
        <div className="text-sm font-medium text-zinc-200">I feel…</div>
        <div className="text-xs text-zinc-500">How it talks with you</div>
      </div>
      <div className="max-h-[min(50vh,24rem)] overflow-y-auto p-1.5">
        <FeelRow active={pick === 'auto'} title="The usual" hint="It answers the way it always does" onClick={() => choose('auto')} />
        {FEELS.map((f) => (
          <FeelRow key={f.id} active={pick === f.id} title={f.label} hint={f.hint} onClick={() => choose(f.id)} />
        ))}
      </div>
      <div className="border-t border-zinc-800 px-4 py-2 text-xs text-zinc-500">
        Changes how replies read, not how well the work is done.
      </div>
    </div>
  )
}

function FeelRow({ active, title, hint, onClick }: {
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
        active ? 'bg-pink-500/10' : 'hover:bg-zinc-800'
      }`}
    >
      <span className="min-w-0 flex-1">
        <span className="block text-[15px] font-medium text-zinc-100">{title}</span>
        <span className="block text-sm text-zinc-400">{hint}</span>
      </span>
      {active && <Check className="h-4 w-4 shrink-0 text-pink-500" />}
    </button>
  )
}
