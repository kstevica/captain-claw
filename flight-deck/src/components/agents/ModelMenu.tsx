import { Check } from 'lucide-react'
import { useChatStore } from '../../stores/chatStore'
import { isModel, priceText, type ModelChoice, type ModelSwitchInfo } from '../../utils/modelSwitch'

// The model list in the composer's run menu (RunMenu): the other models of
// the agent's own provider (same key, same endpoint) it can run this
// conversation on — the agent's configured model is the default. The pick is
// the agent's, kept with the conversation; the agent can switch too (when
// asked, or on its own when its owner allows), and the menu follows.

export function ModelOptions({ containerId, info, onDone }: {
  containerId: string
  info: ModelSwitchInfo
  onDone: () => void
}) {
  const switchModel = useChatStore((s) => s.switchModel)
  const current = info.choices.find((c) => isModel(info.current, c.model)) ?? null
  const choose = (c: ModelChoice) => {
    onDone()
    if (current && c.model === current.model && !info.turnOnly) return
    switchModel(containerId, c.default ? 'default' : c.model)
  }
  return (
    <div role="listbox" aria-label="Model">
      <div className="border-b border-zinc-800 px-4 py-2.5">
        <div className="text-sm font-medium text-zinc-200">Model</div>
        <div className="text-xs text-zinc-500">Its provider's models, on the same key — for this conversation</div>
      </div>
      <div className="max-h-[min(50vh,24rem)] overflow-y-auto p-1.5">
        {info.choices.map((c) => {
          const active = !!current && c.model === current.model
          const hint = [c.label, c.note, priceText(c.price)].filter(Boolean).join(' · ')
          return (
            <button
              key={c.model}
              type="button"
              role="option"
              aria-selected={active}
              onClick={() => choose(c)}
              className={`flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left transition-colors ${
                active ? 'bg-sky-500/10' : 'hover:bg-zinc-800'
              }`}
            >
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2 text-[15px] font-medium text-zinc-100">
                  <span className="truncate">{c.name}</span>
                  {c.default && <Tag>default</Tag>}
                  {active && info.turnOnly && <Tag>this turn</Tag>}
                </span>
                <span className="block truncate text-sm text-zinc-400" title={`${c.model}${hint ? ` — ${hint}` : ''}`}>
                  {hint || c.model}
                </span>
              </span>
              {active && <Check className="h-4 w-4 shrink-0 text-sky-500" />}
            </button>
          )
        })}
      </div>
      <div className="border-t border-zinc-800 px-4 py-2 text-xs text-zinc-500">
        {info.selfSwitch
          ? 'It may also pick a smarter or cheaper one for a task on its own, and tells you when it does.'
          : 'It switches only when you pick here or ask it. Agent settings can let it pick on its own.'}
      </div>
    </div>
  )
}

function Tag({ children }: { children: string }) {
  return (
    <span className="shrink-0 rounded bg-zinc-800 px-1.5 py-px text-[10px] font-normal uppercase tracking-wide text-zinc-400">
      {children}
    </span>
  )
}
