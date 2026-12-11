import { Switch } from './Switch'

// The memory guard (agent_memory_guard.py): an agent whose memory climbs past
// the limit is restarted and its owner told. A switch, and the limit:
// automatic (a quarter of the server's memory) or a size. The Admin page and
// the console's Settings share it.

export const AGENT_MEMORY_TITLE = 'Restart agents that use too much memory'
export const AGENT_MEMORY_HINT =
  'An agent whose memory (with the browser and programs it started) climbs past this limit is restarted, so it can’t take the server and everyone’s agents down. Its owner gets a note in the bell and in the agent’s chat; what it was doing at that moment stops. One that climbs back over 3 times in an hour is left off.'

const AUTO = 0
const OFF = -1
const CHOICES = [1024, 2048, 4096, 8192, 16384, 32768]

function sizeLabel(mb: number): string {
  return mb >= 1024 ? `${Number((mb / 1024).toFixed(1))} GB` : `${mb} MB`
}

export function AgentMemorySetting({ limitMb, autoMb, fromEnv, busy, onSave }: {
  limitMb: number
  autoMb?: number
  fromEnv?: boolean
  busy: boolean
  onSave: (limitMb: number) => void
}) {
  const on = limitMb !== OFF
  // A size set outside the list (the API takes 512 MB and up) stays pickable.
  const sizes = on && limitMb > 0 && !CHOICES.includes(limitMb)
    ? [...CHOICES, limitMb].sort((a, b) => a - b) : CHOICES
  return (
    <div className="flex items-center gap-3">
      {fromEnv && <span className="text-xs text-zinc-500">set for this deck by FD_AGENT_MEMORY_LIMIT_MB</span>}
      {on && (
        <select
          value={limitMb}
          disabled={busy || fromEnv}
          onChange={(e) => onSave(Number(e.target.value))}
          aria-label="Memory an agent may use"
          className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-sm text-zinc-200 focus:border-violet-500/60 focus:outline-none disabled:opacity-60"
        >
          <option value={AUTO}>{autoMb ? `over ${sizeLabel(autoMb)} (automatic)` : 'automatic (off: server memory unknown)'}</option>
          {sizes.map((mb) => <option key={mb} value={mb}>over {sizeLabel(mb)}</option>)}
        </select>
      )}
      <Switch
        on={on}
        disabled={busy || fromEnv}
        label={AGENT_MEMORY_TITLE}
        onToggle={() => onSave(on ? OFF : AUTO)}
      />
    </div>
  )
}
