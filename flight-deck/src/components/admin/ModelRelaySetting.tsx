import { useEffect, useRef } from 'react'
import { Switch } from './Switch'
import { fetchConfig, type SystemConfig } from './deckConfig'

// The deck's model relay (flight_deck/llm_relay.py): one LiteLLM for all the
// deck's agents, so none of them loads its own. A switch, and a line saying how
// the relay runs now. The Admin page and the console's Settings share it.

export const MODEL_RELAY_TITLE = 'Model relay'
export const MODEL_RELAY_HINT =
  'The deck’s agents send their model calls to one shared LiteLLM instead of each loading its own, about 150 MB less memory per agent. Flight Deck’s own calls go there too. Agents started after a change follow it; agents already running keep what they started with until they restart.'

// On for the deck: FD_LLM_RELAY when it decides, else the admin setting.
function modelRelayOn(cfg: SystemConfig): boolean {
  return cfg.llm_relay_from_env ? cfg.llm_relay_env_on === true : cfg.llm_relay_enabled
}

type Tone = 'muted' | 'ok' | 'warn' | 'error'

function modelRelayLine(cfg: SystemConfig): { text: string; tone: Tone } | null {
  const status = cfg.llm_relay_status
  const on = modelRelayOn(cfg)
  if (cfg.llm_relay_unavailable) {
    return { text: `Can’t run on this deck: ${cfg.llm_relay_unavailable}.`, tone: 'warn' }
  }
  if (status?.running) {
    return on
      ? { text: `Running${status.port ? ` on port ${status.port}` : ''}.`, tone: 'ok' }
      : { text: 'Still running for the agents started with it; it stops when they do.', tone: 'muted' }
  }
  if (on) {
    return status?.error
      ? { text: `Not running: ${status.error}`, tone: 'error' }
      : { text: 'Starting…', tone: 'muted' }
  }
  return null
}

const TONE: Record<Tone, string> = {
  muted: 'text-zinc-500',
  ok: 'text-emerald-600 dark:text-emerald-400',
  warn: 'text-amber-600 dark:text-amber-400',
  error: 'text-red-600 dark:text-red-400',
}

/** How the relay runs now, and who decides: goes under the setting's hint. */
export function ModelRelayLine({ config }: { config: SystemConfig }) {
  const line = modelRelayLine(config)
  return (
    <>
      {config.llm_relay_from_env && (
        <span className="mt-1 block text-zinc-500">
          FD_LLM_RELAY sets this for the deck ({config.llm_relay_env_on ? 'on' : 'off'}); change it there.
        </span>
      )}
      {line && <span role="status" className={`mt-1 block ${TONE[line.tone]}`}>{line.text}</span>}
    </>
  )
}

export function ModelRelaySetting({ config, busy, onToggle, onRefresh }: {
  config: SystemConfig
  busy: boolean
  onToggle: () => void
  // The deck's settings read again while the relay starts.
  onRefresh: (next: SystemConfig) => void
}) {
  const on = modelRelayOn(config)
  const status = config.llm_relay_status
  // Starting takes a few seconds (LiteLLM loads in the relay), and stopping
  // happens after the save answers: look again every 2 s, for up to a minute,
  // until it runs (or says why it doesn't) or has stopped. One that stays on
  // for the agents started with it is looked at for that minute only.
  const changing = on
    ? !config.llm_relay_unavailable && !status?.running && !status?.error
    : !!status?.running
  const tries = useRef(0)
  useEffect(() => {
    if (!changing) { tries.current = 0; return }
    if (tries.current >= 30) return
    const timer = window.setTimeout(() => {
      tries.current += 1
      fetchConfig()
        .then((next) => { if (next.llm_relay_status) onRefresh(next) })
        .catch(() => {})
    }, 2000)
    return () => window.clearTimeout(timer)
  }, [changing, config, onRefresh])

  return (
    <Switch
      on={on}
      // FD_LLM_RELAY decides; or it can't run here (turning it off stays possible).
      disabled={busy || !!config.llm_relay_from_env || (!!config.llm_relay_unavailable && !on)}
      label={MODEL_RELAY_TITLE}
      onToggle={onToggle}
    />
  )
}
