// Settings → Connected systems (plan §5.14): the tools of the agent's MCP
// servers and HTTP APIs that its visitors may use. They run on the owner's
// connection, so the owner ticks them one by one; nothing is ticked at first.

import { useEffect, useState } from 'react'
import { Braces, ChevronDown, Globe, Loader2, TriangleAlert, UserRound } from 'lucide-react'
import { getConnections, type ConnectedSystem, type Connections } from '../../services/publicAgents'
import { MAX_CONNECTED_TOOLS, countTools } from './connections'

const FOLDED = 6

function toggle(c: Connections, server: string, tool: string, on: boolean): Connections {
  const have = c[server] || []
  const next = on ? [...new Set([...have, tool])] : have.filter((t) => t !== tool)
  const out = { ...c }
  if (next.length) out[server] = next
  else delete out[server]
  return out
}

function ServerBlock({ server, value, onChange }: {
  server: ConnectedSystem
  value: Connections
  onChange: (next: Connections) => void
}) {
  const [open, setOpen] = useState(false)
  const picked = new Set(value[server.name] || [])
  const tools = open ? server.tools : server.tools.slice(0, FOLDED)
  const Icon = server.kind === 'api' ? Braces : Globe
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40">
      <div className="flex flex-wrap items-center gap-2 px-3.5 py-2.5">
        <Icon className="h-3.5 w-3.5 text-zinc-500" />
        <span className="text-sm font-medium text-zinc-200">{server.name}</span>
        {server.kind && (
          <span className="rounded-full border border-zinc-700 px-1.5 py-px text-[10px] text-zinc-400">
            {server.kind === 'api' ? 'API' : 'MCP'}
          </span>
        )}
        {server.deck_wide && (
          <span className="rounded-full border border-zinc-700 px-1.5 py-px text-[10px] text-zinc-400">Deck-wide</span>
        )}
        {server.visitor?.mode && (
          <span className="inline-flex items-center gap-1 rounded-full border border-violet-500/30 bg-violet-500/10 px-1.5 py-px text-[10px] text-violet-600 dark:text-violet-300"
            title="Each visitor's calls go out on their own account; set on Connections → MCP servers">
            <UserRound className="h-2.5 w-2.5" />
            {server.visitor.mode === 'oauth' ? 'Visitors sign in' : 'Visitors’ own key'}
            {' · '}{server.visitor.connected} connected
          </span>
        )}
        <span className="ml-auto text-[11px] tabular-nums text-zinc-500">
          {picked.size ? `${picked.size} of ${server.tools.length} for visitors` : `${server.tools.length} tool${server.tools.length === 1 ? '' : 's'}`}
        </span>
      </div>
      {server.error && (
        <p className="flex items-center gap-1 border-t border-zinc-800 px-3.5 py-2 text-[11px] text-amber-600 dark:text-amber-400">
          <TriangleAlert className="h-3 w-3" />{server.error}
        </p>
      )}
      {server.tools.length > 0 && (
        <ul className="divide-y divide-zinc-800 border-t border-zinc-800">
          {tools.map((t) => {
            const id = `conn-${server.name}-${t.name}`
            return (
              <li key={t.name}>
                <label htmlFor={id} className="flex cursor-pointer items-start gap-3 px-3.5 py-2 hover:bg-zinc-900/60">
                  <input id={id} type="checkbox" checked={picked.has(t.name)}
                    onChange={(e) => onChange(toggle(value, server.name, t.name, e.target.checked))}
                    className="mt-0.5 h-4 w-4 shrink-0 accent-violet-600" />
                  <span className="min-w-0">
                    <span className="block font-mono text-xs text-zinc-200">{t.name}</span>
                    {t.description && <span className="mt-0.5 block text-[11px] leading-relaxed text-zinc-500">{t.description}</span>}
                  </span>
                </label>
              </li>
            )
          })}
        </ul>
      )}
      {server.tools.length > FOLDED && (
        <button type="button" onClick={() => setOpen((v) => !v)}
          className="flex w-full items-center justify-center gap-1 border-t border-zinc-800 py-1.5 text-[11px] text-zinc-400 hover:text-zinc-200">
          <ChevronDown className={`h-3 w-3 transition-transform ${open ? 'rotate-180' : ''}`} />
          {open ? 'Fewer' : `All ${server.tools.length} tools`}
        </button>
      )}
    </div>
  )
}

export function ConnectionsList({ agentRef, value, onChange }: {
  agentRef: string
  value: Connections
  onChange: (next: Connections) => void
}) {
  const [servers, setServers] = useState<ConnectedSystem[] | null>(null)
  const [process, setProcess] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let live = true
    getConnections(agentRef)
      .then((r) => { if (live) { setServers(r.servers); setProcess(r.process) } })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : 'Could not read the connections') })
    return () => { live = false }
  }, [agentRef])

  if (error) return <p className="text-xs text-amber-600 dark:text-amber-400">{error}</p>
  if (servers === null) {
    return <p className="flex items-center gap-2 text-xs text-zinc-500"><Loader2 className="h-3.5 w-3.5 animate-spin" />Reading this agent’s connections…</p>
  }
  if (!process) {
    return <p className="text-xs text-zinc-500">Only an agent that runs on this deck as a process can give its visitors connected tools.</p>
  }
  if (servers.length === 0) {
    return (
      <p className="rounded-xl border border-dashed border-zinc-800 px-3.5 py-3 text-xs leading-relaxed text-zinc-500">
        This agent has no MCP servers or APIs yet. Add one under Connections → MCP servers (an
        HTTP API is one of the types there), then pick its tools here.
      </p>
    )
  }
  const count = countTools(value)
  return (
    <div className="space-y-2.5">
      {servers.map((s) => <ServerBlock key={s.name} server={s} value={value} onChange={onChange} />)}
      <p className={`text-[11px] tabular-nums ${count > MAX_CONNECTED_TOOLS ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
        {count ? `${count} of at most ${MAX_CONNECTED_TOOLS} tools for visitors` : 'Visitors use none of them.'}
      </p>
    </div>
  )
}
