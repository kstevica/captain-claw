import { useEffect, useState } from 'react'
import { ArrowRight, KeyRound } from 'lucide-react'
import { initials } from '../../utils/initials'

// ── The deck's public agents on its sign-in and sign-up pages: anyone can
// open one without an account (its own page at /a/<address>). Flight Deck
// lists those whose owner left "Show on the sign-in page" on and that can
// chat now (GET /fd/public/agents, public_agent_routes.listed_agents). A page
// that gives new visitors a code of their own says "Start"; one that needs a
// code from its owner says so. Nothing shows when there are none.

interface ListedAgent {
  slug: string
  path: string
  title: string
  tagline: string
  accent: string
  status: 'open' | 'asleep'
  /** New visitors get a code of their own: they start at once. */
  auto: boolean
}

const SHOWN = 4
const HEX = /^#[0-9a-f]{6}$/i

/** White on the colour when it reads well, else near-black (a yellow). */
function inkOn(hex: string): string {
  const ch = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  })
  const lum = 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
  return 1.05 / (lum + 0.05) >= 3 ? '#ffffff' : '#111114'
}

async function fetchListed(): Promise<ListedAgent[]> {
  const r = await fetch('/fd/public/agents', { credentials: 'same-origin', cache: 'no-store' })
  if (!r.ok) return []
  const body = (await r.json()) as { agents?: unknown }
  return Array.isArray(body.agents) ? (body.agents as ListedAgent[]).filter((a) => a && typeof a.path === 'string' && a.path.startsWith('/a/')) : []
}

export function PublicAgentsList() {
  const [agents, setAgents] = useState<ListedAgent[]>([])
  const [all, setAll] = useState(false)

  useEffect(() => {
    let live = true
    fetchListed().then((list) => { if (live) setAgents(list) }).catch(() => { /* none shown */ })
    return () => { live = false }
  }, [])

  if (!agents.length) return null
  const shown = all ? agents : agents.slice(0, SHOWN)

  return (
    <section aria-labelledby="fd-public-agents" className="mt-7">
      <div className="flex items-center gap-3 pb-3">
        <div className="h-px flex-1 bg-white/10" />
        <h3 id="fd-public-agents" className="text-xs font-medium text-white/60">
          Or talk to {agents.length === 1 ? 'our assistant' : 'one of our assistants'} — no account needed
        </h3>
        <div className="h-px flex-1 bg-white/10" />
      </div>
      <ul className="space-y-2">
        {shown.map((a) => {
          const accent = HEX.test(a.accent) ? a.accent : '#7c5cff'
          return (
            <li key={a.slug}>
              <a
                href={a.path}
                className="group flex items-center gap-3 rounded-xl border border-white/[0.08] bg-white/[0.03] px-3.5 py-3 transition-colors hover:border-white/15 hover:bg-white/[0.06] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60"
              >
                <span className="relative shrink-0">
                  <span
                    aria-hidden="true"
                    className="flex h-10 w-10 select-none items-center justify-center rounded-[12px] text-[13px] font-semibold tracking-tight shadow-sm"
                    style={{ background: accent, color: inkOn(accent) }}
                  >
                    {initials(a.title)}
                  </span>
                  {a.status === 'open' && (
                    <span aria-hidden="true" className="absolute -bottom-0.5 -right-0.5 h-3 w-3 rounded-full bg-emerald-400 ring-2 ring-[#07070f]" />
                  )}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium text-white/90">{a.title}</span>
                  <span className="block truncate text-xs text-white/50">
                    {a.tagline || (a.auto ? 'Start chatting right away' : 'Open it with your access code')}
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-1 text-xs font-medium text-white/55 transition-colors group-hover:text-white/90">
                  {a.auto ? 'Start' : <><KeyRound className="h-3.5 w-3.5" aria-hidden="true" /> Code</>}
                  <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" aria-hidden="true" />
                </span>
              </a>
            </li>
          )
        })}
      </ul>
      {agents.length > SHOWN && (
        <button
          type="button"
          onClick={() => setAll((v) => !v)}
          className="mx-auto mt-3 block rounded-lg px-2 py-1 text-xs font-medium text-white/55 transition-colors hover:text-white/85"
        >
          {all ? 'Show fewer' : `Show all ${agents.length}`}
        </button>
      )}
    </section>
  )
}
