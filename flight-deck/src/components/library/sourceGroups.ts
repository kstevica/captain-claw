import type { Facet } from '../../services/fileLibraryApi'

// ── The libraries' agents filter, by what each agent is doing now ──
//
// Kept free of React and of the stores (a type import only), so
// sourceGroups.test.mjs runs it with plain `node --test`.

export type SourceState = 'active' | 'sleeping' | 'offline'

/** In the order the filter shows them. */
export const SOURCE_STATES: { id: SourceState; label: string }[] = [
  { id: 'active', label: 'Active' },
  { id: 'sleeping', label: 'Sleeping' },
  { id: 'offline', label: 'Offline' },
]

/** What the deck's agent list says of an agent. */
export interface AgentStatus { slug: string; status: string; asleep?: boolean }

export function sourceState(p: AgentStatus | undefined): SourceState {
  if (p?.status === 'running') return 'active'
  return p?.asleep ? 'sleeping' : 'offline'
}

/** The agents split into active, sleeping and offline, each in the order it
 *  came (the fullest first); a state nobody is in is left out. Null while the
 *  deck's agent list isn't here: nobody may be called offline for that. */
export function groupByState(agents: Facet[], processes: AgentStatus[]): { id: SourceState; label: string; facets: Facet[] }[] | null {
  if (!processes.length) return null
  const bySlug = new Map(processes.map((p) => [p.slug, p]))
  return SOURCE_STATES
    .map((s) => ({ ...s, facets: agents.filter((f) => sourceState(bySlug.get(f.id)) === s.id) }))
    .filter((g) => g.facets.length > 0)
}
