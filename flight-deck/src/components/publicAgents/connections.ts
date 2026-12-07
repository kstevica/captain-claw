// The console's pick of connected tools visitors may use (plan §5.14).

import type { Connections } from '../../services/publicAgents'

export const MAX_CONNECTED_TOOLS = 32

export function countTools(c: Connections): number {
  return Object.values(c).reduce((n, tools) => n + tools.length, 0)
}

/** The pick as a stable string, to compare a draft with what is saved. */
export function connectionsKey(c: Connections): string {
  return JSON.stringify(Object.keys(c).sort().filter((s) => c[s].length).map((s) => [s, [...c[s]].sort()]))
}
