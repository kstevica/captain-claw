/** The folded line over a turn's activity. A step is a tool call: what the
 *  agent only wrote along the way is words, and never counts as one — a turn
 *  that did nothing must not read "worked through 4 steps". */
export function activityLine(agentName: string, toolCalls: number, live: boolean): string {
  const steps = `${toolCalls} step${toolCalls !== 1 ? 's' : ''}`
  if (live) return toolCalls ? `${agentName} is on it · ${steps} so far` : `${agentName} is on it`
  return toolCalls ? `${agentName} worked through ${steps}` : `${agentName} wrote along the way · no steps recorded`
}

/** What a turn did on the person's Mac, counted by the agent's code (never by
 *  the model): the line under its reply. */
export interface MacReceipt {
  text: string
  acted: number
}

/** A frame's or a log row's receipt, or undefined. */
export function macReceipt(raw: unknown): MacReceipt | undefined {
  if (!raw || typeof raw !== 'object') return undefined
  const r = raw as Record<string, unknown>
  const text = typeof r.text === 'string' ? r.text.trim().slice(0, 300) : ''
  return text ? { text, acted: Number(r.acted) || 0 } : undefined
}
