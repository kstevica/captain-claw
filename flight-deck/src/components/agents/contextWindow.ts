// The chat's context meter: what the agent's last request carried, split
// into the parts that use the context window. The agent measures it on every
// request (agent_context_mixin._build_messages → last_context_window) and
// sends it with each turn's `usage` frame and with `session_info`.

export interface ContextWindow {
  budget: number               // the window the agent packs into (tokens)
  used: number                 // everything the last request sent
  systemTokens: number
  historyTokens: number
  historyBudget: number        // room left for history after prompt + tools
  compactionThreshold: number  // history share at which older messages fold
  toolCount: number
  includedMessages: number
  droppedMessages: number
  reasoningTokens: number
  sections: Record<string, number>
  systemParts: Record<string, number>
}

export interface ContextPart {
  key: string
  label: string
  hint: string
  tokens: number
  color: string                // Tailwind bg class
}

export interface ContextBreakdown {
  parts: ContextPart[]         // non-empty parts, in a fixed order
  used: number
  budget: number
  free: number
  pct: number                  // used / budget, 0..100+ (rounded)
  compactAt: number            // total tokens at which history is compacted (0: unknown)
}

const num = (v: unknown): number => {
  const n = Number(v)
  return Number.isFinite(n) && n > 0 ? n : 0
}

const numMap = (v: unknown): Record<string, number> => {
  if (!v || typeof v !== 'object' || Array.isArray(v)) return {}
  const out: Record<string, number> = {}
  for (const [k, val] of Object.entries(v as Record<string, unknown>)) {
    const n = num(val)
    if (n) out[k] = n
  }
  return out
}

/** The agent's `context_window` dict, or null when it measured nothing yet. */
export function parseContextWindow(raw: unknown): ContextWindow | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const r = raw as Record<string, unknown>
  const budget = num(r.context_budget_tokens)
  const used = num(r.estimated_input_tokens) || num(r.prompt_tokens_with_tools) || num(r.prompt_tokens)
  if (!budget || !used) return null
  const threshold = Number(r.compaction_threshold)
  return {
    budget,
    used,
    systemTokens: num(r.system_tokens),
    historyTokens: num(r.history_tokens),
    historyBudget: num(r.history_budget_tokens),
    compactionThreshold: Number.isFinite(threshold) && threshold > 0 ? threshold : 0,
    toolCount: num(r.tool_count),
    includedMessages: num(r.included_messages),
    droppedMessages: num(r.dropped_messages),
    reasoningTokens: num(r.reasoning_tokens),
    sections: numMap(r.sections),
    systemParts: numMap(r.system_parts),
  }
}

/** The parts of the window, in the order the meter shows them. */
export function contextBreakdown(w: ContextWindow): ContextBreakdown {
  const s = w.sections
  const sp = w.systemParts
  const hasSections = Object.keys(s).length > 0
  const partsInPrompt = (sp.tools || 0) + (sp.skills || 0) + (sp.profile || 0) + (sp.team || 0) + (sp.memory || 0)
  const toolSchemas = s.tool_schemas || 0
  const raw: ContextPart[] = [
    {
      key: 'messages', label: 'Messages', color: 'bg-blue-500',
      hint: 'Earlier conversation and your message',
      tokens: hasSections
        ? (s.prior_history || 0) + (s.turn_message || 0) + (s.btw || 0)
        : w.historyTokens,
    },
    {
      key: 'turn', label: "This turn's steps", color: 'bg-violet-500',
      hint: 'Tool calls and their results so far in the turn',
      tokens: s.current_chain || 0,
    },
    {
      key: 'tools', label: 'Tools', color: 'bg-orange-500',
      hint: w.toolCount ? `${w.toolCount} tools: descriptions and schemas` : 'Tool descriptions and schemas',
      tokens: toolSchemas + (sp.tools || 0),
    },
    {
      key: 'system', label: 'System prompt', color: 'bg-zinc-400',
      hint: 'How the agent works: rules and instructions',
      tokens: Math.max(0, (w.systemTokens || (s.system_static || 0) + (s.system_dynamic || 0)) - partsInPrompt),
    },
    {
      key: 'skills', label: 'Skills', color: 'bg-teal-500',
      hint: 'The skills the agent can use',
      tokens: sp.skills || 0,
    },
    {
      key: 'profile', label: 'Profile & shared context', color: 'bg-pink-500',
      hint: 'Who it works for, its personality, shared context',
      tokens: sp.profile || 0,
    },
    {
      key: 'team', label: 'Team', color: 'bg-amber-400',
      hint: 'The other agents it works with',
      tokens: sp.team || 0,
    },
    {
      key: 'memory', label: 'Memory & notes', color: 'bg-emerald-500',
      hint: 'Recalled memory, insights and notes for this turn',
      tokens: (sp.memory || 0) + (s.context_block || 0),
    },
    {
      key: 'task', label: 'Task state', color: 'bg-lime-400',
      hint: 'Plan, to-dos and progress of the work at hand',
      tokens: s.live_notes || 0,
    },
    {
      key: 'images', label: 'Pictures', color: 'bg-rose-400',
      hint: 'Pictures the model sees',
      tokens: s.images || 0,
    },
  ]
  const counted = raw.reduce((sum, p) => sum + p.tokens, 0)
  // What the parts don't explain (a governed worker's reserve, rounding).
  const other = w.used - counted
  if (other > Math.max(50, w.used * 0.005)) {
    raw.push({ key: 'other', label: 'Other', color: 'bg-zinc-600', hint: 'Notes the parts above leave out', tokens: other })
  }
  const parts = raw.filter((p) => p.tokens > 0)
  const used = Math.max(w.used, counted)
  // Older messages are folded into a summary once the conversation outgrows
  // this share of the room history has (agent_session_mixin.compact_session).
  const fixed = used - (hasSections
    ? (s.prior_history || 0) + (s.turn_message || 0) + (s.btw || 0) + (s.current_chain || 0)
    : w.historyTokens)
  const compactAt = w.historyBudget && w.compactionThreshold
    ? Math.round(Math.max(0, fixed) + w.historyBudget * w.compactionThreshold)
    : 0
  return {
    parts,
    used,
    budget: w.budget,
    free: Math.max(0, w.budget - used),
    pct: Math.round((used / w.budget) * 100),
    compactAt: compactAt > 0 && compactAt < w.budget ? compactAt : 0,
  }
}

/** 326.7K, 1.2M, 840. */
export function fmtTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 100_000) return `${Math.round(n / 1000)}K`
  if (n >= 1000) return `${(n / 1000).toFixed(1)}K`
  return String(Math.round(n))
}

/** 27.9% — one decimal under 10%, whole above. */
export function fmtShare(tokens: number, budget: number): string {
  if (!budget) return ''
  const p = (tokens / budget) * 100
  if (p > 0 && p < 0.1) return '<0.1%'
  return `${p < 10 ? p.toFixed(1) : Math.round(p)}%`
}
