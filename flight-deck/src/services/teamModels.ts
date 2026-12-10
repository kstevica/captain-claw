// The models the team's published tier sets run — what Agent settings offers
// an agent on the team's tiers (PUT /fd/agent-model with team_tier: the deck
// gives it the team's key and the tier's sizes). Keys never reach the browser:
// a published tier says "@system" or nothing.

import type { TierSet } from './tierConfig'

export interface TeamModel {
  provider: string
  model: string
  /** The tier's endpoint as published ("" for the provider's own). */
  baseUrl: string
  /** The sets and tiers that run it, e.g. "Team · fast, reason". */
  where: string
}

// A provider's own endpoint, as some configs spell it out (endpoints.py).
const PROVIDER_OWN: Record<string, string[]> = {
  openrouter: ['https://openrouter.ai/api/v1'],
  openai: ['https://api.openai.com/v1'],
  anthropic: ['https://api.anthropic.com', 'https://api.anthropic.com/v1'],
  xai: ['https://api.x.ai/v1'],
}

/** An endpoint as the deck compares them (endpoints.endpoint_of). */
export function endpointOf(provider: string, baseUrl: string): string {
  const name = provider.trim().toLowerCase()
  const url = baseUrl.trim().replace(/\/+$/, '').toLowerCase().replace('://localhost', '://127.0.0.1')
  return `${name}|${(PROVIDER_OWN[name] || []).includes(url) ? '' : url}`
}

/** The model name without a provider prefix ("openai/gpt-x" → "gpt-x"), lowercased. */
function bare(model: string): string {
  const m = model.trim()
  return m.slice(m.lastIndexOf('/') + 1).toLowerCase()
}

export function sameTeamModel(a: { provider: string; model: string; baseUrl: string }, b: TeamModel): boolean {
  return bare(a.model) === bare(b.model) && endpointOf(a.provider, a.baseUrl) === endpointOf(b.provider, b.baseUrl)
}

/** Every model the published sets run, once each, in the sets' order. */
export function teamModelsFrom(sets: TierSet[]): TeamModel[] {
  const out: (TeamModel & { tiers: Map<string, string[]> })[] = []
  for (const set of sets) {
    for (const [tierName, tier] of Object.entries(set?.tiers || {})) {
      const model = String(tier?.model || '').trim()
      if (!model) continue
      const entry = { provider: String(tier.provider || '').trim(), model, baseUrl: String(tier.base_url || '').trim() }
      let found = out.find((m) => sameTeamModel(entry, m))
      if (!found) {
        found = { ...entry, where: '', tiers: new Map() }
        out.push(found)
      }
      const name = String(set.name || '').trim() || 'Team'
      found.tiers.set(name, [...(found.tiers.get(name) || []), tierName])
    }
  }
  return out.map(({ tiers, ...m }) => ({
    ...m,
    where: [...tiers].map(([set, names]) => `${set} · ${names.join(', ')}`).join('; '),
  }))
}

/** A custom endpoint's host[:port] for a label — never its path or query. */
export function endpointHost(baseUrl: string): string {
  try {
    const url = new URL(baseUrl.includes('://') ? baseUrl : `http://${baseUrl}`)
    return url.host
  } catch {
    return ''
  }
}
