import { fdFetch } from './notifications'
import type { Publishing, VisitorPot } from './publicAgents'

// Studio (creators mode C4, plan §5.4): a creator's own workspace — their
// agents, their public pages and their use against their plan.

/** One page as Studio's list shows it. */
export interface StudioPage {
  slug: string
  path: string
  title: string
  accent: string
  /** Public now (made private: false, the row stays). */
  on: boolean
  paused: boolean
  /** Paused by the deck: '' | 'not_creator' | 'suspended' | 'breaker'… */
  held: string
  taken_down: { reason: string; at: string } | null
  visitors_today: number
  replies: { running: number; waiting: number }
}

export interface StudioAgent {
  ref: string
  slug: string
  name: string
  runtime: string
  /** running, asleep (wakes when needed), stopped; '' when it can't be told. */
  status: '' | 'running' | 'asleep' | 'stopped'
  avatar_key: string
  public: StudioPage | null
}

/** A model a new agent may run on (the creator's tier set). */
export interface StudioTier { id: string; label: string; use: string; model: string }

export interface Studio {
  mode: 'off' | 'all' | 'selected'
  full_captain: boolean
  publishing: Publishing
  usage: {
    pages: { public: number; cap: number | null }
    replies: { running: number; waiting: number; cap: number | null }
    visitors_today: number
    pot: VisitorPot
    /** Today on the deck's keys at list prices, their own turns and visitors' together. */
    spend_today: { usd: number; unpriced_tokens: number }
  }
  /** Whose keys pay for their agents: own (their Library set), team, byok, none. */
  keys: string
  tiers: StudioTier[]
  agents: StudioAgent[]
}

export async function getStudio(): Promise<Studio> {
  const r = await fdFetch('/fd/studio')
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<Studio>
}
