import { fdFetch } from './notifications'
import { refreshAccessToken, useAuthStore } from '../stores/authStore'
import type { Publishing, VisitorPot, VisitorsCost } from './publicAgents'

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
  /** What its visitors' turns cost, today and this week (C8). */
  visitors_cost?: VisitorsCost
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

/** Their training allowance today (usage_quota.training_status): what teaching their agents —
 *  exams, practice, reading their documents, drafting lessons — may spend, apart from their own day's. */
export interface TrainingAllowance {
  day: string
  resets_at: string
  /** No limit: an admin, or a deck without sign-in. */
  exempt: boolean
  /** On their own keys: no limit either. */
  byok: boolean
  /** limit 0 = unlimited. */
  tokens: { used: number; limit: number; remaining: number | null }
  byok_tokens: number
  blocked: boolean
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
    /** Their visitors' part, today and this week, all their pages (C8). */
    visitors_cost?: VisitorsCost
    /** What teaching their agents may still spend today (an older deck: none). */
    training?: TrainingAllowance
  }
  /** Whose keys pay for their agents: own (their Library set), team, byok, none. */
  keys: string
  tiers: StudioTier[]
  agents: StudioAgent[]
  /** Their own page, /u/<handle> (C5). */
  page: CreatorProfile
}

/** A creator's own page (creator_pages.py): what it says about them, and its address. */
export interface CreatorProfile {
  /** '' while they have none. */
  handle: string
  /** /u/<handle>, or ''. */
  path: string
  /** Their display name (Profile), shown as the page's title. */
  name: string
  bio: string
  /** An emoji, an uploaded picture's id, or nothing (their initials). */
  picture: { emoji: string } | { image: string } | Record<string, never>
  /** Addresses they let go, kept for them (and leading to the new one) until then. */
  held: { handle: string; until: string }[]
  /** Changed too often lately: when they may change the address again. */
  next_change: string | null
  changes: { max: number; days: number; hold_days: number }
  /** How long their visitors' conversations are kept (C7; GET/PUT /fd/studio/profile only). */
  retention?: Retention
}

/** Days visitors' conversations are kept (visitor_retention.py); 0 = no limit on that side. */
export interface Retention {
  /** Their own choice. */
  days: number
  /** The deck's maximum for every public page. */
  deck_max: number
  /** What holds: the shorter of the two. */
  effective: number
  /** What they may pick (none longer than the deck's maximum). */
  choices: number[]
}

export interface ProfileChange {
  handle?: string
  bio?: string
  /** A data URL for an uploaded picture; {} for none. */
  picture?: { emoji: string } | { image: string } | Record<string, never>
  retention_days?: number
}

/** Tell the deck a step of the creators' funnel only the page sees (C8). Never throws. */
export function noteStudioStep(step: 'started_agent'): void {
  void fdFetch('/fd/studio/funnel', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ step }),
  }).catch(() => undefined)
}

export async function getCreatorProfile(): Promise<CreatorProfile> {
  const r = await fdFetch('/fd/studio/profile')
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<CreatorProfile>
}

/** The deck's terms for creators (creator_terms.py, C7). */
export interface CreatorTerms {
  version: number
  text: string
  /** When an admin last changed them ('' for the deck's default). */
  updated_at: string
  /** The version they accepted, and when. */
  accepted: { version: number; at: string } | null
  /** Making a page public waits for them to accept this version. */
  needed: boolean
}

/** Accepting refused: the terms changed while they read them (``terms`` is the new version). */
export class TermsChanged extends Error {
  readonly terms: CreatorTerms
  constructor(message: string, terms: CreatorTerms) {
    super(message)
    this.terms = terms
  }
}

export async function getCreatorTerms(): Promise<CreatorTerms> {
  const r = await fdFetch('/fd/studio/terms')
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<CreatorTerms>
}

export async function acceptCreatorTerms(version: number): Promise<CreatorTerms> {
  const r = await fdFetch('/fd/studio/terms', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ version }),
  })
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    const d = body?.detail
    if (r.status === 409 && d && typeof d === 'object' && typeof d.text === 'string') {
      throw new TermsChanged(String(d.message || 'The terms changed.'), d as CreatorTerms)
    }
    throw new Error(typeof d === 'string' ? d : typeof d?.message === 'string' ? d.message : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<CreatorTerms>
}

export async function setCreatorProfile(change: ProfileChange): Promise<CreatorProfile> {
  const r = await fdFetch('/fd/studio/profile', {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(change),
  })
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<CreatorProfile>
}

/** The page's picture as anyone sees it (only once it has an address). */
export function creatorPictureUrl(p: CreatorProfile): string {
  return p.handle && 'image' in p.picture
    ? `/fd/public/creators/${encodeURIComponent(p.handle)}/picture?v=${p.picture.image.slice(0, 12)}`
    : ''
}

export async function getStudio(): Promise<Studio> {
  const r = await fdFetch('/fd/studio')
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<Studio>
}

/** What Describe it drafts (POST /fd/studio/draft): New public agent's steps, filled in. */
export interface StudioDraft {
  /** The closest template the creator may use. */
  template: string
  name: string
  welcome: string
  starters: string[]
  /** One of their tiers, or '' for the template's own. */
  tier: string
}

/** Draft a public agent from what its creator says and the documents they add
 *  (their names and the start of each are read; spends the training allowance). */
export async function draftStudioAgent(description: string, files: File[]): Promise<StudioDraft> {
  // No Content-Type: the browser sets the multipart boundary itself.
  const send = () => {
    const form = new FormData()
    form.append('description', description)
    for (const f of files) form.append('files', f)
    const { token, authEnabled } = useAuthStore.getState()
    return fetch('/fd/studio/draft', {
      method: 'POST', body: form, credentials: 'include',
      headers: authEnabled && token ? { Authorization: `Bearer ${token}` } : {},
    })
  }
  let r = await send()
  if (r.status === 401 && useAuthStore.getState().authEnabled && (await refreshAccessToken())) r = await send()
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Something went wrong (${r.status})`)
  }
  return r.json() as Promise<StudioDraft>
}
