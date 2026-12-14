/** Knowledge bases (/fd/kb): documents read once and kept by the person,
 *  searched by every agent they attach them to. The Library's Knowledge bases
 *  page, a knowledge base's own page, and an agent's Materials use these.
 *  Reading documents into one goes through the setup's read (agentPreset,
 *  with ``into``); browsing one through the knowledge browser (``kbSource``). */

import { useAuthStore, refreshAccessToken } from '../stores/authStore'
import type { KnowledgeSource } from './agentKnowledge'
import type { ApplyMode, ReadState, ReviewedPreset, SetupCounts, StagedDoc } from './agentPreset'
import { actAsHeaders } from './onboardingAs'

export interface KbAgent { slug: string; name: string; attached_at: number }

export interface KbDoc {
  /** The name it was given under ("lease.pdf"): what a read of it again names. */
  doc: string
  title: string
  summary: string
  use: string
  parts: number
  sections: number
  read: ReadState
}

export interface KbTable { name: string; doc: string; sheet: string | null; rows: number }

/** What it keeps as suggestions — how to work, found in its documents: offered to agents, never forced. */
export type KbSuggestions = Record<'rules' | 'escalation' | 'templates' | 'intents', number>

export interface KnowledgeBase {
  id: string
  name: string
  /** Unix seconds. */
  created: number
  updated: number
  version: number
  docs: number
  facts: number
  bytes: number
  /** Agents it is attached to. */
  users: number
  // One knowledge base's own page (GET /fd/kb/{id}) has these too.
  agents?: KbAgent[]
  documents?: KbDoc[]
  glossary?: number
  suggestions?: KbSuggestions
  tables?: KbTable[]
  /** The model that read it last. */
  model?: string
}

export interface KbApplied {
  ok: boolean
  mode: ApplyMode
  counts: SetupCounts
  totals: SetupCounts
  knowledge: string[]
  tables: string[]
  tables_made: number
  warnings: string[]
  kb: KnowledgeBase
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = (): Record<string, string> => {
    const { token, authEnabled } = useAuthStore.getState()
    return {
      ...(typeof init.body === 'string' ? { 'Content-Type': 'application/json' } : {}),
      ...(authEnabled && token ? { Authorization: `Bearer ${token}` } : {}),
      ...actAsHeaders(),
    }
  }
  const go = () => fetch(path, { ...init, headers: headers(), credentials: 'include', cache: 'no-store' })
  let res = await go()
  if (res.status === 401 && useAuthStore.getState().authEnabled && (await refreshAccessToken())) {
    res = await go()
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(typeof body.detail === 'string' ? body.detail : `${res.status}`)
  }
  return res.json()
}

const one = (id: string) => `/fd/kb/${encodeURIComponent(id)}`
const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) })
const qs = (q: Record<string, string | number>) =>
  new URLSearchParams(Object.entries(q).map(([k, v]) => [k, String(v)])).toString()

export const kbApi = {
  /** The person's knowledge bases, and how many documents one keeps. */
  list: () => call<{ bases: KnowledgeBase[]; max_docs: number }>('/fd/kb'),
  create: (name: string) => call<KnowledgeBase>('/fd/kb', json('POST', { name })),
  get: (id: string) => call<KnowledgeBase>(one(id)),
  rename: (id: string, name: string) => call<KnowledgeBase>(one(id), json('PATCH', { name })),
  remove: (id: string) => call<{ ok: boolean }>(one(id), { method: 'DELETE' }),
  /** Documents it keeps — not read, or partly — staged to read now (only what isn't read yet). */
  stage: (id: string, docs: string[]) => call<{ docs: StagedDoc[]; warnings: string[] }>(`${one(id)}/stage`, json('POST', { docs })),
  apply: (id: string, preset: ReviewedPreset, mode: ApplyMode) =>
    call<KbApplied>(`${one(id)}/apply`, json('POST', { preset, mode })),
  attach: (id: string, agent: string) =>
    call<{ attached: boolean; kb: KnowledgeBase }>(`${one(id)}/agents`, json('POST', { agent })),
  detach: (id: string, agent: string) =>
    call<{ detached: boolean; kb: KnowledgeBase }>(`${one(id)}/agents/${encodeURIComponent(agent)}`, { method: 'DELETE' }),
  /** The knowledge bases attached to one of the person's agents. */
  forAgent: (slug: string) => call<{ bases: KnowledgeBase[] }>(`/fd/kb/for/${encodeURIComponent(slug)}`),
}

/** A knowledge base, for the knowledge browser. */
export const kbSource = (id: string): KnowledgeSource => ({
  kind: 'kb',
  overview: () => call(`${one(id)}/browse`),
  doc: (doc) => call(`${one(id)}/browse/doc?${qs({ id: doc })}`),
  section: (doc, i, page = 1) => call(`${one(id)}/browse/section?${qs({ id: doc, i, page })}`),
  extra: (page) => call(`${one(id)}/browse/extra?${qs({ id: page })}`),
  search: (q, doc = '') => call(`${one(id)}/browse/search?${qs(doc ? { q, id: doc } : { q })}`),
})
