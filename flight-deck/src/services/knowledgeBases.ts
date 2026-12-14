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
export type KbSuggestionGroup = 'rules' | 'escalation' | 'templates' | 'intents'
export type KbSuggestions = Record<KbSuggestionGroup, number>

/** Its suggestions themselves (GET /fd/kb/{id}/suggestions), each group's in the order picks name them by. */
export interface KbSuggestionItems {
  id: string
  name: string
  rules: { text: string; always?: boolean }[]
  escalation: { text: string }[]
  templates: { name: string; body: string }[]
  intents: { name: string; when: string; steps: string[] }[]
}

/** Suggestions given to an agent: how many of each were new to it (``added``) of those picked (``given``),
 *  and its instructions' block — stored for its owner, or for this browser to put in. */
export interface KbGiven {
  added: KbSuggestions
  given: KbSuggestions
  stored: boolean
  instructions: string
  block: string
  running: boolean
}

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
  /** How the caller reaches it: their own, or shared with them to view (search, attach) or edit (also add documents). */
  access?: KbAccess
  /** Shared with the caller: whose it is. */
  owner_id?: string
  owner_name?: string
  // One knowledge base's own page (GET /fd/kb/{id}) has these too.
  agents?: KbAgent[]
  documents?: KbDoc[]
  glossary?: number
  suggestions?: KbSuggestions
  tables?: KbTable[]
  /** The model that read it last. */
  model?: string
  /** Agents of other people it is shared with that search it (its own page). */
  others?: number
  /** Made from a data room: it holds the room's anonymized files — tokens for every name. */
  room?: KbRoom
  /** Its own page: the caller's groups holding it, and their agents that search it through one of them. */
  groups?: { id: string; name: string }[]
  /** It reaches the caller only through a group shared with them: it goes with that group, never attached on its own. */
  via_group?: { id: string; name: string }
  through_groups?: { slug: string; name: string; groups: { id: string; name: string }[] }[]
}

/** A base in a group, as the caller sees it. */
export interface KbGroupBase {
  id: string
  name: string
  docs?: number
  bytes?: number
  access?: KbAccess
  owner_name?: string
  /** Its owner's view: false for a base shared with them — not passed on to people the group is shared with. */
  passed_on?: boolean
  /** Shared with the caller: false for a base someone else owns that isn't shared with them — not searched for them. */
  shared?: boolean
}

/** A group of knowledge bases: attached to an agent, it searches every base in it, as it is at the time. */
export interface KbGroup {
  id: string
  name: string
  created: number
  updated: number
  bases: KbGroupBase[]
  /** Documents in all its bases the caller reaches. */
  docs: number
  /** Agents it is attached to. */
  users: number
  /** The caller's own, or shared with them to view: they attach it to their agents, nothing more. */
  access?: 'owner' | 'view'
  /** Shared with the caller: whose it is. */
  owner_id?: string
  owner_name?: string
  /** Its own page: which of the caller's agents, and how many of other people's. */
  agents?: KbAgent[]
  others?: number
}

/** The bases in a group the caller reaches (a shared group's others aren't searched for them). */
export const groupReached = (g: KbGroup) => g.bases.filter((b) => b.shared !== false)

/** The agent's: bases attached to it, groups attached to it, and how many it searches in all (at most
 *  ``max_bases``) — and, past that, the ones it doesn't (a group shared with its owner grew). */
export interface KbForAgent {
  bases: KnowledgeBase[]
  groups: KbGroup[]
  searched: number
  max_bases: number
  left_out?: string[]
}

export interface KbRoom {
  codename: string
  /** When it was copied from the room (seconds); how many files went in; those held back (anonymized paths). */
  copied: number
  files: number
  held: string[]
  /** The room's id — for its owner only. */
  id?: string
}

/** What making or copying a base from a data room did. */
export interface KbRoomCopy {
  ok: boolean
  copied: number
  held: string[]
  tables_made: number
  warnings: string[]
  kb: KnowledgeBase
}

export type KbAccess = 'owner' | 'edit' | 'view'

/** A knowledge base made from an agent: what moved into it, and the agent's instructions' block as for KbGiven. */
export interface KbFromAgent {
  kb: KnowledgeBase
  moved: { knowledge: number; facts: number; glossary: number; tables: number }
  warnings: string[]
  stored: boolean
  instructions: string
  block: string
  running: boolean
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
  /** A new one holding a data room as Claude reads it (the room's owner only). */
  fromRoom: (room: string, name: string) => call<KbRoomCopy>('/fd/kb/from-room', json('POST', { room, name })),
  /** Copy its data room again, as the room is now: what it holds is replaced. */
  copyRoom: (id: string) => call<KbRoomCopy>(`${one(id)}/room/copy`, { method: 'POST' }),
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
  suggestions: (id: string) => call<KbSuggestionItems>(`${one(id)}/suggestions`),
  /** Give an agent it is attached to the suggestions picked (each group's by place; none named: all). */
  giveSuggestions: (id: string, agent: string, pick?: Partial<Record<KbSuggestionGroup, number[]>>) =>
    call<KbGiven>(`${one(id)}/agents/${encodeURIComponent(agent)}/suggestions`, json('POST', pick ? { pick } : {})),
  /** Move an agent's documents, facts, glossary and tables into a new knowledge base, attached back to it. */
  fromAgent: (agent: string, name: string) => call<KbFromAgent>('/fd/kb/from-agent', json('POST', { agent, name })),
  /** The knowledge bases attached to one of the person's agents. */
  forAgent: (slug: string) => call<KbForAgent>(`/fd/kb/for/${encodeURIComponent(slug)}`),
}

const group = (id: string) => `/fd/kb-groups/${encodeURIComponent(id)}`

/** Groups of knowledge bases (/fd/kb-groups): the person's own, and those shared with them. */
export const kbGroupsApi = {
  list: () => call<{ groups: KbGroup[]; max_bases: number }>('/fd/kb-groups'),
  create: (name: string, bases: string[] = []) => call<KbGroup>('/fd/kb-groups', json('POST', { name, bases })),
  get: (id: string) => call<KbGroup>(group(id)),
  rename: (id: string, name: string) => call<KbGroup>(group(id), json('PATCH', { name })),
  remove: (id: string) => call<{ ok: boolean }>(group(id), { method: 'DELETE' }),
  addBase: (id: string, kb: string) =>
    call<{ added: boolean; group: KbGroup }>(`${group(id)}/bases`, json('POST', { kb })),
  removeBase: (id: string, kb: string) =>
    call<{ removed: boolean; group: KbGroup }>(`${group(id)}/bases/${encodeURIComponent(kb)}`, { method: 'DELETE' }),
  /** Its bases that suggest how to work come back, to offer together. */
  attach: (id: string, agent: string) =>
    call<{ attached: boolean; suggestions: { id: string; name: string; count: number }[]; group: KbGroup }>(
      `${group(id)}/agents`, json('POST', { agent })),
  detach: (id: string, agent: string) =>
    call<{ detached: boolean; group: KbGroup }>(`${group(id)}/agents/${encodeURIComponent(agent)}`, { method: 'DELETE' }),
}

const SUGGESTION_WORDS: [KbSuggestionGroup, string, string][] = [
  ['rules', 'rule', 'rules'], ['intents', 'skill', 'skills'], ['templates', 'template', 'templates'],
  ['escalation', 'thing to ask you first', 'things to ask you first'],
]

export const suggestedTotal = (s?: KbSuggestions | null) =>
  s ? s.rules + s.escalation + s.templates + s.intents : 0

/** "3 rules, 1 skill and 2 templates". */
export function suggestedWords(s: KbSuggestions): string {
  const parts = SUGGESTION_WORDS.filter(([g]) => s[g] > 0).map(([g, one, many]) => `${s[g].toLocaleString()} ${s[g] === 1 ? one : many}`)
  return parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}` : parts[0] ?? ''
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
