// REST client for agent apps (/fd/agent-apps, agent_apps_routes.py): the
// owner's apps for an agent's visitors or members, "Describe it", the agent's
// HTML files, a preview's frame, and everyone's records. Members use theirs
// through /fd/agent-apps/use.

import { fdFetch } from './notifications'
import type { ValueStats } from '../components/library/columnFilters'

const BASE = '/fd/agent-apps'

export interface AppField { name: string; type: string }

export const FIELD_TYPES = ['text', 'integer', 'real', 'boolean', 'date', 'datetime', 'json'] as const

export interface AgentApp {
  id: string
  agent_ref: string
  name: string
  description: string
  icon: string
  table_name: string
  columns: AppField[]
  visitors: boolean
  members: boolean
  chat: boolean
  enabled: boolean
  position: number
  version: number
  created_at: string
  updated_at: string
  html?: string
}

export interface AppsState {
  apps: AgentApp[]
  guide: string
  /** A process agent: only those keep records for others. */
  process: boolean
  public: boolean
  max: number
}

/** What an app's HTML says about itself (its captain-app block). */
export interface Manifest { name?: string; description?: string; icon?: string; table?: string; columns?: AppField[] }

export interface AppDraft {
  name: string
  description: string
  icon: string
  html: string
  table: string
  columns: AppField[]
  chat: boolean
  enabled: boolean
}

export interface AgentHtmlFile { path: string; name: string; logical: string; size: number; modified: number | string | null }

export interface Who { kind: 'visitor' | 'member' | 'owner'; name: string; code_id?: string }

export interface Entries {
  columns: string[]
  rows: ({ _id: number; _who: Who } & Record<string, unknown>)[]
  /** How many records the search and filters leave. */
  total: number
  /** How many records in all. */
  all_total?: number
  /** Each column's stored type (text, integer, real, date, datetime, boolean…). */
  types?: Record<string, string>
  /** False when the agent's records aren't on this deck: newest first, no search, sort or filters. */
  narrowing?: boolean
}

/** What Entries show: a search, a sort (a column, or `_who` for "Saved by")
 *  and the column filters (the Data library's, as JSON). */
export interface EntriesView { q?: string; sort?: string; dir?: 'asc' | 'desc'; filters?: string }

function viewParams(v?: EntriesView): URLSearchParams {
  const p = new URLSearchParams()
  if (v?.q) p.set('q', v.q)
  if (v?.sort) { p.set('sort', v.sort); p.set('dir', v.dir || 'asc') }
  if (v?.filters) p.set('filters', v.filters)
  return p
}

export interface MemberApp { id: string; name: string; icon: string; description: string; chat: boolean; version: number }

export interface OpenedApp { app: MemberApp; url: string; fields: AppField[] }

export interface AppRecord { _id: number; [field: string]: unknown }

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fdFetch(BASE + path, init)
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    const detail = body?.detail
    const message = typeof detail === 'string' ? detail
      : typeof detail?.message === 'string' ? detail.message
      : `Something went wrong (${r.status})`
    throw new Error(message)
  }
  return r.json() as Promise<T>
}

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) })
const q = (ref: string) => `?ref=${encodeURIComponent(ref)}`

export const listAgentApps = (ref: string) => call<AppsState>(q(ref))

export const getAgentApp = (id: string) => call<{ app: AgentApp }>(`/${id}`)

export const createAgentApp = (ref: string, d: AppDraft) =>
  call<{ app: AgentApp; notes: string[] }>('', json('POST', { ref, ...d }))

export const updateAgentApp = (id: string, change: Partial<AppDraft>) =>
  call<{ app: AgentApp; notes: string[] }>(`/${id}`, json('PUT', change))

export const deleteAgentApp = (id: string) => call<{ ok: boolean; table: string }>(`/${id}`, { method: 'DELETE' })

export const readManifest = (html: string) => call<{ manifest: Manifest }>('/manifest', json('POST', { html }))

/** The app check (app_check.py) on HTML the owner brought: the file, then the
 *  app in a browser at phone size when the deck has one. */
export const checkAppHtml = (ref: string, html: string) => call<BuildCheck>('/check', json('POST', { ref, html }))

export const generateApp = (ref: string, description: string, html = '') =>
  call<{ html: string; manifest: Manifest }>('/generate', json('POST', { ref, description, html }))

// "Build it" (agent_app_builds.py): Code's pipeline writes the app.
export interface BuildEvent { ts: number; stage: string; message: string; agent?: string; tool?: string }
export interface BuildMessage {
  role: 'user' | 'assistant'; kind: string; ts: number; text: string; archetype?: string; ok?: boolean; round?: number
}
export interface BuildCheck { ok: boolean; errors: string[]; warnings: string[]; notes: string[]; at?: number }
export interface AppBuild {
  id: string; title: string; created: number; started?: number
  status: 'running' | 'done' | 'stopped'; phase: string
  log: BuildEvent[]; log_total: number; messages: BuildMessage[]
  usd: number; tokens: number; project: string
  check: BuildCheck | null; html?: string; manifest?: Manifest
}
export interface AppBuildRow { id: string; title: string; created: number; status: AppBuild['status'] }

export const startAppBuild = (ref: string, description: string, html: string, build = '') =>
  call<{ build: AppBuild }>('/builds', json('POST', { ref, description, html, build }))

export const appBuild = (ref: string, id: string) => call<{ build: AppBuild }>(`/builds/${id}${q(ref)}`)

export const appBuilds = (ref: string) => call<{ builds: AppBuildRow[] }>(`/builds${q(ref)}`)

export const stopAppBuild = (ref: string, id: string) =>
  call<{ stopping: boolean }>(`/builds/${id}/stop${q(ref)}`, { method: 'POST' })

export const agentHtmlFiles = (ref: string) => call<{ files: AgentHtmlFile[] }>(`/files${q(ref)}`)

export const readAgentHtml = (ref: string, path: string) =>
  call<{ name: string; html: string; manifest: Manifest }>(`/files/read${q(ref)}&path=${encodeURIComponent(path)}`)

export const previewApp = (ref: string, d: { name: string; html: string; columns: AppField[] }) =>
  call<{ url: string; fields: AppField[] }>('/preview', json('POST', { ref, ...d }))

export function appEntries(id: string, offset: number, limit = 100, view?: EntriesView): Promise<Entries> {
  const p = viewParams(view)
  p.set('offset', String(offset))
  p.set('limit', String(limit))
  return call<Entries>(`/${id}/entries?${p}`)
}

/** One column's values (or "Saved by"'s names, `_who`) for its filter to pick from. */
export function entryValues(id: string, o: { col: string; kind: string; q?: string; filters?: string; search?: string }) {
  const p = viewParams({ q: o.q, filters: o.filters })
  p.set('col', o.col)
  p.set('kind', o.kind)
  if (o.search) p.set('search', o.search)
  return call<ValueStats>(`/${id}/entries/values?${p}`)
}

/** The records as Entries show them (the same search, filters and order), as CSV. */
export async function downloadEntries(id: string, name: string, view?: EntriesView): Promise<void> {
  const p = viewParams(view).toString()
  const r = await fdFetch(`${BASE}/${id}/entries/export${p ? `?${p}` : ''}`)
  if (!r.ok) throw new Error(`Couldn’t download (${r.status})`)
  const blob = await r.blob()
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `${name.replace(/[^\w.-]+/g, '-').replace(/^-|-$/g, '') || 'app'}.csv`
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
}

/** The skill for the owner's own coding agent (app_skill.py): a captain-app/ folder, zipped. */
export async function downloadSkill(ref: string): Promise<void> {
  const r = await fdFetch(`${BASE}/skill${q(ref)}`)
  if (!r.ok) throw new Error(`Couldn’t download (${r.status})`)
  const blob = await r.blob()
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = 'captain-app-skill.zip'
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
}

// A member of a shared agent.

export const memberApps = (ref: string) => call<{ apps: MemberApp[] }>(`/use${q(ref)}`)

export const memberOpen = (id: string) => call<OpenedApp>(`/use/${id}/open`, { method: 'POST' })

export const memberRecords = (id: string, limit: number, offset: number, order: string) =>
  call<{ rows: AppRecord[]; total: number }>(`/use/${id}/records?limit=${limit}&offset=${offset}&order=${order}`)

export const memberAdd = (id: string, rows: unknown[]) =>
  call<{ rows: AppRecord[] }>(`/use/${id}/records`, json('POST', { rows }))

export const memberUpdate = (id: string, rid: number, values: unknown) =>
  call<{ row: AppRecord }>(`/use/${id}/records/${rid}`, json('POST', { values }))

export const memberDelete = (id: string, rid: number) =>
  call<{ ok: boolean }>(`/use/${id}/records/${rid}/delete`, { method: 'POST' })

// The owner, using their own apps like anyone else: their own records only
// (/fd/agent-apps/live + /{id}/open|records).

export const ownerApps = (ref: string) => call<{ apps: MemberApp[] }>(`/live${q(ref)}`)

export const ownerOpen = (id: string) => call<OpenedApp>(`/${id}/open`, { method: 'POST' })

export const ownerRecords = (id: string, limit: number, offset: number, order: string) =>
  call<{ rows: AppRecord[]; total: number }>(`/${id}/records?limit=${limit}&offset=${offset}&order=${order}`)

export const ownerAdd = (id: string, rows: unknown[]) =>
  call<{ rows: AppRecord[] }>(`/${id}/records`, json('POST', { rows }))

export const ownerUpdate = (id: string, rid: number, values: unknown) =>
  call<{ row: AppRecord }>(`/${id}/records/${rid}`, json('POST', { values }))

export const ownerDelete = (id: string, rid: number) =>
  call<{ ok: boolean }>(`/${id}/records/${rid}/delete`, { method: 'POST' })

/** Who uses the apps: a member of a shared agent, or its owner. */
export interface AppsUse {
  kind: 'member' | 'owner'
  list: (ref: string) => Promise<{ apps: MemberApp[] }>
  open: (id: string) => Promise<OpenedApp>
  records: (id: string, limit: number, offset: number, order: string) => Promise<{ rows: AppRecord[]; total: number }>
  add: (id: string, rows: unknown[]) => Promise<{ rows: AppRecord[] }>
  update: (id: string, rid: number, values: unknown) => Promise<{ row: AppRecord }>
  remove: (id: string, rid: number) => Promise<{ ok: boolean }>
}

export const MEMBER_USE: AppsUse = {
  kind: 'member', list: memberApps, open: memberOpen, records: memberRecords,
  add: memberAdd, update: memberUpdate, remove: memberDelete,
}

export const OWNER_USE: AppsUse = {
  kind: 'owner', list: ownerApps, open: ownerOpen, records: ownerRecords,
  add: ownerAdd, update: ownerUpdate, remove: ownerDelete,
}
