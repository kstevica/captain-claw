/** A serving deck's own pages (docs/serving-closed-agents-plan.md): the lessons
 *  its users teach their agents, for each agent's manager to review
 *  (/fd/serving/lessons, P6), and the releases an admin installs and points
 *  the agents at (/fd/serving/releases, P7). */

import { useAuthStore, refreshAccessToken } from '../stores/authStore'
import { saveBlob } from './agentBundle'
import type { LessonKind } from './agentLessons'

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = (): Record<string, string> => {
    const { token } = useAuthStore.getState()
    const h: Record<string, string> = typeof init.body === 'string' ? { 'Content-Type': 'application/json' } : {}
    if (token) h['Authorization'] = `Bearer ${token}`
    return h
  }
  const go = () => fetch(path, { ...init, headers: headers(), credentials: 'include', cache: 'no-store' })
  let res = await go()
  if (res.status === 401 && (await refreshAccessToken())) res = await go()
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(typeof body.detail === 'string' ? body.detail : `${res.status} ${res.statusText}`)
  }
  return res
}

const post = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) })

// ── Lessons from users (the manager's review) ───────────────────────

/** A lesson an agent drafted from what one of its users taught it. */
export interface Proposal {
  id: string
  kind: LessonKind
  text: string
  always: boolean
  /** The user's words it came from, personal details masked. */
  quote: string
  /** Unix seconds. */
  created: number
  state: 'waiting' | 'taken' | 'declined'
  /** The approved lesson's id ('' until approved). */
  lesson: string
  /** When it was approved or dismissed (Unix seconds; 0 while waiting). */
  settled: number
  /** How many users taught it: one like a waiting one counts its user beside the first. */
  users: number
}

export interface ApprovedLesson {
  id: string
  kind: LessonKind
  text: string
  always: boolean
  /** Unix seconds. */
  added: number
}

export interface ServedAgentLessons {
  agent: string
  waiting: Proposal[]
  /** Approved in the last 14 days: what Undo can still take back. */
  learned: Proposal[]
  /** Every lesson its users' agents have now. */
  lessons: ApprovedLesson[]
}

export interface LessonsOverview { agents: ServedAgentLessons[]; waiting: number }

export const lessonsOverview = async (): Promise<LessonsOverview> =>
  (await send('/fd/serving/lessons')).json()

const proposalPath = (agent: string, id: string, what: string) =>
  `/fd/serving/lessons/${encodeURIComponent(agent)}/${encodeURIComponent(id)}/${what}`

/** Teach every user's agent — as edited, else as drafted. */
export async function approveProposal(agent: string, id: string,
  edit: { kind?: LessonKind; text?: string; always?: boolean } = {}): Promise<{ lesson: ApprovedLesson; proposal: Proposal }> {
  return (await send(proposalPath(agent, id, 'approve'), post(edit))).json()
}

/** Not a lesson: one like it isn't kept again. */
export async function dismissProposal(agent: string, id: string): Promise<{ proposal: Proposal }> {
  return (await send(proposalPath(agent, id, 'dismiss'), { method: 'POST' })).json()
}

/** Take an approved one back: its lesson leaves every user's agent, and it waits again. */
export async function undoProposal(agent: string, id: string): Promise<{ proposal: Proposal }> {
  return (await send(proposalPath(agent, id, 'undo'), { method: 'POST' })).json()
}

/** The agent's approved lessons as a file for its dev deck to import (Onboarding → Lessons). */
export async function exportLessons(agent: string): Promise<void> {
  const res = await send(`/fd/serving/lessons/${encodeURIComponent(agent)}/export`)
  saveBlob(await res.blob(), `${agent}-lessons.json`)
}

// ── Releases (admins) ───────────────────────────────────────────────

export interface ReleaseVersion {
  version: string
  current: boolean
  /** Users' processes recorded on it, and how many of them run now. */
  users: number
  running: number
  sha256: string
  package: { id: string; name: string; version: number } | null
  /** The Captain version the dev deck that made it ran. */
  captain_version: string
  /** Unix seconds (from its file). */
  made: number | null
  signed_by: { deck: string; fingerprint: string; own: boolean } | null
  /** Unix seconds. */
  installed_at: number | null
  /** Its serving profile: tools, scopes, lesson proposals. */
  serving: Record<string, unknown> | null
  /** What its template holds, by part: personality, lessons, skills, knowledge, insights… */
  contents: Record<string, number> | null
}

export interface ReleaseChange {
  /** Unix seconds. */
  at: number
  /** The admin's id, and their name ('' for an account removed since). */
  by: string
  by_name?: string
  from: string
  to: string
}

export interface ServedAgentReleases {
  agent: string
  current: string
  /** Newest installed first. */
  versions: ReleaseVersion[]
  /** The last 20 changes of the current version, newest first. */
  history: ReleaseChange[]
}

export interface ReleasesOverview {
  agents: ServedAgentReleases[]
  deck: { captain_version: string; fingerprint: string }
}

export const releasesOverview = async (): Promise<ReleasesOverview> =>
  (await send('/fd/serving/releases')).json()

export interface InstallResult {
  agent: string
  version: string
  sha256: string
  /** False: this very version (same file, same profile) was already here. */
  installed: boolean
  contents?: Record<string, number>
  /** With make_current: the move, or why it wasn't made (installed all the same). */
  pointed?: PointResult | { changed: false; error: string }
}

/** Install a release as a version of *agent* (made when it is new here). */
export async function installRelease(file: File, agent: string, options: {
  serving?: string; expectSha256?: string; makeCurrent?: boolean
} = {}): Promise<InstallResult> {
  const form = new FormData()
  form.append('file', file)
  form.append('agent', agent)
  if (options.serving?.trim()) form.append('serving', options.serving)
  if (options.expectSha256?.trim()) form.append('expect_sha256', options.expectSha256.trim().toLowerCase())
  form.append('make_current', options.makeCurrent ? 'true' : 'false')
  return (await send('/fd/serving/releases', { method: 'POST', body: form })).json()
}

export interface PointResult {
  agent: string
  current: string
  previous: string
  changed: boolean
  /** Users on another version: running ones move at their first quiet moment, the rest when they start. */
  running: number
  not_running: number
}

/** Make *version* the one every user runs: a promotion, or a rollback. */
export async function makeCurrent(agent: string, version: string): Promise<PointResult> {
  return (await send(`/fd/serving/releases/${encodeURIComponent(agent)}/current`, post({ version }))).json()
}

/** Remove a version no process runs (never the current one). */
export async function removeVersion(agent: string, version: string): Promise<{ agent: string; removed: string; moved: number }> {
  return (await send(`/fd/serving/releases/${encodeURIComponent(agent)}/${encodeURIComponent(version)}`,
    { method: 'DELETE' })).json()
}
