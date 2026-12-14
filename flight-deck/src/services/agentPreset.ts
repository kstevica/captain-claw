// An agent's "way of working" setup, opened right after the kiosk creates it
// (AgentSetupDialog). POST /fd/agent-preset/documents reads each document in
// full as it is added — uploaded or picked from the File library — and says
// its pages and what reading it costs; POST /fd/agent-preset/prepare reads the
// material with the person's own model in the background (in steps sized to
// its context, then merged) into a preset they review — within a budget, its
// most instructive sections when the material is bigger — and keeps going
// with the dialog closed (GET …/prepare?agent= finds it again); POST
// /fd/agent-preset/apply gives the agent what they kept.
import { useAuthStore, refreshAccessToken } from '../stores/authStore'
import { ACT_AS_HEADER } from './docker'

export interface PresetSource { doc: string; section: string }

/** ``always``: kept in its instructions (it applies to every conversation); otherwise it reaches the agent with
 *  the messages it bears on (a lesson). */
export interface PresetRule { text: string; source: PresetSource; always?: boolean }
export interface PresetIntent { name: string; when: string; steps: string[]; examples: string[]; source: PresetSource }
export interface PresetFact { content: string; category: string; importance: number; source: PresetSource }
export interface PresetTemplate { name: string; body: string; source: PresetSource }
export interface PresetTerm { term: string; meaning: string; source: PresetSource }
export interface PresetDoc { doc: string; title: string; summary: string }

export interface AgentPreset {
  rules: PresetRule[]
  intents: PresetIntent[]
  facts: PresetFact[]
  escalation: PresetRule[]
  templates: PresetTemplate[]
  glossary: PresetTerm[]
  knowledge: PresetDoc[]
  conflicts: string[]
  warnings: string[]
}

/** How the person wants a document used ("auto": the model decides). */
export type DocUsage = 'auto' | 'rules' | 'procedures' | 'reference' | 'templates'

/** How much of a document the model has read: none of it (only kept), some sections, all of
 *  it — or unknown, for one a setup gave before this was kept. */
export interface ReadState { state: 'none' | 'partial' | 'full' | 'unknown'; sections: number; of: number }

export type DocOrigin = 'upload' | 'library' | 'folder' | 'knowledge'

/** A file in the shared folders, as the folder routes name it: its folder, its path there,
 *  and, in a folder someone shared, its owner ('' = the person's own). */
export interface FolderPick { project: string; path: string; owner: string }

/** The documents the setup reads in a shared folder and the folders in it. */
export interface FolderDocs {
  files: { path: string; name: string; size: number }[]
  /** Other files there: pictures, code… */
  skipped: number
  /** Documents over 25 MB. */
  too_big: number
  truncated: boolean
}

/** A document read in full when it was added, waiting for the setup. */
export interface StagedDoc {
  id: string
  name: string
  /** Uploaded, from the File library, from the shared folders, or one the agent already keeps (its knowledge). */
  origin: DocOrigin
  /** Its pages (or slides): counted for a PDF or a deck, else estimated. */
  pages: number
  pages_exact: boolean
  chars: number
  /** What reading it in full takes, roughly. */
  tokens: number
  truncated: boolean
  /** A library pick: the agent whose folder it came from — a shared folders pick: that folder. */
  agent?: string
  /** A spreadsheet: the datastore tables it also gives the agent (one per sheet with data). */
  tables?: number
  /** Its sections, by its headings (a PDF's pages grouped): a long one gets a section map. */
  sections?: number
  /** One the agent keeps: its title there, how it is used, and how much of it is read (``tokens``: the rest). */
  title?: string
  usage?: DocUsage
  read?: ReadState
}

export interface PreparedDoc {
  name: string
  chars: number
  pages: number
  pages_exact: boolean
  truncated: boolean
  origin: DocOrigin
  description: string
  usage: DocUsage
  /** Read for rules, skills and facts; otherwise kept as knowledge only. */
  read: boolean
  agent?: string
  /** A spreadsheet: the datastore tables it also gives the agent. */
  tables?: number
}

export interface PreparedPreset {
  id: string
  preset: AgentPreset
  docs: PreparedDoc[]
  model: string
  /** The steps it was read in (0: nothing needed reading). */
  steps: number
  tokens: number
  /** Read in several steps: how many of each group they found together, before the
   *  read's limits (which grow with how much was read) kept the ones found most often. */
  found?: Partial<Record<'rules' | 'intents' | 'facts' | 'escalation' | 'templates' | 'glossary', number>>
}

/** How much of the material is read, in tokens (the backend's agent_preset_select.BUDGETS):
 *  bigger material is read by its most instructive sections, up to this. */
export type ReadBudget = 'quick' | 'standard' | 'deep' | 'all'
/** Tokens each budget reads at most; 'all' reads all of it, however much. */
export const READ_BUDGETS: Record<ReadBudget, number> = { quick: 60_000, standard: 250_000, deep: 1_000_000, all: Infinity }

/** The seconds a read may wait between its parts (the backend's agent_preset.PAUSES; 0: none). */
export type ReadPause = 0 | 1 | 3 | 5 | 10 | 20
export const READ_PAUSES: ReadPause[] = [0, 1, 3, 5, 10, 20]
/** The pause a read or an exam takes until its model says (the backend's agent_preset._PAUSE). */
export const DEFAULT_PAUSE: ReadPause = 5
/** The choice closest to a model's own pause (a deck may set one that isn't a choice). */
export const nearestPause = (s: number): ReadPause =>
  READ_PAUSES.reduce((best, p) => (Math.abs(p - s) < Math.abs(best - s) ? p : best), READ_PAUSES[0])

/** A read running in the background (GET /prepare/{id}). */
export interface ReadJob {
  id: string
  /** The agent being set up, and its name. */
  agent: string
  agent_name: string
  budget: ReadBudget
  focus: string
  /** The seconds it waits between parts, as the person chose (null: the reader's own). */
  pause?: number | null
  /** Its documents, and whether each is read or kept as knowledge only. */
  docs: { name: string; read: boolean }[]
  state: 'running' | 'done' | 'error' | 'cancelled'
  phase: 'reading' | 'merging'
  step: number
  steps: number
  /** What the step under way reads ("manual.pdf, pages 81–160"). */
  current: string
  tokens: number
  started: number
  finished: number | null
  error: string
  /** Who reads: the agent's own model ('agent'), or the person's ('tiers'). */
  model: string
  via: ReaderVia
  /** While it waits: the agent being woken, or a busy model's server waited out. */
  waiting: ReadWait | null
  result?: PreparedPreset
}

export type ReaderVia = 'agent' | 'tiers' | ''

export type ReadWait =
  | { why: 'waking'; name: string }
  | { why: 'busy'; model: string; /** Unix seconds. */ until: number }
  /** The pause between parts, so the provider's caps stay far off. */
  | { why: 'pacing'; /** Unix seconds. */ until: number }

/** The model that reads — the agent's own, else the person's — how much
 *  material one step gives it, the seconds it waits between parts unless
 *  the person picks another (`pause`, 0: none), and why it isn't the
 *  agent's (`note`). */
export interface Reader {
  model: string; step_tokens: number; pause?: number; via?: ReaderVia; note?: string
  /** How many documents one build may read: 500, 100 in Studio. */
  max_files?: number
  /** Into a knowledge base: the person's models to read with, and the one that reads. */
  tiers?: { tier: string; provider: string; model: string }[]
  tier?: string
}

/** A read into a knowledge base, not an agent: which one, and the person's model tier that reads it. */
export interface KbRead { kb: string; tier?: string }

/** What Apply takes: the prepared id and the items the person kept. */
export type ReviewedPreset = Omit<AgentPreset, 'conflicts' | 'warnings'> & { id: string }

/** Added to what an earlier setup gave the agent, or in its place. */
export type ApplyMode = 'add' | 'replace'

export interface SetupCounts {
  rules: number; escalation: number; templates: number; glossary: number; intents: number; facts: number; knowledge: number
  /** Datastore tables from the spreadsheets. */
  tables?: number
  /** Documents it already kept, read further. */
  read_again?: number
}

export interface AppliedPreset {
  ok: boolean
  mode: ApplyMode
  /** Flight Deck stored the instructions for the owner (a deck with accounts). */
  stored: boolean
  /** The agent's instructions as now stored for its owner. */
  instructions: string
  /** The marked block they end with — what a deck without accounts puts in itself. */
  block: string
  /** What this setup gave it… */
  counts: SetupCounts
  /** …and what it has from every setup so far. */
  totals: SetupCounts
  skills: string[]
  knowledge: string[]
  /** Files the long documents were split into, so the agent can search all of them. */
  parts: number
  /** Sections in the long documents' section maps. */
  sections?: number
  /** The datastore tables the spreadsheets became (made now, or when the agent is next up). */
  tables?: string[]
  /** What was left out of them (sheets past the datastore's room, rows past its cap). */
  warnings?: string[]
  running: boolean
}

export interface DocChoice { id: string; description: string; usage: DocUsage; read: boolean }

/** What earlier setups gave an agent (GET /fd/agent-preset/current/{slug}). */
export interface CurrentSetup {
  has: boolean
  updated: number | null
  rules: number
  escalation: number
  templates: number
  glossary: number
  skills: string[]
  facts: number
  knowledge: { title: string; doc?: string; parts: number; read?: ReadState }[]
  tables?: { name: string; doc: string; sheet: string | null; rows: number }[]
}

async function send(path: string, init: RequestInit, asUser?: string): Promise<Response> {
  const headers = (): Record<string, string> => {
    const { token, authEnabled } = useAuthStore.getState()
    const h: Record<string, string> = typeof init.body === 'string' ? { 'Content-Type': 'application/json' } : {}
    if (authEnabled && token) h['Authorization'] = `Bearer ${token}`
    if (asUser) h[ACT_AS_HEADER] = asUser
    return h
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
  return res
}

/** Read a document in full and keep it for the setup: an upload, a File
 *  library file by id, or a file in the shared folders. Spends no tokens. */
export async function stageDocument(
  doc: { file: File } | { libraryId: string } | { folder: FolderPick }, asUser?: string,
): Promise<{ docs: StagedDoc[]; warnings: string[] }> {
  // No Content-Type: the browser sets the multipart boundary itself.
  const form = new FormData()
  if ('file' in doc) form.append('files', doc.file)
  else if ('folder' in doc) form.append('folders', JSON.stringify([doc.folder]))
  else form.append('library', JSON.stringify([doc.libraryId]))
  const res = await send('/fd/agent-preset/documents', { method: 'POST', body: form }, asUser)
  return res.json()
}

/** The documents the setup reads in a shared folder (`path` '' = all of it) and every folder in it. */
export async function folderDocs(folder: { project: string; owner: string }, path: string): Promise<FolderDocs> {
  const q = new URLSearchParams({ project: folder.project, path })
  if (folder.owner) q.set('owner', folder.owner)
  return (await send(`/fd/agent-preset/folder-docs?${q}`, { method: 'GET' })).json()
}

export async function getReader(agent: string, asUser?: string, into?: KbRead): Promise<Reader> {
  const q = new URLSearchParams(into ? { kb: into.kb, tier: into.tier ?? '' } : { agent })
  return (await send(`/fd/agent-preset/reader?${q}`, { method: 'GET' }, asUser)).json()
}

/** Start reading the material (in the background); follow it with getRead. */
export async function startRead(opts: {
  /** The agent being set up: its own model reads, and its archetype frames the read. */
  agent: string
  instructions: string
  docs: DocChoice[]
  budget: ReadBudget
  /** What to read first of material over the budget ("" — the most instructive). */
  focus: string
  /** Seconds to wait between parts (left out: the reader's own). */
  pause?: ReadPause
  asUser?: string
  /** Into a knowledge base instead (``agent`` ''). */
  into?: KbRead
}): Promise<ReadJob> {
  const res = await send('/fd/agent-preset/prepare', {
    method: 'POST',
    body: JSON.stringify({
      agent: opts.agent, instructions: opts.instructions, docs: opts.docs, budget: opts.budget, focus: opts.focus,
      pause: opts.pause,
      ...(opts.into ? { kb: opts.into.kb, tier: opts.into.tier ?? '' } : {}),
    }),
  }, opts.asUser)
  return res.json()
}

/** The agent's read still under way, or done and waiting for its review — null when there is none. */
export async function getLatestRead(agent: string, asUser?: string, kb?: string): Promise<ReadJob | null> {
  const q = new URLSearchParams(kb ? { kb } : { agent })
  const res = await send(`/fd/agent-preset/prepare?${q}`, { method: 'GET' }, asUser)
  return (await res.json()).job ?? null
}

export async function getRead(id: string, asUser?: string): Promise<ReadJob> {
  return (await send(`/fd/agent-preset/prepare/${encodeURIComponent(id)}`, { method: 'GET' }, asUser)).json()
}

/** Stop a read, or put away one waiting for its review: its documents go. */
export async function cancelRead(id: string, asUser?: string): Promise<void> {
  await send(`/fd/agent-preset/prepare/${encodeURIComponent(id)}`, { method: 'DELETE' }, asUser).catch(() => undefined)
}

/** Take documents the agent already keeps — not read, or partly — to read them now: staged like
 *  added ones, with only what isn't read yet to read. Spends no tokens. */
export async function stageKnowledge(
  agent: string, docs: string[], asUser?: string,
): Promise<{ docs: StagedDoc[]; warnings: string[] }> {
  const res = await send(`/fd/agent-preset/knowledge/${encodeURIComponent(agent)}`, {
    method: 'POST', body: JSON.stringify({ docs }),
  }, asUser)
  return res.json()
}

export async function getCurrentSetup(agent: string, asUser?: string): Promise<CurrentSetup> {
  return (await send(`/fd/agent-preset/current/${encodeURIComponent(agent)}`, { method: 'GET' }, asUser)).json()
}

/** What an agent has, as a reset counts it (GET/POST /fd/agent-preset/reset/{slug}). */
export interface ResetCounts {
  documents: number
  tables: number
  skills: number
  /** A setup's rules and when-to-ask, and its facts. */
  rules: number
  facts: number
  glossary: number
  templates: number
  /** Taught since its setups: by its owner, a chat, a practice task or an exam. */
  lessons: number
  exams: number
}

export interface ResetDone {
  had: ResetCounts
  has: ResetCounts
  /** As Apply: the instructions Flight Deck stored, or the block for the browser to put in. */
  stored: boolean
  instructions: string
  block: string
  running: boolean
}

/** What a reset would take from the agent; `busy` says why it can't be reset right now. */
export async function getResettable(agent: string, asUser?: string): Promise<{ has: ResetCounts; busy: string }> {
  return (await send(`/fd/agent-preset/reset/${encodeURIComponent(agent)}`, { method: 'GET' }, asUser)).json()
}

/** Take away what setups gave the agent — and, when asked, what it was taught and its exams. */
export async function resetKnowledge(
  agent: string, also: { lessons: boolean; exams: boolean }, asUser?: string,
): Promise<ResetDone> {
  const res = await send(`/fd/agent-preset/reset/${encodeURIComponent(agent)}`, {
    method: 'POST', body: JSON.stringify(also),
  }, asUser)
  return res.json()
}

export async function applyAgentPreset(
  agent: string, preset: ReviewedPreset, mode: ApplyMode = 'add', asUser?: string,
): Promise<AppliedPreset> {
  const res = await send('/fd/agent-preset/apply', {
    method: 'POST', body: JSON.stringify({ agent, preset, mode }),
  }, asUser)
  return res.json()
}
