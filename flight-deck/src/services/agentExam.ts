/** An agent's onboarding exams, through Flight Deck (/fd/agent-exam/{slug}):
 *  questions written from its documents, asked through its real chat in
 *  private sessions that keep nothing, and graded against the section each
 *  came from — with why a wrong one went wrong. */

import { useAuthStore, refreshAccessToken } from '../stores/authStore'
import { actAsHeaders } from './onboardingAs'
import type { ReadPause } from './agentPreset'

export type ExamSize = 'quick' | 'standard' | 'deep' | 'marathon'
export type ExamKind = 'ask' | 'situation'
export type Verdict = 'right' | 'partly' | 'wrong' | 'no_answer'
/** Why a question went wrong: it didn't look, looked in the wrong place, found it and still got it
 *  wrong, or made things up. */
export type Cause = 'didnt_look' | 'wrong_place' | 'got_wrong' | 'made_up'

export interface Lookup {
  tool: string
  args: Record<string, unknown>
  /** The start of what it got back. */
  result: string
  ok: boolean
}

export interface ExamQuestion {
  id: string
  kind: ExamKind
  question: string
  /** The answer its section gives, and what a reply must contain. */
  expected: string
  points: string[]
  /** Its section: the document (its file in knowledge/), its title, the section's title and parents. */
  doc: string
  doc_title: string
  /** The name a setup gave the document ("" when none did): how Way of working reads it again. */
  doc_name: string
  /** The knowledge base it is in, when it isn't the agent's own (its file: "kb:<id>/…"). */
  kb?: string
  title: string
  path: string[]
  key: string
  /** The setup read that section (null: not known). */
  read: boolean | null
  /** What the agent replied, and what it looked up on the way. */
  answer?: string
  lookups?: Lookup[]
  seconds?: number
  error?: string
  verdict?: Verdict
  made_up?: boolean
  /** The details the grader found outside the question's passage, and where else they are ('' — nowhere: made up). */
  details?: { text: string; found: '' | 'documents' | 'lessons' | 'looked_up' }[]
  missing?: string[]
  /** What the reply says that its section says otherwise. */
  contradicts?: string[]
  why?: string
  cause?: Cause | ''
  /** Asked again: its verdict the time before, and whether its answer was taught since. */
  before?: Verdict
  taught_before?: boolean
  /** Taught to it as a lesson, after this exam. */
  taught?: boolean
}

export interface Score { questions: number; points: number; pct: number | null; right: number }

export interface ExamSummary extends Score {
  docs: (Score & { doc: string; title: string })[]
  kinds: Record<ExamKind, Score>
  read: { read: Score; unread: Score }
  causes: Record<Cause, number>
  made_up: number
  /** Asked again: how many went better or worse than the time before, of how many compared. */
  changed?: { better: number; worse: number; compared: number }
}

export interface Exam {
  id: string
  agent: string
  agent_name: string
  size: ExamSize
  focus: string
  /** The documents (their files in knowledge/) it was examined on — empty: all of them. */
  docs?: string[]
  /** How many questions, when a number was picked (0: its size's). */
  count?: number
  /** The exam whose questions it asks again. */
  again: string
  /** The exam loop it is a round of, and which round. */
  loop?: string
  round?: number
  /** The seconds it waits between its writing and grading calls, as the person chose (null: its model's own). */
  pause?: number | null
  /** ready: passed on with the archetype it was made from — its questions, waiting to be asked. */
  state: 'running' | 'done' | 'stopped' | 'error' | 'ready'
  phase: 'writing' | 'asking' | 'grading'
  /** Where it is in its phase. */
  step: number
  steps: number
  model: string
  tokens: number
  started: number
  finished: number | null
  error: string
  notes: string[]
  waiting: { why: string; until?: number; name?: string; model?: string } | null
  summary: ExamSummary | null
  /** Only with the whole exam. */
  questions?: ExamQuestion[]
}

export interface ExamOverview {
  agent: string
  name: string
  exams: Exam[]
  running: Exam | null
  /** What it knows: its documents and their sections worth a question. */
  docs: number
  sections: number
  /** Who answers and writes: its own model. */
  model: string
  /** About what each size costs, in tokens. */
  cost: Record<ExamSize, number>
  sizes: Record<ExamSize, number>
  /** Each document it can be examined on, with its sections worth a question — to pick from. */
  /** ``kb``: the knowledge base attached to it that the document is in (none: its own). */
  materials: { file: string; title: string; sections: number; kb?: string }[]
  /** About what one question costs, in tokens. */
  per_question: number
  /** The exam loop under way (its exam is `running` while it asks). */
  loop?: { id: string; round: number; rounds: number; stage: LoopStage } | null
  /** The most questions an exam asks. */
  max_count?: number
  /** The seconds an exam waits between its writing and grading calls unless the person picks another (0: none). */
  pause?: number
}

// ── Exam loops ───────────────────────────────────────────────────────

export type Retest = 'off' | 'taught' | 'all'
export type LoopStage = '' | 'exam' | 'teaching' | 'retest'

/** An exam's numbers as a loop keeps them. */
export interface RoundNumbers { n: number; pct: number | null; loss: number | null; ppl: number | null; tokens: number }

export interface LoopRound {
  round: number
  /** Its exam of new questions, and its asking again (exam ids). */
  exam?: string
  exam_m?: RoundNumbers
  /** Answers taught after its exam, and how many lessons were new. */
  taught?: number
  lessons?: number
  teach_done?: boolean
  retest?: string
  retest_m?: RoundNumbers
  /** Nothing was taught, so there was nothing to ask again. */
  retest_skipped?: boolean
  retest_done?: boolean
  /** Asked again: taught and right; wrong before, not taught, and right; right before and still right. */
  baked?: { n: number; right: number; partly: number }
  control?: { n: number; right: number }
  held?: { n: number; right: number }
}

export interface ExamLoop {
  id: string
  agent: string
  agent_name: string
  rounds: number
  count: number
  teach: boolean
  retest: Retest
  target: number
  focus: string
  docs: string[]
  state: 'running' | 'done' | 'stopped' | 'error'
  stage: LoopStage
  round: number
  log: LoopRound[]
  model: string
  tokens: number
  started: number
  finished: number | null
  error: string
  /** Why it ended before its last round. */
  ended: '' | 'target'
  notes: string[]
  /** The exam it is in now. */
  current: Exam | null
}

export interface LoopOverview {
  loops: ExamLoop[]
  running: ExamLoop | null
  /** The numbers of exams on offer (Studio: up to its limit). */
  rounds: number[]
  /** The largest loop the person may run — smaller in Studio. */
  limits?: { rounds: number; count: number; studio: boolean }
  /** About what a question costs, in tokens, and takes, in seconds. */
  per_question: number
  seconds_per_question: number
  /** Its last exam's score: about how much asking again the taught ones costs. */
  last_pct: number | null
  /** The training allowance, when one holds the person. */
  training: { tokens: { used: number; limit: number; remaining: number | null }; blocked: boolean; resets_at: string } | null
}

export interface LoopStart {
  rounds: number
  count: number
  teach: boolean
  retest: Retest
  target: number
  focus: string
  docs: string[]
  /** Seconds its exams wait between their writing and grading calls (left out: the model's own). */
  pause?: ReadPause
}

// ── Progress over exams ──────────────────────────────────────────────

/** Accuracy (right 1, partly ½), loss (mean -ln p) and perplexity (e^loss) of some answers. */
export interface Fit { n: number; pct: number | null; loss: number | null; ppl: number | null }

export type ProgressKind = 'fresh' | 'retest' | 'again'

export interface ProgressPoint extends Fit {
  i: number
  id: string
  at: number
  /** fresh: new questions · retest: a loop's asking again · again: asked again by hand. */
  kind: ProgressKind
  loop: string
  round: number
  model: string
  tokens: number
  kinds: Record<ExamKind, Fit>
  read: { read: Fit; unread: Fit }
  causes: Record<Cause, number>
  made_up: number
  taught: number
  baked: { n: number; right: number; partly: number }
  control: { n: number; right: number }
  held: { n: number; right: number }
}

export interface Topic {
  id: string
  label: string
  doc: string
  /** Its answers: how many, their mean credit, the latest exam's, its earlier and later halves (0–100). */
  n: number
  mean: number
  latest: number
  early: number | null
  late: number | null
  delta: number | null
  situations: number
  spark: { i: number; v: number }[]
}

export interface Topics { better: Topic[]; worse: Topic[]; all: Topic[]; docs: Topic[]; count: number }

export interface Progress {
  exams: ProgressPoint[]
  topics: { fresh: Topics; all: Topics }
  summary: {
    exams: number
    fresh: number
    again: number
    questions: number
    tokens: number
    taught: number
    first: { pct: number | null; loss: number | null; ppl: number | null; at: number } | null
    latest: { pct: number | null; loss: number | null; ppl: number | null; at: number } | null
    best: number | null
    baked: { n: number; right: number; partly: number }
    control: { n: number; right: number }
    held: { n: number; right: number }
    coverage: { asked: number; sections: number | null }
  }
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = (): Record<string, string> => {
    const { token, authEnabled } = useAuthStore.getState()
    const h: Record<string, string> = typeof init.body === 'string' ? { 'Content-Type': 'application/json' } : {}
    if (authEnabled && token) h['Authorization'] = `Bearer ${token}`
    return { ...h, ...actAsHeaders() }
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

const base = (slug: string) => `/fd/agent-exam/${encodeURIComponent(slug)}`

export const agentExamApi = {
  overview: (slug: string) => call<ExamOverview>(base(slug)),
  start: (slug: string, body: { size?: ExamSize; count?: number; focus?: string; docs?: string[]; again?: string; pause?: ReadPause }) =>
    call<Exam>(base(slug), { method: 'POST', body: JSON.stringify(body) }),
  get: (slug: string, id: string) => call<Exam>(`${base(slug)}/${encodeURIComponent(id)}`),
  stop: (slug: string, id: string) => call<{ ok: boolean }>(`${base(slug)}/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  resume: (slug: string, id: string) =>
    call<Exam>(`${base(slug)}/${encodeURIComponent(id)}/continue`, { method: 'POST' }),
  teach: (slug: string, id: string, question: string) =>
    call<{ ok: boolean; taught: boolean }>(`${base(slug)}/${encodeURIComponent(id)}/teach`, {
      method: 'POST', body: JSON.stringify({ question }),
    }),
}

const loops = (slug: string) => `/fd/agent-exam-loop/${encodeURIComponent(slug)}`

export const examLoopApi = {
  overview: (slug: string) => call<LoopOverview>(loops(slug)),
  start: (slug: string, body: LoopStart) => call<ExamLoop>(loops(slug), { method: 'POST', body: JSON.stringify(body) }),
  get: (slug: string, id: string) => call<ExamLoop>(`${loops(slug)}/${encodeURIComponent(id)}`),
  stop: (slug: string, id: string) => call<{ ok: boolean }>(`${loops(slug)}/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  resume: (slug: string, id: string) => call<ExamLoop>(`${loops(slug)}/${encodeURIComponent(id)}/continue`, { method: 'POST' }),
  progress: (slug: string) => call<Progress>(`${loops(slug)}/progress`),
  clearProgress: (slug: string) => call<{ ok: boolean }>(`${loops(slug)}/progress`, { method: 'DELETE' }),
}
