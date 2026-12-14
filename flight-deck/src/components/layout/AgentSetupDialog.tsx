import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { DragEvent, ReactNode } from 'react'
import { createPortal } from 'react-dom'
import {
  ArrowLeft, BookA, BookMarked, BookOpen, Check, CheckCircle2, Cpu, Gauge, Hand, LayoutTemplate, Lightbulb,
  ListChecks, Loader2, PenLine, Plus, ScrollText, Sparkles, Table2, Target, Timer, Upload, Wand2, X,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import {
  DEFAULT_PAUSE, READ_BUDGETS, READ_PAUSES, applyAgentPreset, cancelRead, getCurrentSetup, getLatestRead, getRead, getReader,
  nearestPause, stageDocument, stageKnowledge, startRead,
  type AppliedPreset, type ApplyMode, type CurrentSetup, type ReadBudget, type ReadJob,
  type ReadPause, type Reader, type SetupCounts,
} from '../../services/agentPreset'
import type { LibraryItem } from '../../services/fileLibraryApi'
import { kbApi, type KbApplied, type KnowledgeBase } from '../../services/knowledgeBases'
import type { QuotaStatus } from '../../services/profile'
import { useAuthStore } from '../../stores/authStore'
import { useChatStore } from '../../stores/chatStore'
import { useProcessStore } from '../../stores/processStore'
import { quotaLimited, useQuotaStore } from '../../stores/quotaStore'
import { PresetReview } from './AgentSetupReview'
import { DocList } from './SetupDocList'
import { FolderPicker, KbPicker, LibraryPicker, type FolderFile } from './SetupPickers'
import { ReadingView } from './SetupReading'
import {
  SETUP_ACCEPT, SETUP_EXTS, extOf, fmtBytes, folderKey, kTokens, keptCount, plural, readLine, reviewedPreset,
  startReview, stripOwnerBlock, type Doc, type Review,
} from './agentSetup'

// ── "Your way of working" — set up right after the agent is created ───
//
// The New agent dialog's "set up its way of working next" box opens this on
// the agent it just created. Four steps:
//
//   material — instructions, and documents (uploaded, picked from the File
//              library, or from the shared folders — a file or a whole
//              folder), each read in full as it is added (POST
//              /fd/agent-preset/documents: its pages, and what reading it
//              costs), with what it is, how the agent should use it, and
//              whether the model reads it or it is kept as knowledge only;
//   reading  — the owner's model reads it in the background, in steps sized
//              to its context window, then merges the parts (POST
//              /fd/agent-preset/prepare, followed by GET …/prepare/{id}) —
//              material over the chosen budget by its most instructive
//              sections. It reads on with the dialog closed: the bell says
//              when it's done, and the dialog opens on it (GET
//              …/prepare?agent=) — still reading, or for its review;
//   review   — every rule, skill, fact… kept or left out, editable
//              (AgentSetupReview);
//   done     — what the agent now has (POST /fd/agent-preset/apply). Every
//              document reaches it whole, read or not; a spreadsheet's
//              sheets become datastore tables too, with no model involved.
//
// The agent already exists, so closing at any step costs nothing but the
// setup: it works as its archetype made it. The agent's ⋯ menu opens it on
// an agent later, too: one an earlier setup gave rules, skills and documents
// gets the new ones added to them — or in their place (GET …/current/{slug}
// says what it has).
//
// For an agent, a fourth source attaches knowledge bases instead (KbPicker).
//
// With ``kb``, it reads into a knowledge base instead (Library → Knowledge
// bases): documents and how much to read, no instructions, and the person's
// model picked to read with (a knowledge base has none of its own). Its facts
// and terms are kept in it; rules, skills, when-to-ask and templates found in
// the documents as suggestions (POST /fd/kb/{id}/apply).

const MAX_FILE_BYTES = 25 * 1024 * 1024
// How many documents one build may read — what the deck says (getReader), else by whether they work in Studio.
const MAX_FILES = 500
const STUDIO_MAX_FILES = 100
const BUDGET_ORDER: ReadBudget[] = ['quick', 'standard', 'deep', 'all']
const BUDGET_LABELS: Record<ReadBudget, string> = { quick: 'Quick', standard: 'Standard', deep: 'Deep', all: 'All of it' }
// The backend's: a step's prompt and answer around its material — what the estimate counts.
const STEP_OVERHEAD = 3000 + 4000
const POLL_MS = 1500
/** Documents read on the server at once while they are added. */
const STAGE_AT_ONCE = 4

type Step = 'material' | 'reading' | 'review' | 'done'

let seq = 0
const nextKey = () => `doc-${++seq}`

/** The tokens of the documents to be read, in full. */
const readTokensOf = (docs: Doc[]) => docs.reduce((n, d) => n + (d.read && d.staged ? d.staged.tokens : 0), 0)

/** What reading the material takes, roughly: its steps (each at most the
 *  reader's step size), and the tokens — the material up to the budget,
 *  each step's prompt and answer, and the one call merging the parts. */
function estimateRead(docs: Doc[], instructions: string, stepTokens: number, budgetTokens: number): { steps: number; tokens: number } {
  const material = Math.min(budgetTokens, readTokensOf(docs)) + Math.ceil(instructions.trim().length / 4)
  if (!material || !stepTokens) return { steps: 0, tokens: 0 }
  const steps = Math.max(1, Math.ceil(material / stepTokens))
  const merging = steps > 1 ? Math.min(stepTokens, steps * 1500) + 8000 : 0
  return { steps, tokens: material + steps * STEP_OVERHEAD + merging }
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** What a knowledge base holds, as the dialog shows an agent's earlier setup: its documents,
 *  facts and terms (its suggestions aren't its own — they're offered to agents). */
const kbHolds = (k: KnowledgeBase): CurrentSetup => ({
  has: (k.documents?.length ?? k.docs) > 0 || k.facts > 0,
  updated: k.updated,
  rules: 0, escalation: 0, templates: 0, skills: [],
  glossary: k.glossary ?? 0,
  facts: k.facts,
  knowledge: (k.documents ?? []).map((d) => ({ title: d.title, doc: d.doc, parts: d.parts, read: d.read })),
  tables: k.tables,
})

/** Starting points for the instructions: the bracketed part is selected for typing over. */
const STARTERS = [
  { label: 'Language', text: 'Always answer in [English].' },
  { label: 'Tone', text: 'Keep a [friendly but professional] tone.' },
  { label: 'Never', text: 'Never [promise a delivery date].' },
  { label: 'Ask me first', text: 'Ask me before [refunding more than 200 EUR].' },
]

const STEPS: { id: Step; label: string }[] = [
  { id: 'material', label: 'Your material' },
  { id: 'review', label: 'Review' },
  { id: 'done', label: 'Done' },
]

export function AgentSetupDialog({ agent, kb, addOnly = false, asUser, ownerLabel, onClose }: {
  /** The agent just created: its slug, display name and archetype role — and documents it keeps to
   *  read now (the exam's "Read this part"), staged as soon as it opens. For a knowledge base, its
   *  name (slug ''), and its documents to read more of. */
  agent: { slug: string; name: string; role?: string; readDocs?: string[]; files?: File[]; instructions?: string }
  /** Read into this knowledge base (its id), not an agent. */
  kb?: string
  /** It may only be added to, not replaced: a knowledge base shared with the person to edit. */
  addOnly?: boolean
  /** Admin setting up an agent FOR that user (their model, their library). */
  asUser?: string
  ownerLabel?: string
  onClose: () => void
}) {
  const [step, setStep] = useState<Step>('material')
  // Studio's Describe it: what its creator said it is for, to read with its documents.
  const [instructions, setInstructions] = useState(agent.instructions || '')
  const [docs, setDocs] = useState<Doc[]>([])
  const [notice, setNotice] = useState('')
  // A picker over the material: the File library, or the shared folders.
  const [picking, setPicking] = useState<'library' | 'folders' | null>(null)
  // Attaching knowledge bases to the agent (its fourth source).
  const [attaching, setAttaching] = useState(false)
  const [reader, setReader] = useState<Reader | null>(null)
  const inStudio = useAuthStore((s) => s.user?.studio?.on === true && s.user?.role !== 'admin')
  const maxFiles = reader?.max_files ?? (inStudio ? STUDIO_MAX_FILES : MAX_FILES)
  const [current, setCurrent] = useState<CurrentSetup | null>(null)
  const [mode, setMode] = useState<ApplyMode>('add')
  const [job, setJob] = useState<ReadJob | null>(null)
  const [review, setReview] = useState<Review | null>(null)
  const [applied, setApplied] = useState<AppliedPreset | null>(null)
  const [kbApplied, setKbApplied] = useState<KbApplied | null>(null)
  // The person's model that reads into a knowledge base ('' — their main one).
  const [tier, setTier] = useState('')
  const [applying, setApplying] = useState(false)
  const [err, setErr] = useState('')
  const [dragging, setDragging] = useState(false)
  const [startedAt, setStartedAt] = useState(0)
  const [now, setNow] = useState(() => Date.now())
  // How much of big material is read (null: chosen from what's left today), and what first.
  const [budgetPick, setBudgetPick] = useState<ReadBudget | null>(null)
  const [focus, setFocus] = useState('')
  // How long the read waits between parts (null: what its reader takes unasked).
  const [pausePick, setPausePick] = useState<ReadPause | null>(null)
  // Looking for a read of this agent's still going, or waiting for its review.
  const [opening, setOpening] = useState(true)
  const dragDepth = useRef(0)
  const fileRef = useRef<HTMLInputElement>(null)
  const textRef = useRef<HTMLTextAreaElement>(null)
  const quota = useQuotaStore((s) => s.status)
  const name = agent.name

  useEffect(() => { if (!asUser) void useQuotaStore.getState().refresh() }, [asUser])
  useEffect(() => {
    getReader(agent.slug, asUser, kb ? { kb, tier } : undefined).then(setReader).catch(() => setReader({ model: '', step_tokens: 0 }))
  }, [agent.slug, asUser, kb, tier])
  useEffect(() => {
    (kb ? kbApi.get(kb).then(kbHolds) : getCurrentSetup(agent.slug, asUser)).then(setCurrent).catch(() => setCurrent(null))
  }, [agent.slug, asUser, kb])
  // A read started earlier goes on in the background: open on it — still reading, or ready to review.
  // Not when opened to read documents it keeps (the exam's "Read this part"): that's a new read.
  const toRead = !!agent.readDocs?.length || !!agent.files?.length || !!agent.instructions
  useEffect(() => {
    let live = true
    getLatestRead(agent.slug, asUser, kb).then((found) => {
      if (!live || !found || toRead) return
      setOpening(false)
      if (found.state === 'running') {
        setJob(found)
        setStartedAt(found.started * 1000)
        setNow(Date.now())
        setStep('reading')
      } else if (found.state === 'done' && found.result) {
        setJob(found)
        setReview(startReview(found.result))
        setStep('review')
      }
    }).catch(() => undefined).finally(() => { if (live) setOpening(false) })
    return () => { live = false }
  }, [agent.slug, asUser, kb, toRead])
  // A review the material changed under is gone: back to the material, never a blank step.
  useEffect(() => { if (step === 'review' && !review) setStep('material') }, [step, review])

  useEffect(() => {
    if (step !== 'reading') return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [step])

  // Follow the read until it ends.
  useEffect(() => {
    if (step !== 'reading' || !job || job.state !== 'running') return
    let live = true
    const t = setTimeout(() => {
      getRead(job.id, asUser).then((next) => {
        if (!live) return
        setJob(next)
        if (next.state === 'done' && next.result) {
          setReview(startReview(next.result))
          setStep('review')
        } else if (next.state === 'error') {
          setErr(next.error || 'Reading failed.')
          setStep('material')
        } else if (next.state === 'cancelled') {
          setStep('material')
        }
        if (next.state !== 'running' && !asUser) useQuotaStore.getState().refreshSoon()
      }).catch((e) => {
        if (!live) return
        setErr(message(e))
        setStep('material')
      })
    }, POLL_MS)
    return () => { live = false; clearTimeout(t) }
  }, [step, job, asUser])

  // Anything changed in the material: what was read from it no longer holds.
  const updateDocs = (fn: (prev: Doc[]) => Doc[]) => { setDocs(fn); setReview(null) }
  const editInstructions = (v: string) => { setInstructions(v); setReview(null) }
  const pickBudget = (b: ReadBudget) => { setBudgetPick(b); setReview(null) }
  const editFocus = (v: string) => { setFocus(v); setReview(null) }
  const patchDocs = useCallback((keys: string[], patch: Partial<Doc>) => {
    const ks = new Set(keys)
    setDocs((prev) => prev.map((d) => (ks.has(d.key) ? { ...d, ...patch } : d)))
    setReview(null)
  }, [])
  const patchDoc = (key: string, patch: Partial<Doc>) => patchDocs([key], patch)
  const removeDocs = useCallback((keys: string[]) => {
    keys.forEach((k) => gone.current.add(k))
    const ks = new Set(keys)
    setDocs((prev) => prev.filter((d) => !ks.has(d.key)))
    setReview(null)
  }, [])

  // Each document is read in full on the server — its pages, what reading it
  // costs — a few at a time: a folder of hundreds doesn't send hundreds at once.
  const queue = useRef<Doc[]>([])
  const active = useRef(0)
  /** Removed while they waited their turn: not sent. */
  const gone = useRef(new Set<string>())
  const pump = () => {
    while (active.current < STAGE_AT_ONCE && queue.current.length) {
      const doc = queue.current.shift()!
      if (gone.current.has(doc.key)) continue
      active.current += 1
      const what = doc.file ? { file: doc.file }
        : doc.folder ? { folder: { project: doc.folder.project, path: doc.folder.path, owner: doc.folder.owner } }
          : { libraryId: doc.pick!.id }
      stageDocument(what, asUser)
        .then(({ docs: got, warnings }) => patchDoc(doc.key, got[0]
          ? { status: 'ready', staged: got[0] }
          : { status: 'error', error: warnings.join(' ') || 'It could not be read.' }))
        .catch((e) => patchDoc(doc.key, { status: 'error', error: message(e) }))
        .finally(() => { active.current -= 1; pump() })
    }
  }
  const stage = (added: Doc[]) => { queue.current.push(...added); pump() }

  const addFiles = (list: FileList | File[] | null) => {
    if (!list) return
    const incoming = Array.from(list)
    const unreadable = incoming.filter((f) => !SETUP_EXTS.has(extOf(f.name)))
    const tooBig = incoming.filter((f) => SETUP_EXTS.has(extOf(f.name)) && f.size > MAX_FILE_BYTES)
    const seen = new Set(docs.filter((d) => d.file).map((d) => `${d.name}:${d.size}`))
    const fresh = incoming.filter((f) => SETUP_EXTS.has(extOf(f.name)) && f.size <= MAX_FILE_BYTES && !seen.has(`${f.name}:${f.size}`))
    const room = maxFiles - docs.length
    setNotice([
      unreadable.length ? `Left out ${unreadable.map((f) => f.name).join(', ')} — not a document it can read.` : '',
      tooBig.length ? `Left out ${tooBig.length} file${tooBig.length === 1 ? '' : 's'} over 25 MB.` : '',
      fresh.length > room ? `Up to ${maxFiles} documents.` : '',
    ].filter(Boolean).join(' '))
    if (fresh.length && room > 0) {
      const added: Doc[] = fresh.slice(0, room).map((file) => ({
        key: nextKey(), name: file.name, size: file.size, description: '', usage: 'auto', read: true, status: 'staging', file,
      }))
      updateDocs((prev) => [...prev, ...added])
      stage(added)
    }
  }

  const addPicks = (items: LibraryItem[]) => {
    const have = new Set(docs.filter((d) => d.pick).map((d) => d.pick!.id))
    const fresh = items.filter((i) => !have.has(i.id)).slice(0, maxFiles - docs.length)
    setNotice('')
    if (fresh.length) {
      const added: Doc[] = fresh.map((pick) => ({
        key: nextKey(), name: pick.filename, size: pick.size, usage: 'auto', read: true, status: 'staging', pick,
        // The library's own title is a good first answer to "what is it?".
        description: pick.status === 'done' && pick.title ? pick.title : '',
      }))
      updateDocs((prev) => [...prev, ...added])
      stage(added)
    }
    setPicking(null)
  }

  const addFolderFiles = (files: FolderFile[], said: string) => {
    const have = new Set(docs.filter((d) => d.folder).map((d) => folderKey(d.folder!)))
    const fresh = files.filter((f) => !have.has(folderKey(f))).slice(0, maxFiles - docs.length)
    setNotice(said)
    if (fresh.length) {
      const added: Doc[] = fresh.map((f) => ({
        key: nextKey(), name: f.name, size: f.size, description: '', usage: 'auto', read: true, status: 'staging',
        folder: { project: f.project, path: f.path, owner: f.owner, label: f.label },
      }))
      updateDocs((prev) => [...prev, ...added])
      stage(added)
    }
    setPicking(null)
  }

  /** Documents the agent keeps, not read (or partly), to read now: staged from its knowledge. */
  const [addingKnown, setAddingKnown] = useState(false)
  const addKnown = async (names: string[]) => {
    const have = new Set(docs.filter((d) => d.known).map((d) => d.name))
    const wanted = names.filter((n) => !have.has(n)).slice(0, maxFiles - docs.length)
    if (!wanted.length || addingKnown) return
    setAddingKnown(true)
    setNotice(names.length > wanted.length + have.size ? `Up to ${maxFiles} documents.` : '')
    try {
      const { docs: got, warnings } = await (kb ? kbApi.stage(kb, wanted) : stageKnowledge(agent.slug, wanted, asUser))
      updateDocs((prev) => [...prev, ...got.map((st): Doc => ({
        key: nextKey(), name: st.name, size: st.chars, description: '', usage: st.usage ?? 'auto', read: true,
        status: 'ready', staged: st, known: true,
      }))])
      if (warnings.length) setNotice(warnings.join(' '))
    } catch (e) {
      setNotice(message(e))
    } finally {
      setAddingKnown(false)
    }
  }
  const askedToRead = useRef(false)
  useEffect(() => {
    if (askedToRead.current) return
    askedToRead.current = true
    if (agent.readDocs?.length) void addKnown(agent.readDocs)
    // Picked when it was made (Studio's New public agent): staged now, as if dropped here.
    if (agent.files?.length) addFiles(agent.files)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const insertStarter = (text: string) => {
    const base = instructions.trimEnd()
    const lead = base ? `${base}\n` : ''
    editInstructions(lead + text)
    requestAnimationFrame(() => {
      const el = textRef.current
      if (!el) return
      el.focus()
      const open = lead.length + text.indexOf('[')
      const close = lead.length + text.indexOf(']') + 1
      if (open >= lead.length && close > open) el.setSelectionRange(open, close)
    })
  }

  const ready = docs.filter((d) => d.status === 'ready')
  const staging = docs.some((d) => d.status === 'staging')
  // Every document is kept whole and indexed, read or not.
  const fresh = ready.filter((d) => !d.known)   // the agent's own are searchable already
  const searchable = { docs: fresh.length, bytes: fresh.reduce((n, d) => n + (d.size || 0), 0) }
  const hasMaterial = ready.length > 0 || !!instructions.trim()
  const stepTokens = reader?.step_tokens || 0
  const readTokens = readTokensOf(docs)
  // By default the most that fits what's left today, up to Standard; on own keys or without a cap, Standard.
  const autoBudget: ReadBudget = useMemo(() => {
    if (asUser || !quotaLimited(quota) || !(quota.tokens.limit > 0)) return 'standard'
    const left = quota.tokens.remaining ?? Math.max(0, quota.tokens.limit - quota.tokens.used)
    return estimateRead(docs, instructions, stepTokens, READ_BUDGETS.standard).tokens <= left ? 'standard' : 'quick'
  }, [asUser, quota, docs, instructions, stepTokens])
  const budget = budgetPick ?? autoBudget
  const budgeted = readTokens > READ_BUDGETS[budget]
  const estimate = useMemo(() => estimateRead(docs, instructions, stepTokens, READ_BUDGETS[budget]), [docs, instructions, stepTokens, budget])
  const pause = pausePick ?? nearestPause(reader?.pause ?? DEFAULT_PAUSE)
  const needsModel = !!instructions.trim() || ready.some((d) => d.read)
  const noModel = needsModel && reader !== null && !reader.model
  const canRead = hasMaterial && !staging && !noModel && (reader !== null || !needsModel)

  const read = async () => {
    if (!canRead || step === 'reading') return
    if (review) { setStep('review'); return }
    setErr('')
    setJob(null)
    setStartedAt(Date.now())
    setNow(Date.now())
    setStep('reading')
    try {
      setJob(await startRead({
        agent: kb ? '' : agent.slug,
        instructions: kb ? '' : instructions,
        into: kb ? { kb, tier } : undefined,
        docs: ready.map((d) => ({ id: d.staged!.id, description: d.description, usage: d.usage, read: d.read })),
        budget,
        focus: budgeted ? focus.trim() : '',
        pause: pausePick ?? undefined,
        asUser,
      }))
    } catch (e) {
      setErr(message(e))
      setStep('material')
    }
  }

  const stopReading = () => {
    if (job) void cancelRead(job.id, asUser)
    setJob(null)
    setStep('material')
  }

  const apply = async () => {
    if (!review || applying) return
    setApplying(true)
    setErr('')
    if (kb) {
      try {
        setKbApplied(await kbApi.apply(kb, reviewedPreset(review), current?.has ? mode : 'add'))
        setStep('done')
      } catch (e) {
        setErr(message(e))
      } finally {
        setApplying(false)
      }
      return
    }
    try {
      const res = await applyAgentPreset(agent.slug, reviewedPreset(review), current?.has ? mode : 'add', asUser)
      // The agent's chat sends its instructions: mirror what FD stored (or,
      // without accounts, put the block in this browser's copy, in place of
      // an earlier one) and re-send. Not for an agent an admin set up for
      // someone else.
      if (!asUser) {
        const procs = useProcessStore.getState()
        const had = procs.getFleetInstructions(agent.slug)
        const next = res.stored ? res.instructions : [stripOwnerBlock(had), res.block].filter(Boolean).join('\n\n')
        if (next !== had) {
          void procs.setFleetInstructions(agent.slug, next)
            .then(() => useChatStore.getState().resendFleetIdentity(`proc-${agent.slug}`))
        }
      }
      setApplied(res)
      setStep('done')
    } catch (e) {
      setErr(message(e))
    } finally {
      setApplying(false)
    }
  }

  const close = () => {
    if (applying) return
    // A read goes on without the dialog, and the bell says when it's ready; a review waits a day.
    if (step === 'review' && !confirm(kb
      ? `Close the review? It waits here for a day — open ${name}'s Add documents to come back to it. Changes you made in it aren't kept.`
      : `Close the review? It waits here for a day — open ${name}'s Way of working to come back to it. Changes you made in it aren't kept.`)) return
    if (step === 'material' && (hasMaterial || docs.length > 0)
      && !confirm(kb ? `Close without adding to ${name}? What you added here is lost.`
        : `Close without setting up ${name}? It works as it is, but what you added here is lost.`)) return
    onClose()
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      if (picking || attaching) { setPicking(null); setAttaching(false) }
      else close()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  // Files dropped anywhere on the dialog while the material is on screen.
  const dropProps = step === 'material' && !picking && !attaching ? {
    onDragEnter: (e: DragEvent) => { if (e.dataTransfer.types.includes('Files')) { dragDepth.current++; setDragging(true) } },
    onDragOver: (e: DragEvent) => { if (e.dataTransfer.types.includes('Files')) e.preventDefault() },
    onDragLeave: () => { dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setDragging(false) },
    onDrop: (e: DragEvent) => { e.preventDefault(); dragDepth.current = 0; setDragging(false); addFiles(e.dataTransfer.files) },
  } : {}

  const stepIndex = step === 'reading' ? 0 : STEPS.findIndex((s) => s.id === step)
  const readCount = ready.filter((d) => d.read).length
  const readLabel = staging ? 'Reading pages…'
    : review ? 'Back to the review'
      : estimate.steps === 0 && ready.length ? 'Continue — knowledge only'
        : readCount ? `Read ${plural(readCount, 'document')}${estimate.steps > 1 ? ` in ${estimate.steps} steps` : ''}`
          : 'Read it'
  const footHint = review ? 'Nothing changed since it was read.'
    : staging ? 'Reading the documents’ pages — no tokens yet.'
      : noModel ? (reader?.note || 'No model is set up to read with. Keep the documents as knowledge only, or ask your admin.')
        : hasMaterial ? (kb ? 'You review everything before it goes into the knowledge base.' : 'You review everything before it reaches the agent.')
          : kb ? 'Add a document to start.' : 'Add instructions or a document to start.'

  return createPortal(
    <div className="fd-fade fixed inset-0 z-50 flex items-stretch justify-center bg-black/55 backdrop-blur-sm wide:items-center wide:p-5" onClick={close}>
      <div
        role="dialog"
        aria-label={`Set up ${name}`}
        className="fd-dialog fd-sheet fd-card-wide relative flex h-[100dvh] w-full flex-col overflow-hidden bg-[var(--fd-surface)] wide:h-[min(90vh,54rem)] wide:max-w-6xl wide:rounded-[var(--fd-radius-panel)] wide:border"
        onClick={(e) => e.stopPropagation()}
        {...dropProps}
      >
        {/* Header */}
        <div className="relative flex shrink-0 items-center gap-3 border-b border-[var(--fd-line)] px-4 py-3.5 wide:px-6 wide:py-4">
          <span className="pointer-events-none absolute -top-24 left-10 h-40 w-72 rounded-full bg-violet-500/10 blur-3xl" aria-hidden />
          {step === 'review' ? (
            <button onClick={() => setStep('material')} disabled={applying} aria-label="Back to your material"
              className="relative -ml-1.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-full text-zinc-400 transition-colors hover:bg-[var(--fd-hover)] hover:text-zinc-100 disabled:opacity-50">
              <ArrowLeft className="h-5 w-5" />
            </button>
          ) : (
            <span className="relative flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-md shadow-violet-500/25">
              {kb ? <BookMarked className="h-5 w-5" /> : <Wand2 className="h-5 w-5" />}
            </span>
          )}
          <div className="relative min-w-0">
            <h3 className="truncate text-base font-semibold tracking-tight text-zinc-100 wide:text-[17px]">
              {step === 'review' ? (kb ? `What goes into ${name}` : `What ${name} starts with`) : kb ? `Add to ${name}` : `Set up ${name}`}
            </h3>
            <p className="truncate text-xs text-zinc-500">
              {step === 'review' ? 'Keep what is right, fix what is not — then apply.'
                : kb ? 'Knowledge base · documents read once, searched by every agent you attach it to'
                  : `Your way of working${agent.role ? ` · ${agent.role}` : ''}${asUser && ownerLabel ? ` · for ${ownerLabel}` : ''}`}
            </p>
          </div>
          <ol className="relative ml-auto hidden items-center gap-0.5 rounded-full border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-1 shadow-sm md:flex" aria-label="Steps">
            {STEPS.map((s, i) => {
              const here = i === stepIndex
              const past = i < stepIndex
              return (
                <li key={s.id} aria-current={here ? 'step' : undefined}
                  className={`flex items-center gap-1.5 rounded-full py-1 pl-1 pr-3 text-xs font-medium transition-colors ${here
                    ? 'bg-violet-600 text-white shadow-sm shadow-violet-900/30' : past ? 'text-zinc-300' : 'text-zinc-500'}`}>
                  <span className={`flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-semibold tabular-nums ${here
                    ? 'bg-white/20 text-white' : past ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400' : 'bg-[var(--fd-selected)] text-zinc-500'}`}>
                    {past ? <Check className="h-3 w-3" strokeWidth={3} /> : i + 1}
                  </span>
                  {s.label}
                </li>
              )
            })}
          </ol>
          <button onClick={close} disabled={applying} aria-label="Close" title="Close (Esc)"
            className="relative ml-auto flex h-10 w-10 shrink-0 items-center justify-center rounded-full text-zinc-500 transition-colors hover:bg-[var(--fd-hover)] hover:text-zinc-100 disabled:opacity-50 md:ml-1">
            <X className="h-5 w-5" />
          </button>
        </div>

        {opening && (
          <div className="flex min-h-0 flex-1 items-center justify-center" role="status" aria-label="Opening">
            <Loader2 className="h-5 w-5 animate-spin text-zinc-500" />
          </div>
        )}

        {step === 'material' && !opening && (
          <>
            {current?.has && (
              <EarlierSetup name={name} kb={!!kb} addOnly={addOnly} current={current} mode={mode} onMode={(m) => { setMode(m); setReview(null) }}
                added={new Set(docs.filter((d) => d.known).map((d) => d.name))} adding={addingKnown}
                room={maxFiles - docs.length} onRead={(names) => void addKnown(names)} />
            )}
            <div className="flex min-h-0 flex-1 flex-col overflow-y-auto wide:flex-row wide:overflow-hidden">
              {/* Documents */}
              <section className="order-2 flex shrink-0 flex-col px-4 py-4 wide:order-1 wide:min-h-0 wide:flex-1 wide:shrink wide:overflow-y-auto wide:px-6 wide:py-5">
                <DocList docs={docs} maxFiles={maxFiles} agentName={name} kb={!!kb} stepTokens={stepTokens} budgeted={budgeted}
                  notice={notice} onUpload={() => fileRef.current?.click()}
                  onFolders={asUser ? undefined : () => setPicking('folders')}
                  onLibrary={asUser ? undefined : () => setPicking('library')}
                  onKnowledgeBase={asUser || kb || inStudio || !agent.slug ? undefined : () => setAttaching(true)}
                  onPatch={patchDocs} onRemove={removeDocs} />
                <input ref={fileRef} type="file" multiple accept={SETUP_ACCEPT} className="hidden"
                  onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} />
              </section>

              {/* On a phone, after the documents: they come first there. */}
              <div className="order-3 shrink-0 space-y-6 border-t border-[var(--fd-line)] bg-[var(--fd-shell)]/50 px-4 py-5 wide:hidden">
                {readTokens > READ_BUDGETS.quick && <BudgetPicker material={readTokens} budget={budget} onBudget={pickBudget} focus={focus} onFocus={editFocus} />}
                {estimate.steps > 1 && <PausePicker pause={pause} onPause={setPausePick} steps={estimate.steps} />}
                <HowItWorks name={name} kb={!!kb} />
                <UsageNote estimate={estimate} reader={reader} name={name} kb={!!kb} quota={asUser ? null : quota} knowledgeOnly={ready.some((d) => !d.read)} searchable={searchable} />
              </div>

              {/* Instructions, how it works, usage */}
              <aside className="order-1 shrink-0 space-y-6 border-b border-[var(--fd-line)] px-4 py-4 wide:order-2 wide:min-h-0 wide:w-[22rem] wide:overflow-y-auto wide:border-b-0 wide:border-l wide:bg-[var(--fd-shell)]/50 wide:px-5 wide:py-5 lg:w-[24rem]">
                {kb ? (
                  <ReadingModel reader={reader} onTier={(t) => { setTier(t); setReview(null) }} />
                ) : (
                <div>
                  <label htmlFor="setup-instructions" className="flex items-center gap-2 text-[15px] font-semibold tracking-tight text-zinc-100">
                    <PenLine className="h-4 w-4 text-[var(--fd-accent-text)]" /> How you work
                  </label>
                  <p className="mt-0.5 mb-2.5 text-xs text-zinc-500">Anything {name} should always keep in mind.</p>
                  <div className="rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] shadow-sm transition-shadow focus-within:border-violet-500/50 focus-within:ring-4 focus-within:ring-violet-500/10">
                    <textarea
                      id="setup-instructions"
                      ref={textRef}
                      value={instructions}
                      onChange={(e) => editInstructions(e.target.value)}
                      rows={6}
                      placeholder="e.g. Answer customers in Croatian. Never promise a delivery date. Ask me before refunding more than 200 EUR."
                      className="block w-full resize-y rounded-t-2xl bg-transparent px-3.5 pt-3 pb-2 text-base leading-relaxed text-zinc-100 placeholder:text-zinc-500 focus:outline-none wide:text-sm"
                    />
                    <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--fd-line)] px-2.5 py-2">
                      <span className="mr-0.5 text-[11px] text-zinc-500">Start with</span>
                      {STARTERS.map((s) => (
                        <button key={s.label} onClick={() => insertStarter(s.text)}
                          className="flex items-center gap-1 rounded-full bg-[var(--fd-selected)] px-2.5 py-1 text-[11px] font-medium text-zinc-400 transition-colors hover:bg-violet-500/15 hover:text-violet-700 dark:hover:text-violet-200">
                          <Plus className="h-3 w-3" /> {s.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
                )}

                <div className="hidden space-y-6 wide:block">
                  {readTokens > READ_BUDGETS.quick && <BudgetPicker material={readTokens} budget={budget} onBudget={pickBudget} focus={focus} onFocus={editFocus} />}
                  {estimate.steps > 1 && <PausePicker pause={pause} onPause={setPausePick} steps={estimate.steps} />}
                  <HowItWorks name={name} kb={!!kb} />
                  <UsageNote estimate={estimate} reader={reader} name={name} kb={!!kb} quota={asUser ? null : quota} knowledgeOnly={ready.some((d) => !d.read)} searchable={searchable} />
                </div>
              </aside>
            </div>

            <Footer err={err}>
              <button onClick={close} className={QUIET_BTN}>{kb ? 'Close' : 'Skip for now'}</button>
              <span className={`text-xs wide:ml-auto wide:text-right ${noModel ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
                {footHint}
              </span>
              <button onClick={read} disabled={!canRead && !review} className={PRIMARY_BTN}>
                {staging ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                {readLabel}
              </button>
            </Footer>
          </>
        )}

        {step === 'reading' && (
          <ReadingView job={job} name={name} now={now} elapsed={now - startedAt} onStop={stopReading}
            docs={docs.length
              ? docs.filter((d) => d.status === 'ready').map((d) => ({ key: d.key, name: d.name, read: d.read }))
              : (job?.docs ?? []).map((d, i) => ({ key: `${i}`, ...d }))} />
        )}

        {step === 'review' && review && (
          <>
            {kb && (
              <p className="shrink-0 border-b border-[var(--fd-line)] bg-violet-500/[0.06] px-4 py-2.5 text-xs leading-relaxed text-zinc-400 wide:px-6">
                <span className="font-medium text-zinc-200">Facts, terms and documents go into {name}.</span>{' '}
                Rules, skills, ask-first items and templates are kept with it as suggestions — offered to the agents you attach it to, never forced on them.
              </p>
            )}
            <PresetReview review={review} disabled={applying} onChange={setReview} />
            <Footer err={err}>
              <button onClick={() => setStep('material')} disabled={applying} className={QUIET_BTN}>
                <ArrowLeft className="h-4 w-4" /> Back to your material
              </button>
              <span className="text-xs text-zinc-500 wide:ml-auto">
                Keeping {plural(keptCount(review), 'item')}
              </span>
              <button onClick={apply} disabled={applying || keptCount(review) === 0} className={PRIMARY_BTN}>
                {applying ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
                {applying ? 'Applying…' : current?.has && mode === 'replace' ? (kb ? `Replace what ${name} holds` : `Replace ${name}'s setup`) : `Apply to ${name}`}
              </button>
            </Footer>
          </>
        )}

        {step === 'done' && kbApplied && (
          <>
            <KbDone name={name} applied={kbApplied} />
            <Footer>
              <button onClick={onClose} className={`${PRIMARY_BTN} w-full wide:ml-auto wide:w-auto`}>
                <Check className="h-4 w-4" /> Done
              </button>
            </Footer>
          </>
        )}

        {step === 'done' && applied && (
          <>
            <Done name={name} applied={applied} hadSetup={!!current?.has} />
            <Footer>
              <button onClick={onClose} className={`${PRIMARY_BTN} w-full wide:ml-auto wide:w-auto`}>
                <Check className="h-4 w-4" /> Done
              </button>
            </Footer>
          </>
        )}

        {dragging && (
          <div className="pointer-events-none absolute inset-3 z-40 flex items-center justify-center rounded-[calc(var(--fd-radius-panel)-0.5rem)] border-2 border-dashed border-violet-500/70 bg-violet-500/10 backdrop-blur-[2px]">
            <div className="fd-fade flex flex-col items-center gap-3 text-center">
              <span className="flex h-16 w-16 items-center justify-center rounded-3xl bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-lg shadow-violet-500/30">
                <Upload className="h-7 w-7" />
              </span>
              <p className="text-base font-semibold text-zinc-100">Drop to add to {name}'s documents</p>
              <p className="text-xs text-zinc-500">PDF, Word, Excel, PowerPoint, text, Markdown, CSV, HTML</p>
            </div>
          </div>
        )}

        {picking === 'library' && (
          <LibraryPicker
            have={new Set(docs.filter((d) => d.pick).map((d) => d.pick!.id))}
            room={maxFiles - docs.length}
            onCancel={() => setPicking(null)}
            onAdd={addPicks}
          />
        )}
        {attaching && (
          <KbPicker agent={agent} onBack={() => setAttaching(false)}
            onChanged={(names) => setNotice(names.length
              ? `Attached: ${names.join(', ')}. ${name} searches ${names.length === 1 ? 'it' : 'them'} from its next reply — nothing to read here.`
              : 'No knowledge base is attached now.')} />
        )}
        {picking === 'folders' && (
          <FolderPicker
            have={new Set(docs.filter((d) => d.folder).map((d) => folderKey(d.folder!)))}
            room={maxFiles - docs.length}
            onCancel={() => setPicking(null)}
            onAdd={addFolderFiles}
          />
        )}
      </div>
    </div>,
    document.body,
  )
}

// ── Pieces ───────────────────────────────────────────────────────────

/** A small heading over a part of the side panel. */
function SideLabel({ icon: Icon, children }: { icon: LucideIcon; children: ReactNode }) {
  return (
    <p className="fd-section-label mb-2.5 flex items-center gap-1.5">
      <Icon className="h-3.5 w-3.5" /> {children}
    </p>
  )
}

const PRIMARY_BTN = 'inline-flex h-10 items-center justify-center gap-2 rounded-full bg-violet-600 px-5 text-sm font-semibold text-white shadow-sm shadow-violet-900/20 transition-colors hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-50'
const QUIET_BTN = 'inline-flex h-10 items-center justify-center gap-2 rounded-full border border-[var(--fd-line)] px-4 text-sm font-medium text-zinc-400 transition-colors hover:bg-[var(--fd-hover)] hover:text-zinc-100 disabled:opacity-50'

/** The bar along the bottom: what can be done next, and what went wrong. */
function Footer({ err, children }: { err?: string; children: ReactNode }) {
  return (
    <div className="shrink-0 border-t border-[var(--fd-line)] bg-[var(--fd-surface)] px-4 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] wide:px-6">
      {err && <p role="alert" className="mb-2 rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{err}</p>}
      <div className="flex flex-col-reverse gap-2 wide:flex-row wide:items-center wide:gap-3">{children}</div>
    </div>
  )
}

/** "6 rules, 1 skill, 3 documents" — the groups a setup gave, those it has. */
function setupSummary(c: Pick<SetupCounts, 'rules' | 'escalation' | 'templates' | 'glossary' | 'intents' | 'facts' | 'knowledge' | 'tables'>): string {
  const parts = [
    c.rules && plural(c.rules, 'rule'), c.intents && plural(c.intents, 'skill'), c.knowledge && plural(c.knowledge, 'document'),
    c.tables && plural(c.tables, 'table'), c.facts && plural(c.facts, 'fact'), c.escalation && `${c.escalation} ask-you-first`, c.templates && plural(c.templates, 'template'),
    c.glossary && plural(c.glossary, 'term'),
  ].filter(Boolean)
  return parts.length ? parts.join(', ') : 'nothing yet'
}

/** The setup an agent already has, and whether the new one adds to it or replaces it. */
function EarlierSetup({ name, kb = false, addOnly = false, current, mode, onMode, added, adding, room, onRead }: {
  name: string
  /** A knowledge base's, not an agent's. */
  kb?: boolean
  /** Only "Add to it": a knowledge base shared with the person to edit — its owner alone replaces it. */
  addOnly?: boolean
  current: CurrentSetup
  mode: ApplyMode
  onMode: (m: ApplyMode) => void
  /** Its documents already among the material, to read. */
  added: Set<string>
  adding: boolean
  /** How many more documents the material takes. */
  room: number
  /** Read these of its documents now (their names). */
  onRead: (names: string[]) => void
}) {
  // Its documents not read (or partly), for the person to pick from.
  const unread = current.knowledge.filter((k) => k.doc && k.read?.state !== 'full')
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const choosable = unread.filter((k) => !added.has(k.doc!))
  const chosen = choosable.filter((k) => picked.has(k.doc!)).map((k) => k.doc!)
  const toggle = (doc: string) => setPicked((prev) => {
    const next = new Set(prev)
    if (next.has(doc)) next.delete(doc)
    else next.add(doc)
    return next
  })
  const summary = setupSummary({
    ...current, intents: current.skills.length, knowledge: current.knowledge.length, tables: current.tables?.length ?? 0,
  })
  const options: { id: ApplyMode; label: string }[] = addOnly
    ? [{ id: 'add', label: 'Add to it' }]
    : [{ id: 'add', label: 'Add to it' }, { id: 'replace', label: 'Replace it' }]
  return (
    <div className="shrink-0 border-b border-[var(--fd-line)] bg-gradient-to-r from-violet-500/[0.07] to-transparent px-4 py-3.5 wide:px-6">
      <div className="flex flex-col gap-2.5 wide:flex-row wide:items-center">
        <span className="hidden h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)] wide:flex">
          <BookOpen className="h-4 w-4" />
        </span>
        <p className="min-w-0 flex-1 text-xs leading-relaxed text-zinc-400">
          <span className="font-semibold text-zinc-100">{kb ? `${name} already holds` : `${name} already has a setup`}:</span> {summary}.
          {current.knowledge.length > 0 && (
            <span className="text-zinc-500"> Documents: {current.knowledge.map((k) => k.title).join(', ')}.</span>
          )}
        </p>
        {options.length > 1 && <div role="radiogroup" aria-label="Add to its setup or replace it"
          className="flex shrink-0 self-start rounded-full border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-0.5 shadow-sm wide:self-auto">
          {options.map((o) => (
            <button key={o.id} role="radio" aria-checked={mode === o.id} onClick={() => onMode(o.id)}
              className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors ${
                mode === o.id ? 'bg-violet-600 text-white shadow-sm' : 'text-zinc-400 hover:text-zinc-100'
              }`}>
              {o.label}
            </button>
          ))}
        </div>}
      </div>
      <p className="mt-1.5 text-[11px] text-zinc-500 wide:pl-[2.625rem]">
        {kb ? (mode === 'add'
          ? 'What you add now joins it. A document you give again replaces its earlier copy (a spreadsheet, its tables too).'
            + (addOnly ? ' It is shared with you to add to: only its owner can replace what it holds.' : '')
          : 'Its documents, facts, terms, tables and suggestions are taken out and this read goes in their place.')
          : mode === 'add'
            ? 'What you add now joins it. A document you give again replaces its earlier copy (a spreadsheet, its tables too); newer rules come first.'
            : 'Its earlier rules, skills, documents and tables are taken out and this setup goes in their place. Facts it already learned stay.'}
      </p>
      {unread.length > 0 && (
        <div className="mt-3 overflow-hidden rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] shadow-sm">
          <div className="flex items-center gap-2 border-b border-[var(--fd-line)] px-3.5 py-2.5">
            <BookOpen className="h-3.5 w-3.5 shrink-0 text-violet-500 dark:text-violet-400" />
            <p className="min-w-0 flex-1 text-xs text-zinc-300">
              <span className="font-medium text-zinc-200">Not read yet</span>
              <span className="text-zinc-500"> · {unread.length} of its {plural(current.knowledge.length, 'document')} — searchable, but {kb ? 'no facts or terms' : 'no rules or skills'} taken from them</span>
            </p>
            {choosable.length > 1 && (
              <button onClick={() => setPicked(chosen.length === choosable.length ? new Set() : new Set(choosable.map((k) => k.doc!)))}
                className="shrink-0 text-[11px] text-violet-700 hover:underline dark:text-violet-300">
                {chosen.length === choosable.length ? 'None' : 'All'}
              </button>
            )}
          </div>
          <ul className="max-h-36 overflow-y-auto py-1">
            {unread.map((k) => {
              const doc = k.doc!
              const isAdded = added.has(doc)
              return (
                <li key={doc}>
                  <label className={`flex items-center gap-2.5 px-3.5 py-1.5 text-xs ${isAdded ? 'opacity-60' : 'cursor-pointer hover:bg-[var(--fd-hover)]'}`}>
                    <input type="checkbox" checked={isAdded || picked.has(doc)} disabled={isAdded}
                      onChange={() => toggle(doc)} className="h-3.5 w-3.5 shrink-0 accent-violet-600" />
                    <span className="min-w-0 flex-1 truncate text-zinc-200" title={k.title}>{k.title}</span>
                    <span className={`shrink-0 text-[11px] ${k.read?.state === 'partial' ? 'text-amber-700 dark:text-amber-400' : 'text-zinc-500'}`}>
                      {isAdded ? 'Added below' : readLine(k.read)}
                    </span>
                  </label>
                </li>
              )
            })}
          </ul>
          <div className="flex flex-col gap-2 border-t border-[var(--fd-line)] px-3.5 py-2.5 wide:flex-row wide:items-center">
            <p className="min-w-0 flex-1 text-[11px] text-zinc-500">
              Pick the ones to read now. They join your documents below, where you choose how much is read — only what wasn’t read before.
            </p>
            <button onClick={() => onRead(chosen)} disabled={!chosen.length || adding || room <= 0}
              className="flex h-8 shrink-0 items-center justify-center gap-1.5 rounded-full bg-violet-600 px-3.5 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-violet-500 disabled:opacity-50">
              {adding ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
              {chosen.length ? `Add ${plural(chosen.length, 'document')} to read` : 'Add to read'}
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

/** How much of material bigger than the smallest budget is read — its most
 *  instructive sections up to the budget — and, then, what to read first. */
function BudgetPicker({ material, budget, onBudget, focus, onFocus }: {
  /** The documents to read, in tokens. */
  material: number
  budget: ReadBudget
  onBudget: (b: ReadBudget) => void
  focus: string
  onFocus: (v: string) => void
}) {
  // Each budget until the first that takes all of it, which says so.
  const options = BUDGET_ORDER.filter((_, i) => i === 0 || READ_BUDGETS[BUDGET_ORDER[i - 1]] < material)
  const partial = material > READ_BUDGETS[budget]
  return (
    <div>
      <SideLabel icon={Gauge}>How much to read</SideLabel>
      <div role="radiogroup" aria-label="How much to read"
        className={`grid gap-1 rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-1 shadow-sm ${options.length === 3 ? 'grid-cols-3' : 'grid-cols-2'}`}>
        {options.map((b) => {
          const on = budget === b
          return (
            <button key={b} role="radio" aria-checked={on} onClick={() => onBudget(b)}
              className={`rounded-xl px-2 py-2 text-center transition-colors ${
                on ? 'bg-violet-600 text-white shadow-sm' : 'text-zinc-400 hover:bg-[var(--fd-hover)] hover:text-zinc-100'
              }`}>
              <span className="block text-xs font-medium">{READ_BUDGETS[b] >= material ? 'All of it' : BUDGET_LABELS[b]}</span>
              <span className={`block text-[10px] tabular-nums ${on ? 'text-violet-100' : 'text-zinc-500'}`}>
                ~{kTokens(Math.min(material, READ_BUDGETS[b]))}
              </span>
            </button>
          )
        })}
      </div>
      <p className="mt-2 text-[11px] leading-snug text-zinc-500">
        {partial
          ? 'The sections with the most rules, steps and definitions are read, up to this. All of it stays searchable.'
          : 'All of it is read.'}
      </p>
      {partial && (
        <label className="mt-2.5 block">
          <span className="mb-1 flex items-center gap-1 text-[11px] font-medium text-zinc-500">
            <Target className="h-3 w-3" /> Focus on <span className="font-normal text-zinc-600">· optional</span>
          </span>
          <input
            value={focus}
            maxLength={300}
            onChange={(e) => onFocus(e.target.value)}
            placeholder="e.g. discount rates, valuing banks"
            className="w-full rounded-xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] px-3 py-2 text-base text-zinc-200 shadow-sm placeholder:text-zinc-500 focus:border-violet-500/60 focus:outline-none focus:ring-4 focus:ring-violet-500/10 wide:text-sm"
          />
          <span className="mt-1 block text-[11px] text-zinc-500">Sections closest to this are read first.</span>
        </label>
      )}
    </div>
  )
}

/** How long the read waits after each part before the next: a provider's
 *  per-minute limits stay far off, at the cost of a longer read. */
function PausePicker({ pause, onPause, steps }: {
  pause: ReadPause
  onPause: (p: ReadPause) => void
  /** The parts the read takes; one more call puts them together. */
  steps: number
}) {
  const adds = steps * pause
  return (
    <div>
      <SideLabel icon={Timer}>Pause between parts</SideLabel>
      <div role="radiogroup" aria-label="Pause between parts"
        className="grid grid-cols-6 gap-1 rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-1 shadow-sm">
        {READ_PAUSES.map((p) => {
          const on = pause === p
          return (
            <button key={p} role="radio" aria-checked={on} onClick={() => onPause(p)}
              className={`rounded-xl px-1 py-2 text-center text-xs font-medium tabular-nums transition-colors ${
                on ? 'bg-violet-600 text-white shadow-sm' : 'text-zinc-400 hover:bg-[var(--fd-hover)] hover:text-zinc-100'
              }`}>
              {p === 0 ? 'None' : `${p} s`}
            </button>
          )
        })}
      </div>
      <p className="mt-2 text-[11px] leading-snug text-zinc-500">
        {pause === 0
          ? 'No waiting — fastest. A provider with tight limits may say it is busy; the read waits that out.'
          : `A short wait after each part keeps the provider's limits far off. Adds about ${
            adds >= 90 ? `${Math.round(adds / 60)} min` : `${adds} s`} to this read.`}
      </p>
    </div>
  )
}

function HowItWorks({ name, kb = false }: { name: string; kb?: boolean }) {
  const steps: { icon: LucideIcon; title: string; text: string }[] = kb ? [
    { icon: Upload, title: 'You add', text: 'Your documents — and, for each, what it is. Every one is kept whole and searchable, read or not.' },
    { icon: Sparkles, title: 'Your model reads it', text: 'In steps it can take in — long material by its most instructive sections, within your budget — it finds facts and terms, and how to work (rules, skills, templates) as suggestions. This uses your daily allowance; search-only documents don’t.' },
    { icon: CheckCircle2, title: 'You review', text: `Keep what's right, fix what isn't. Nothing goes into ${name} until you apply — then every agent it is attached to searches it.` },
  ] : [
    { icon: Upload, title: 'You add', text: 'Your instructions and documents — and, for each document, what it is and how to use it.' },
    { icon: Sparkles, title: 'Your model reads it', text: 'In steps it can take in — long material by its most instructive sections, within your budget — it turns it into rules, skills, facts, templates and a glossary. This uses your daily allowance; knowledge-only documents don’t.' },
    { icon: CheckCircle2, title: 'You review', text: `Keep what's right, fix what isn't. Nothing reaches ${name} until you apply.` },
  ]
  return (
    <div>
      <SideLabel icon={Lightbulb}>How it works</SideLabel>
      <ol>
        {steps.map(({ icon: Icon, title, text }, i) => (
          <li key={title} className="relative flex gap-3 pb-4 last:pb-0">
            {i < steps.length - 1 && <span className="absolute left-[0.9375rem] top-8 bottom-1 w-px bg-[var(--fd-line)]" aria-hidden />}
            <span className="relative flex h-[1.875rem] w-[1.875rem] shrink-0 items-center justify-center rounded-full border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] text-[var(--fd-accent-text)] shadow-sm">
              <Icon className="h-3.5 w-3.5" />
            </span>
            <div className="min-w-0 pt-1">
              <p className="text-[13px] font-medium text-zinc-200">{title}</p>
              <p className="mt-0.5 text-[11px] leading-relaxed text-zinc-500">{text}</p>
            </div>
          </li>
        ))}
      </ol>
    </div>
  )
}

/** What reading the material costs, against what is left today. */
function UsageNote({ estimate, reader, name, kb = false, quota, knowledgeOnly, searchable }: {
  estimate: { steps: number; tokens: number }
  reader: Reader | null
  /** The agent being set up (or the knowledge base read into). */
  name: string
  kb?: boolean
  quota: QuotaStatus | null
  /** Some documents are kept as knowledge only. */
  knowledgeOnly: boolean
  /** The documents, all of which become searchable knowledge. */
  searchable: { docs: number; bytes: number }
}) {
  const { steps, tokens } = estimate
  const whose = reader?.via === 'agent' ? `, ${name}'s own model` : ''
  const how = reader?.model ? ` in ${plural(steps, 'step')} by ${reader.model}${whose}` : ''
  let body: ReactNode
  if (!tokens) {
    body = (
      <p className="text-[11px] leading-relaxed text-zinc-500">
        {knowledgeOnly
          ? 'Documents kept as knowledge only cost no tokens.'
          : 'Reading your material takes tokens from your daily allowance — how many depends on what you add.'}
      </p>
    )
  } else if (quota?.byok) {
    body = <p className="text-[11px] text-zinc-500">About {kTokens(tokens)} tokens{how}, on your own AI keys.</p>
  } else if (quotaLimited(quota) && quota.tokens.limit > 0) {
    const { used, limit, remaining } = quota.tokens
    const left = remaining ?? Math.max(0, limit - used)
    const usedPct = Math.min(100, (used / limit) * 100)
    const estPct = Math.min(100 - usedPct, (tokens / limit) * 100)
    body = (
      <>
        <div className="flex h-2 overflow-hidden rounded-full bg-[var(--fd-selected)]" aria-hidden>
          <span className="bg-zinc-500/60" style={{ width: `${usedPct}%` }} />
          <span className={`transition-[width] duration-500 ${tokens > left ? 'bg-amber-500' : 'bg-gradient-to-r from-violet-600 to-fuchsia-500'}`} style={{ width: `${estPct}%` }} />
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-zinc-500">
          About <span className="font-semibold text-zinc-200">{kTokens(tokens)}</span> tokens{how}, of the {kTokens(left)} you have left today.
        </p>
        {tokens > left && (
          <p className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
            That is more than you have left. Reading stops when the allowance runs out and keeps what it read —
            or read less (Quick), or keep the long documents as knowledge only, which costs nothing.
          </p>
        )}
      </>
    )
  } else {
    body = <p className="text-[11px] text-zinc-500">About {kTokens(tokens)} tokens{how}.</p>
  }
  return (
    <div>
      <SideLabel icon={Gauge}>Usage</SideLabel>
      <div className="rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-3.5 shadow-sm">
      {body}
      {searchable.docs > 0 && (
        <p className="mt-2 border-t border-[var(--fd-line)] pt-2 text-[11px] leading-relaxed text-zinc-500">
          {searchable.docs === 1 ? 'The document' : `All ${searchable.docs} documents`}
          {searchable.bytes > 0 ? ` (${fmtBytes(searchable.bytes)})` : ''} {searchable.docs === 1 ? 'becomes' : 'become'} searchable
          {kb ? ` in ${name}, for every agent it is attached to` : ` knowledge for ${name}`}, read or not — no tokens.
        </p>
      )}
      {reader?.note && reader.model && <p className="mt-1 text-[11px] text-zinc-500">{reader.note}</p>}
      </div>
    </div>
  )
}

function Done({ name, applied, hadSetup }: { name: string; applied: AppliedPreset; hadSetup: boolean }) {
  const c = applied.counts
  const tiles: { icon: LucideIcon; n: number; label: string }[] = [
    { icon: ScrollText, n: c.rules, label: c.rules === 1 ? 'rule' : 'rules' },
    { icon: ListChecks, n: c.intents, label: c.intents === 1 ? 'skill' : 'skills' },
    { icon: Lightbulb, n: c.facts, label: c.facts === 1 ? 'fact' : 'facts' },
    { icon: Hand, n: c.escalation, label: 'ask you first' },
    { icon: BookOpen, n: c.knowledge, label: c.knowledge === 1 ? 'document' : 'documents' },
    { icon: Table2, n: c.tables ?? 0, label: c.tables === 1 ? 'table' : 'tables' },
    { icon: LayoutTemplate, n: c.templates, label: c.templates === 1 ? 'template' : 'templates' },
    { icon: BookA, n: c.glossary, label: c.glossary === 1 ? 'term' : 'terms' },
  ].filter((t) => t.n > 0)
  return (
    <div className="relative flex min-h-0 flex-1 flex-col items-center justify-center overflow-y-auto px-6 py-10 text-center">
      <span className="pointer-events-none absolute left-1/2 top-[18%] h-56 w-56 -translate-x-1/2 rounded-full bg-emerald-500/10 blur-3xl" aria-hidden />
      <span className="fd-rise relative mb-5 flex h-16 w-16 items-center justify-center rounded-3xl bg-gradient-to-br from-emerald-400 to-teal-500 text-white shadow-lg shadow-emerald-500/25">
        <Check className="h-8 w-8" strokeWidth={2.5} />
      </span>
      <h4 className="relative text-xl font-semibold tracking-tight text-zinc-100">{name} now works your way</h4>
      <p className="relative mt-1 text-sm text-zinc-500">It goes by this from its next reply.</p>
      {tiles.length > 0 && (
        <ul className="relative mt-7 grid w-full max-w-xl grid-cols-2 gap-2.5 wide:grid-cols-3">
          {tiles.map(({ icon: Icon, n, label }, i) => (
            <li key={label} style={{ animationDelay: `${i * 40}ms` }}
              className="fd-rise flex items-center gap-3 rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] px-3.5 py-3 text-left shadow-sm">
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)]">
                <Icon className="h-4 w-4" />
              </span>
              <span className="min-w-0">
                <span className="block text-lg font-semibold leading-tight tabular-nums text-zinc-100">{n}</span>
                <span className="block truncate text-[11px] text-zinc-500">{label}</span>
              </span>
            </li>
          ))}
        </ul>
      )}
      {hadSetup && applied.mode === 'add' && (
        <p className="mt-4 text-xs text-zinc-400">Added to its earlier setup — in all it now has {setupSummary(applied.totals)}.</p>
      )}
      {c.facts > 0 && (
        <p className="mt-4 text-xs text-zinc-500">
          {applied.running ? 'Its facts are being added now.' : `Its facts are added as soon as ${name} is up.`}
        </p>
      )}
      {!!c.read_again && (
        <p className="mt-4 text-xs text-zinc-500">
          It read more of {plural(c.read_again, 'document')} it already had; what it already kept stays as it is.
        </p>
      )}
      {c.knowledge > 0 && (
        <p className="mt-1 text-xs text-zinc-500">
          The documents are in its workspace, in the knowledge folder
          {applied.parts > 0 ? ` — the long ones in ${applied.parts} parts, so it can search all of them` : ''}
          {applied.sections ? `${applied.parts > 0 ? ',' : ' —'} with a map of their ${applied.sections.toLocaleString()} sections` : ''}.
        </p>
      )}
      {!!applied.tables?.length && (
        <p className="mt-1 text-xs text-zinc-500">
          {applied.running ? 'The spreadsheets are going into its datastore now' : `The spreadsheets go into its datastore as soon as ${name} is up`}
          {' '}as {plural(applied.tables.length, 'table')} it can query: {applied.tables.join(', ')}.
        </p>
      )}
      {!!applied.warnings?.length && (
        <ul className="mt-3 max-w-lg space-y-0.5 text-left text-xs text-amber-700 dark:text-amber-400">
          {applied.warnings.map((w) => <li key={w}>{w}</li>)}
        </ul>
      )}
    </div>
  )
}

/** Which of the person's models reads into a knowledge base: it has no model of its own. */
function ReadingModel({ reader, onTier }: { reader: Reader | null; onTier: (tier: string) => void }) {
  const tiers = reader?.tiers ?? []
  return (
    <div>
      <SideLabel icon={Cpu}>Reading model</SideLabel>
      {tiers.length > 1 ? (
        <div role="radiogroup" aria-label="Reading model" className="space-y-1 rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-1 shadow-sm">
          {tiers.map((t) => {
            const on = reader?.tier === t.tier
            return (
              <button key={t.tier} role="radio" aria-checked={on} onClick={() => onTier(t.tier)}
                className={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left transition-colors ${on
                  ? 'bg-violet-600 text-white shadow-sm' : 'text-zinc-300 hover:bg-[var(--fd-hover)] hover:text-zinc-100'}`}>
                <span className="min-w-0 flex-1">
                  <span className="block text-xs font-medium capitalize">{t.tier}</span>
                  <span className={`block truncate text-[11px] ${on ? 'text-violet-100' : 'text-zinc-500'}`}>{t.model}</span>
                </span>
                {on && <Check className="h-3.5 w-3.5 shrink-0" />}
              </button>
            )
          })}
        </div>
      ) : (
        <p className="rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] px-3.5 py-2.5 text-xs text-zinc-300 shadow-sm">
          {reader === null ? 'Looking…' : reader.model || 'No model is set up to read with.'}
        </p>
      )}
      <p className="mt-2 text-[11px] leading-snug text-zinc-500">
        A knowledge base has no model of its own: one of yours reads it, on your allowance. A careful model finds more.
      </p>
    </div>
  )
}

function KbDone({ name, applied }: { name: string; applied: KbApplied }) {
  const c = applied.counts
  const suggested = c.rules + c.intents + c.escalation + c.templates
  const tiles: { icon: LucideIcon; n: number; label: string }[] = [
    { icon: BookOpen, n: c.knowledge, label: c.knowledge === 1 ? 'document' : 'documents' },
    { icon: Lightbulb, n: c.facts, label: c.facts === 1 ? 'fact' : 'facts' },
    { icon: BookA, n: c.glossary, label: c.glossary === 1 ? 'term' : 'terms' },
    { icon: Table2, n: c.tables ?? 0, label: c.tables === 1 ? 'table' : 'tables' },
    { icon: ListChecks, n: suggested, label: suggested === 1 ? 'suggestion' : 'suggestions' },
  ].filter((t) => t.n > 0)
  const users = applied.kb.users
  return (
    <div className="relative flex min-h-0 flex-1 flex-col items-center justify-center overflow-y-auto px-6 py-10 text-center">
      <span className="pointer-events-none absolute left-1/2 top-[18%] h-56 w-56 -translate-x-1/2 rounded-full bg-emerald-500/10 blur-3xl" aria-hidden />
      <span className="fd-rise relative mb-5 flex h-16 w-16 items-center justify-center rounded-3xl bg-gradient-to-br from-emerald-400 to-teal-500 text-white shadow-lg shadow-emerald-500/25">
        <Check className="h-8 w-8" strokeWidth={2.5} />
      </span>
      <h4 className="relative text-xl font-semibold tracking-tight text-zinc-100">{name} is ready</h4>
      <p className="relative mt-1 text-sm text-zinc-500">
        {users ? `The ${plural(users, 'agent')} it is attached to search it from their next reply.` : 'Attach it to an agent, and it searches it with its own documents.'}
      </p>
      {tiles.length > 0 && (
        <ul className="relative mt-7 grid w-full max-w-xl grid-cols-2 gap-2.5 wide:grid-cols-3">
          {tiles.map(({ icon: Icon, n, label }, i) => (
            <li key={label} style={{ animationDelay: `${i * 40}ms` }}
              className="fd-rise flex items-center gap-3 rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] px-3.5 py-3 text-left shadow-sm">
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--fd-accent-soft)] text-[var(--fd-accent-text)]">
                <Icon className="h-4 w-4" />
              </span>
              <span className="min-w-0">
                <span className="block text-lg font-semibold leading-tight tabular-nums text-zinc-100">{n}</span>
                <span className="block truncate text-[11px] text-zinc-500">{label}</span>
              </span>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-4 text-xs text-zinc-400">In all it now holds {setupSummary({
        rules: 0, escalation: 0, templates: 0, intents: 0, glossary: applied.totals.glossary, facts: applied.totals.facts,
        knowledge: applied.totals.knowledge, tables: applied.totals.tables,
      })}.</p>
      {suggested > 0 && (
        <p className="mt-1 text-xs text-zinc-500">The rules, skills and templates it found are kept as suggestions, for the agents you attach it to.</p>
      )}
      {!!c.read_again && (
        <p className="mt-1 text-xs text-zinc-500">It read more of {plural(c.read_again, 'document')} it already had.</p>
      )}
      {!!applied.warnings?.length && (
        <ul className="mt-3 max-w-lg space-y-0.5 text-left text-xs text-amber-700 dark:text-amber-400">
          {applied.warnings.map((w) => <li key={w}>{w}</li>)}
        </ul>
      )}
    </div>
  )
}
