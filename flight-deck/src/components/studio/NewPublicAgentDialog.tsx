import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft, ArrowRight, Check, ExternalLink, FileText, Globe, ImagePlus, KeyRound, Link2, Loader2, PenLine, QrCode, Search,
  Sparkles, Star, Upload, X,
} from 'lucide-react'
import { Button, Dialog, Field, Notice, inputCls } from '../console/parts'
import { archetypeLook, rememberTeamLooks } from '../layout/archetypeLook'
import { SETUP_ACCEPT, SETUP_EXTS, extOf, fmtBytes } from '../layout/agentSetup'
import { featured } from '../store/storeFeatured'
import { AGENT_EMOJIS } from '../agents/AgentPicture'
import { CopyButton } from '../publicAgents/bits'
import { QrDialog } from '../publicAgents/QrCode'
import { slugProblem } from '../publicAgents/address'
import { listArchetypes } from '../../services/archetypes'
import { setAgentModel, spawnArchetypeProcess } from '../../services/docker'
import { getByok } from '../../services/byok'
import { rememberAvatarImage, squareDataUrl, uploadAvatarImage } from '../../services/agentAvatars'
import { needsTerms, pageUrl, setPublicAgent } from '../../services/publicAgents'
import { draftStudioAgent, getStudio, noteStudioStep, type Studio } from '../../services/studio'
import { CreatorTermsDialog } from './CreatorTermsDialog'
import { LLM_PROVIDERS, type Archetype } from '../../services/tierConfig'
import { useAgentAvatarStore, type AgentAvatar } from '../../stores/agentAvatarStore'
import { useNotificationStore } from '../../stores/notificationStore'
import { useProcessStore } from '../../stores/processStore'

// ── Studio: New public agent (creators mode, plan §5.4) ──────────────
//
// Five steps from nothing to a live page: a template (the store's Featured
// row, then every archetype the creator may use), the page (the agent's name,
// picture, welcome and starter prompts), the model (the deck's tiers this
// creator's keys reach), its documents (optional: what it works from — read
// once it is made, in the kiosk's Way of working, AgentSetupDialog, which
// Studio opens on them; reading spends the training allowance) and Publish
// (the address and who can come in). It
// makes a process agent — through the spawn route, so the deck's limits on
// agents hold — gives it the picture, publishes its page and ends on the
// link, its QR code and "Open your page". A page that can't go public (the
// plan's pages are all in use) leaves the agent made and private; a publish
// that fails is tried again without making a second agent.
//
// Describe it, beside the templates: the creator says what it is for and adds
// their documents; the deck drafts the name, welcome, starter prompts, model
// and closest template (studio_draft.py, on the training allowance) and the
// steps open filled in. Their words go to its Way of working with the
// documents. On the Model step it may instead get a model and API key of its
// own (any provider and endpoint, as the kiosk's Settings): set on it once it
// is made, through the same route, and it restarts to read them.

type Step = 'template' | 'describe' | 'page' | 'model' | 'documents' | 'publish' | 'done'

const STEPS: { id: Exclude<Step, 'done'>; label: string }[] = [
  { id: 'template', label: 'Template' },
  { id: 'page', label: 'Page' },
  { id: 'model', label: 'Model' },
  { id: 'documents', label: 'Documents' },
  { id: 'publish', label: 'Publish' },
]

const MAX_STARTERS = 4
const MAX_DESCRIPTION = 8000
// The kiosk's providers that take an API key (not the sign-in or in-browser ones).
const KEY_PROVIDERS = LLM_PROVIDERS.filter((p) => !['antigravity-cli', 'litert', 'browser'].includes(p.value))
const NO_KEY_PROVIDERS = new Set(['ollama'])
// Way of working's: up to this many documents (Studio's cap on a knowledge build), of up to this size each.
const MAX_DOCS = 100
const MAX_DOC_BYTES = 25 * 1024 * 1024
const fmtTokens = (n: number) => (n >= 1_000_000 ? `${(n / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`
  : n >= 1_000 ? `${Math.round(n / 1_000)}k` : String(n))

/** Mirrors the backend `_slug`: a process agent's name is its directory. */
function agentSlug(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9-]/g, '-').replace(/^-+|-+$/g, '') || 'cc-agent'
}

function uniqueName(base: string, taken: Set<string>): string {
  if (!taken.has(agentSlug(base))) return base
  for (let n = 2; ; n++) {
    const candidate = `${base} ${n}`
    if (!taken.has(agentSlug(candidate))) return candidate
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

/** What the agent was made as, kept so a failed publish is only tried again. */
interface Made { slug: string; ref: string; name: string }

export interface NewAgentResult {
  ref: string; slug: string; name: string; public: boolean
  /** Documents for it to read: Studio opens its Way of working on them. */
  files: File[]
  /** What its creator said it is for (Describe it): read with them. */
  instructions?: string
}

export function NewPublicAgentDialog({ studio, onClose, onDone }: {
  studio: Studio
  onClose: () => void
  /** The agent was made (public or not): Studio picks it. */
  onDone: (result: NewAgentResult) => void
}) {
  const [step, setStep] = useState<Step>('template')
  const [archetypes, setArchetypes] = useState<Archetype[] | null>(null)
  const [loadErr, setLoadErr] = useState('')
  const [query, setQuery] = useState('')
  const [pick, setPick] = useState<Archetype | null>(null)

  const [name, setName] = useState('')
  const [picture, setPicture] = useState<AgentAvatar | null>(null)
  const [preview, setPreview] = useState('')  // an uploaded picture, as shown here
  const [uploading, setUploading] = useState(false)
  // null: the default, which follows the name until the creator writes their own.
  const [welcomeText, setWelcome] = useState<string | null>(null)
  const [starters, setStarters] = useState<string[]>(['', '', '', ''])
  const fileRef = useRef<HTMLInputElement>(null)

  const [tier, setTier] = useState('')
  // A model and key of its own instead of the creator's tiers (optional).
  const [ownModel, setOwnModel] = useState(false)
  const [own, setOwn] = useState({ provider: 'anthropic', model: '', apiKey: '', baseUrl: '' })
  // Does the deck let an agent on its own key off the creator's allowances (byok.allowed)?
  const [ownKeysFree, setOwnKeysFree] = useState(false)

  // Describe it: what the creator says it is for, and whether the steps were drafted from it.
  const [describe, setDescribe] = useState('')
  const [drafting, setDrafting] = useState(false)
  const [drafted, setDrafted] = useState(false)

  // What it works from, read once it is made (optional).
  const [files, setFiles] = useState<File[]>([])
  const [filesNote, setFilesNote] = useState('')
  const docsRef = useRef<HTMLInputElement>(null)

  const [slug, setSlug] = useState('')
  const [open, setOpen] = useState<'link' | 'code'>('link')

  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const [made, setMade] = useState<Made | null>(null)
  const [result, setResult] = useState<{ path: string; ref: string; slug: string } | null>(null)
  const [qr, setQr] = useState(false)
  // The deck's terms wait to be accepted before the page goes public (C7).
  const [terms, setTerms] = useState(false)
  const termsOk = useRef(false)

  // The creators' funnel (C8): they started a new public agent.
  useEffect(() => { noteStudioStep('started_agent') }, [])

  useEffect(() => {
    let live = true
    getByok().then((b) => { if (live) setOwnKeysFree(!!b.allowed) }).catch(() => undefined)
    return () => { live = false }
  }, [])

  useEffect(() => {
    let live = true
    listArchetypes(undefined, true)
      .then((registry) => {
        if (!live) return
        rememberTeamLooks(registry)
        setArchetypes(registry.archetypes || [])
      })
      .catch((e) => { if (live) setLoadErr(e instanceof Error ? e.message : String(e)) })
    return () => { live = false }
  }, [])

  const taken = useMemo(() => new Set(studio.agents.map((a) => a.slug).filter(Boolean)), [studio.agents])
  const top = useMemo(() => (archetypes ? featured(archetypes) : []), [archetypes])
  const listed = useMemo(() => {
    if (!archetypes) return []
    const q = query.trim().toLowerCase()
    const rest = q ? archetypes : archetypes.filter((a) => !top.includes(a))
    if (!q) return rest
    return rest.filter((a) => [a.role, a.id, a.family, a.description, ...(a.keywords || [])]
      .some((t) => (t || '').toLowerCase().includes(q)))
  }, [archetypes, query, top])

  // The plan's pages: may this creator put one more up?
  const pub = studio.publishing
  const atCap = pub.cap !== null && pub.live >= pub.cap
  const mayPublish = pub.may && !pub.suspended && !atCap
  const tiers = studio.tiers

  const tierFor = (wanted: string, a: Archetype) => {
    const ids = tiers.map((t) => t.id)
    return ids.includes(wanted) ? wanted : ids.includes(a.tier) ? a.tier : ids.includes('balanced') ? 'balanced' : ids[0] || ''
  }

  const choose = (a: Archetype) => {
    setPick(a)
    // Another template for a drafted agent keeps what was drafted.
    if (!drafted) {
      setName(uniqueName(a.role || a.id, taken))
      setWelcome(null)
      setStarters(['What can you help me with?', '', '', ''])
      setTier(tierFor('', a))
    }
    setStep('page')
  }

  // Describe it: one model call drafts the steps, which open filled in.
  const runDraft = async () => {
    if (drafting || !describe.trim() || !archetypes?.length) return
    setDrafting(true)
    setErr('')
    try {
      const d = await draftStudioAgent(describe.trim(), files)
      const a = archetypes.find((x) => x.id === d.template) || top[0] || archetypes[0]
      setPick(a)
      setName(uniqueName(d.name || a.role || a.id, taken))
      setWelcome(d.welcome || null)
      const drafts = d.starters.map((x) => x.trim()).filter(Boolean).slice(0, MAX_STARTERS)
      setStarters([...(drafts.length ? drafts : ['What can you help me with?']), '', '', ''].slice(0, MAX_STARTERS))
      setTier(tierFor(d.tier, a))
      setDrafted(true)
      setStep('page')
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setDrafting(false)
    }
  }

  const upload = async (file: File | undefined) => {
    if (!file || uploading) return
    setUploading(true)
    setErr('')
    try {
      const dataUrl = await squareDataUrl(file)
      const id = await uploadAvatarImage(dataUrl)
      rememberAvatarImage(id, dataUrl)
      setPicture({ image: id })
      setPreview(dataUrl)
    } catch (e) {
      setErr(`Couldn't use that picture: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const addDocs = (list: FileList | null) => {
    const incoming = Array.from(list ?? [])
    const unreadable = incoming.filter((f) => !SETUP_EXTS.has(extOf(f.name)))
    const tooBig = incoming.filter((f) => SETUP_EXTS.has(extOf(f.name)) && f.size > MAX_DOC_BYTES)
    const seen = new Set(files.map((f) => `${f.name}:${f.size}`))
    const fresh = incoming.filter((f) => SETUP_EXTS.has(extOf(f.name)) && f.size <= MAX_DOC_BYTES && !seen.has(`${f.name}:${f.size}`))
    const room = MAX_DOCS - files.length
    setFilesNote([
      unreadable.length ? `Left out ${unreadable.map((f) => f.name).join(', ')}: not a document it can read.` : '',
      tooBig.length ? `Left out ${tooBig.length} over 25 MB.` : '',
      fresh.length > room ? `Up to ${MAX_DOCS} documents.` : '',
    ].filter(Boolean).join(' '))
    if (fresh.length && room > 0) setFiles((prev) => [...prev, ...fresh.slice(0, room)])
    if (docsRef.current) docsRef.current.value = ''
  }
  const training = studio.usage.training
  const trainingSpent = !!training?.blocked
  const ownProvider = own.provider.trim()
  const ownOk = !ownModel || (!!ownProvider && !!own.model.trim() && (NO_KEY_PROVIDERS.has(ownProvider) || !!own.apiKey.trim()))

  const welcome = welcomeText ?? `Hi! I'm ${name.trim() || 'here'}. How can I help you today?`
  // Describe it's words: read into its way of working with its documents.
  const instructions = drafted ? describe.trim() : ''
  const toRead = files.length > 0 || !!instructions
  const slugErr = slug ? slugProblem(slug) : ''
  const pageOk = !!name.trim() && welcome.length <= 2000

  // Make the agent (once), then publish its page.
  const finish = async (publish: boolean) => {
    if (!pick || busy) return
    if (publish && !termsOk.current && studio.publishing.terms?.needed) {
      setTerms(true)  // read and accept them first; publishing follows
      return
    }
    setErr('')
    let agent = made
    try {
      if (!agent) {
        setBusy('Making your agent…')
        const selector = tier ? `${pick.id}@${tier}` : pick.id
        let finalName = name.trim()
        let res
        try {
          res = await spawnArchetypeProcess(selector, finalName, pick.description)
        } catch (e) {
          // Taken by an agent this creator can't see: once more with a suffix.
          const msg = e instanceof Error ? e.message : String(e)
          if (!/already (exists|running)/i.test(msg)) throw e
          finalName = `${finalName} ${Math.random().toString(36).slice(2, 6)}`
          res = await spawnArchetypeProcess(selector, finalName, pick.description)
        }
        if (!res.ok) throw new Error(res.message)
        const madeSlug = res.slug || agentSlug(finalName)
        const procs = useProcessStore.getState()
        const stored = res.fleet_instructions || pick.fleet_instructions
        if (stored) procs.setFleetInstructions(madeSlug, stored)
        void procs.fetchProcesses()
        if (picture) useAgentAvatarStore.getState().setAvatar(`proc-${madeSlug}`, picture)
        // Its id for the page: Studio's list has it once the deck does.
        let ref = ''
        for (let i = 0; i < 6 && !ref; i++) {
          if (i) await sleep(700)
          ref = (await getStudio()).agents.find((a) => a.slug === madeSlug)?.ref || ''
        }
        if (!ref) throw new Error('The agent was made, but the deck hasn’t listed it yet. Close this and find it in your list.')
        agent = { slug: madeSlug, ref, name: finalName }
        setMade(agent)
        if (ownModel && ownOk) await giveOwnModel(madeSlug, finalName)
      }
      if (!publish) {
        onDone({ ref: agent.ref, slug: agent.slug, name: agent.name, public: false, files, instructions })
        return
      }
      setBusy('Publishing its page…')
      const st = await setPublicAgent(agent.ref, {
        on: true,
        ...(slug ? { slug } : {}),
        settings: { title: agent.name, welcome: welcome.trim(), starters: starters.map((s) => s.trim()).filter(Boolean) },
        auto_codes: { on: open === 'link' },
      })
      if (!st.public) throw new Error('The page didn’t go public. Try again.')
      setResult({ path: st.public.path, ref: agent.ref, slug: agent.slug })
      setStep('done')
    } catch (e) {
      if (needsTerms(e)) setTerms(true)  // the agent is made; accepting publishes it
      else setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy('')
    }
  }

  // Its own model and key, through the kiosk Settings' route (which marks it as on its own key);
  // read at start-up, so it restarts. Not setting it leaves the agent made, on the tier.
  const giveOwnModel = async (madeSlug: string, madeName: string) => {
    setBusy('Giving it its own model…')
    const provider = ownProvider
    const model = own.model.trim()
    try {
      await setAgentModel('process', madeSlug, {
        provider, model, base_url: own.baseUrl.trim(), ...(own.apiKey.trim() ? { api_key: own.apiKey.trim() } : {}),
      })
      const procs = useProcessStore.getState()
      procs.setModelOverride(madeSlug, provider, model)
      await procs.restartProcess(madeSlug)
      setOwn((o) => ({ ...o, apiKey: '' }))
    } catch (e) {
      const why = e instanceof Error ? e.message : String(e)
      const tierLabel = tiers.find((t) => t.id === tier)?.label
      useNotificationStore.getState().add('error', 'Its own model wasn’t set',
        `${madeName} is made${tierLabel ? ` on ${tierLabel}` : ''}: ${why}. Set it from its ⋯ → Model & key.`)
    }
  }

  const close = () => {
    if (busy) return
    // An agent made here is in the list either way: Studio picks it.
    if (result) onDone({ ref: result.ref, slug: result.slug, name: made?.name || name, public: true, files, instructions })
    else if (made) onDone({ ref: made.ref, slug: made.slug, name: made.name, public: false, files, instructions })
    else onClose()
  }

  // Describe it is the Template step's other way in.
  const at = STEPS.findIndex((s) => s.id === (step === 'describe' ? 'template' : step))
  const back = () => {
    setErr('')
    if (step === 'describe') setStep('template')
    else if (step === 'page' && drafted) setStep('describe')
    else setStep(STEPS[Math.max(0, at - 1)].id)
  }

  // The template step needs none: a card picks and moves on.
  const footer = step === 'template' ? undefined : step === 'done' ? (
    <Button variant="primary" onClick={close} icon={toRead ? FileText : undefined}>
      {files.length ? 'Next: its documents' : instructions ? 'Next: its way of working' : 'Done'}
    </Button>
  ) : (
    <>
      {(at > 0 || step === 'describe') && !made && (
        <Button variant="ghost" icon={ArrowLeft} onClick={back} disabled={!!busy || drafting}>Back</Button>
      )}
      <span className="flex-1" />
      {step === 'describe' && (
        <Button variant="primary" icon={Sparkles} busy={drafting} onClick={() => void runDraft()} data-testid="draft-it"
          disabled={!describe.trim() || !archetypes?.length || trainingSpent}>
          Draft it
        </Button>
      )}
      {step === 'page' && <Button variant="primary" onClick={() => setStep('model')} disabled={!pageOk}>Next<ArrowRight className="h-4 w-4" /></Button>}
      {step === 'model' && <Button variant="primary" onClick={() => setStep('documents')} disabled={!ownOk}>Next<ArrowRight className="h-4 w-4" /></Button>}
      {step === 'documents' && (
        <Button variant={files.length ? 'primary' : 'ghost'} onClick={() => setStep('publish')} data-testid="documents-next">
          {files.length ? 'Next' : 'Skip for now'}<ArrowRight className="h-4 w-4" />
        </Button>
      )}
      {step === 'publish' && (
        mayPublish ? (
          <>
            {made && <Button variant="ghost" onClick={() => void finish(false)} disabled={!!busy}>Keep it private</Button>}
            <Button variant="primary" icon={Globe} busy={!!busy} disabled={!!slugErr} onClick={() => void finish(true)}>
              {made ? 'Try again' : 'Publish'}
            </Button>
          </>
        ) : (
          <Button variant="primary" busy={!!busy} onClick={() => void finish(false)}>Make the agent</Button>
        )
      )}
    </>
  )

  // What it works from: the Documents step's, and Describe it's.
  const docsPicker = (
    <>
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); addDocs(e.dataTransfer.files) }}
        className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-zinc-700 px-4 py-6 text-center">
        <Upload className="h-5 w-5 text-zinc-500" />
        <p className="text-sm text-zinc-300">Drop them here, or</p>
        <Button icon={FileText} onClick={() => docsRef.current?.click()} disabled={files.length >= MAX_DOCS}>Choose documents</Button>
        <p className="text-[11px] text-zinc-500">PDF, Word, Excel, PowerPoint, text, Markdown, CSV, HTML · up to 25 MB each · up to {MAX_DOCS}</p>
        <input ref={docsRef} type="file" multiple accept={SETUP_ACCEPT} className="hidden" aria-label="Choose documents"
          onChange={(e) => addDocs(e.target.files)} />
      </div>
      {filesNote && <Notice tone="amber">{filesNote}</Notice>}
      {files.length > 0 && (
        <ul className="space-y-1" aria-label="Documents to read">
          {files.map((f) => (
            <li key={`${f.name}:${f.size}`} className="flex items-center gap-2.5 rounded-lg border border-zinc-800 px-3 py-2">
              <FileText className="h-4 w-4 shrink-0 text-zinc-500" />
              <span className="min-w-0 flex-1 truncate text-sm text-zinc-200">{f.name}</span>
              <span className="shrink-0 text-[11px] tabular-nums text-zinc-500">{fmtBytes(f.size)}</span>
              <button type="button" aria-label={`Leave out ${f.name}`} title="Leave it out"
                onClick={() => setFiles((prev) => prev.filter((x) => x !== f))}
                className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
                <X className="h-3.5 w-3.5" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </>
  )

  return (
    <>
      <Dialog title={step === 'done' ? 'Your page is live' : 'New public agent'} icon={step === 'done' ? Check : Sparkles}
        onClose={close} footer={footer} wide keepOpen={!!busy || drafting} closable={!busy && !drafting}>
        {step !== 'done' && (
          <ol aria-label="Steps" className="mb-5 flex items-center gap-2 text-xs">
            {STEPS.map((s, i) => (
              <li key={s.id} className="flex min-w-0 flex-1 items-center gap-2" aria-current={i === at ? 'step' : undefined}>
                <span className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold ${
                  i < at ? 'bg-violet-600 text-white' : i === at ? 'bg-violet-500/15 text-violet-700 ring-1 ring-violet-500/40 dark:text-violet-300' : 'bg-zinc-800 text-zinc-500'}`}>
                  {i < at ? <Check className="h-3.5 w-3.5" /> : i + 1}
                </span>
                <span className={`truncate ${i === at ? 'font-medium text-zinc-100' : 'text-zinc-500'}`}>{s.label}</span>
                {i < STEPS.length - 1 && <span className="hidden h-px flex-1 bg-zinc-800 sm:block" aria-hidden="true" />}
              </li>
            ))}
          </ol>
        )}

        {step === 'template' && (
          <div className="space-y-5">
            <p className="text-sm text-zinc-400">Describe it, or start from a template: a template brings the tools and the way of working. You give it a name, a welcome, a model and the documents it works from next.</p>
            {loadErr && <Notice tone="red">{loadErr}</Notice>}
            {archetypes && !query && (
              <button type="button" onClick={() => { setErr(''); setStep('describe') }} data-testid="describe-it"
                className="group flex w-full items-start gap-3 rounded-2xl border border-violet-500/25 bg-gradient-to-br from-violet-500/[0.10] via-transparent to-sky-500/[0.05] p-4 text-left transition-colors hover:border-violet-500/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-500/40">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-violet-500/15 text-violet-600 ring-1 ring-violet-500/30 dark:text-violet-300">
                  <PenLine className="h-4 w-4" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block text-sm font-semibold text-zinc-100">Describe it</span>
                  <span className="mt-0.5 block text-xs leading-relaxed text-zinc-500">
                    Say what it’s for and add your documents. Its name, welcome, starter prompts, model and template are drafted for you to check.
                  </span>
                </span>
                <ArrowRight className="mt-2 h-4 w-4 shrink-0 text-violet-600 transition-transform group-hover:translate-x-0.5 dark:text-violet-400" />
              </button>
            )}
            {!archetypes && !loadErr && <div className="flex justify-center py-10"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>}
            {archetypes && !query && (
              <section>
                <h3 className="mb-2 flex items-center gap-1.5 text-xs font-medium text-zinc-400"><Star className="h-3.5 w-3.5" />Featured</h3>
                <div className="grid gap-2 sm:grid-cols-2">
                  {top.map((a) => <TemplateCard key={a.id} a={a} big onPick={choose} />)}
                </div>
              </section>
            )}
            {archetypes && (
              <section>
                <div className="relative mb-2">
                  <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
                  <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search every template"
                    aria-label="Search templates" className={`${inputCls} pl-9`} />
                </div>
                <div className="space-y-1">
                  {listed.map((a) => <TemplateCard key={a.id} a={a} onPick={choose} />)}
                  {listed.length === 0 && <p className="py-6 text-center text-sm text-zinc-500">No template matches “{query}”.</p>}
                </div>
              </section>
            )}
          </div>
        )}

        {step === 'describe' && (
          <div className="space-y-4" data-testid="describe-step">
            <p className="text-sm text-zinc-400">
              In your own words: who will talk to it, what it should help them with, and what it must never do. Its name, welcome,
              starter prompts and model are drafted from what you say and the documents you add; once it’s made, it reads both into
              its way of working, and you check what it took before it’s taught.
            </p>
            <Field label="What it’s for">
              <textarea value={describe} onChange={(e) => setDescribe(e.target.value)} rows={6} maxLength={MAX_DESCRIPTION} autoFocus
                aria-label="What it’s for" disabled={drafting}
                placeholder="Answers our customers’ questions about orders, delivery and returns, in English and German. Friendly and short. Never promises a delivery date; anything about a refund comes to us."
                className={`${inputCls} resize-y`} />
            </Field>
            {docsPicker}
            {trainingSpent ? (
              <Notice tone="amber">Your training allowance is used up for today, so it can’t be drafted now. Pick a template instead, or come back tomorrow.</Notice>
            ) : training && !training.exempt && !training.byok && training.tokens.limit > 0 ? (
              <p className="text-xs leading-relaxed text-zinc-500" data-testid="draft-training-note">
                Drafting it, and reading your words and documents once it’s made, spend from your training allowance:{' '}
                {fmtTokens(Math.max(0, training.tokens.limit - training.tokens.used))} tokens left today.
              </p>
            ) : null}
            {drafting && <p role="status" className="flex items-center gap-2 text-sm text-zinc-400"><Loader2 className="h-4 w-4 animate-spin" />Drafting it…</p>}
            {err && <Notice tone="red">{err}</Notice>}
          </div>
        )}

        {step === 'page' && pick && (
          <div className="space-y-5">
            {drafted && (
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-xl border border-violet-500/25 bg-violet-500/[0.06] px-3 py-2 text-xs text-zinc-400" data-testid="drafted-note">
                <Sparkles className="h-3.5 w-3.5 shrink-0 text-violet-600 dark:text-violet-400" />
                <span className="min-w-0 flex-1">
                  Drafted from what you said, on the <span className="font-medium text-zinc-200">{pick.role || pick.id}</span> template. Change anything.
                </span>
                <button type="button" onClick={() => setStep('template')} className="shrink-0 font-medium text-violet-700 hover:underline dark:text-violet-300">
                  Another template
                </button>
              </div>
            )}
            <Field label="Name" hint="Its name on your list and the title of its page.">
              <input value={name} onChange={(e) => setName(e.target.value)} maxLength={80} className={inputCls} autoFocus />
            </Field>
            <div>
              <span className="mb-1.5 block text-xs font-medium text-zinc-400">Picture</span>
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-xl bg-zinc-800 text-xl" aria-hidden="true">
                  {picture && 'emoji' in picture ? picture.emoji : preview ? <img src={preview} alt="" className="h-full w-full object-cover" /> : name.trim().slice(0, 1).toUpperCase()}
                </span>
                {AGENT_EMOJIS.slice(0, 16).map((e) => {
                  const on = !!picture && 'emoji' in picture && picture.emoji === e.emoji
                  return (
                    <button key={e.emoji} type="button" onClick={() => { setPicture({ emoji: e.emoji }); setPreview('') }}
                      aria-label={e.label} aria-pressed={on} title={e.label}
                      className={`flex h-9 w-9 items-center justify-center rounded-lg border text-lg transition-colors ${on
                        ? 'border-violet-500 bg-violet-500/10' : 'border-zinc-800 hover:border-zinc-600 hover:bg-zinc-800'}`}>
                      {e.emoji}
                    </button>
                  )
                })}
                <button type="button" onClick={() => fileRef.current?.click()} disabled={uploading}
                  className="flex h-9 items-center gap-1.5 rounded-lg border border-zinc-800 px-2.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 hover:bg-zinc-800 disabled:opacity-60">
                  {uploading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ImagePlus className="h-3.5 w-3.5" />}Upload
                </button>
                <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => void upload(e.target.files?.[0])} />
              </div>
            </div>
            <Field label="Welcome" hint="What visitors read before they ask anything.">
              <textarea value={welcome} onChange={(e) => setWelcome(e.target.value)} rows={3} maxLength={2000} className={`${inputCls} resize-y`} />
            </Field>
            <Field label="Starter prompts" hint="Up to four questions visitors can tap to begin. Empty ones are left out.">
              <div className="space-y-1.5">
                {starters.slice(0, MAX_STARTERS).map((s, i) => (
                  <input key={i} value={s} maxLength={160} aria-label={`Starter ${i + 1}`}
                    placeholder={i === 0 ? 'What can you help me with?' : 'Another question'}
                    onChange={(e) => setStarters((list) => list.map((x, j) => (j === i ? e.target.value : x)))}
                    className={inputCls} />
                ))}
              </div>
            </Field>
            {err && <Notice tone="red">{err}</Notice>}
          </div>
        )}

        {step === 'model' && (
          <div className="space-y-4">
            <p className="text-sm text-zinc-400">The model it thinks with. You can change it later.</p>
            {tiers.length === 0 ? (
              <Notice tone="amber">
                No models are set up for your account yet, so it starts on the one its template asks for. Add your own
                keys from the menu (<KeyRound className="inline h-3.5 w-3.5" /> Your keys), or ask an admin.
              </Notice>
            ) : (
              <div role="radiogroup" aria-label="Model" className="space-y-1.5">
                {tiers.map((t) => {
                  const on = tier === t.id
                  return (
                    <button key={t.id} type="button" role="radio" aria-checked={on} onClick={() => setTier(t.id)}
                      className={`flex w-full items-start gap-3 rounded-xl border px-4 py-3 text-left transition-colors ${on
                        ? 'border-violet-500/60 bg-violet-500/[0.07]' : 'border-zinc-800 hover:border-zinc-700 hover:bg-zinc-900'}`}>
                      <span className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${on ? 'border-violet-500 bg-violet-500' : 'border-zinc-600'}`}>
                        {on && <span className="h-1.5 w-1.5 rounded-full bg-white" />}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="flex flex-wrap items-baseline gap-x-2">
                          <span className="text-sm font-medium text-zinc-100">{t.label}</span>
                          {pick?.tier === t.id && <span className="text-[11px] text-violet-600 dark:text-violet-400">its template’s pick</span>}
                        </span>
                        {t.use && <span className="mt-0.5 block text-xs text-zinc-500">{t.use}</span>}
                        <span className="mt-1 block truncate font-mono text-[11px] text-zinc-500">{t.model}</span>
                      </span>
                    </button>
                  )
                })}
              </div>
            )}
            <div className={`rounded-xl border transition-colors ${ownModel ? 'border-violet-500/60' : 'border-zinc-800'}`}>
              <button type="button" role="switch" aria-checked={ownModel} onClick={() => setOwnModel((v) => !v)} data-testid="own-model"
                className="flex w-full items-start gap-3 rounded-xl px-4 py-3 text-left hover:bg-zinc-900">
                <KeyRound className={`mt-0.5 h-4 w-4 shrink-0 ${ownModel ? 'text-violet-600 dark:text-violet-400' : 'text-zinc-500'}`} />
                <span className="min-w-0 flex-1">
                  <span className="block text-sm font-medium text-zinc-100">Its own model and key</span>
                  <span className="mt-0.5 block text-xs leading-relaxed text-zinc-500">
                    Instead of one of the above: any provider and endpoint, on an API key of yours — the provider bills you for it.
                    {ownKeysFree && ' Its visitors, chats and training then don’t count against your plan’s allowances.'}
                  </span>
                </span>
                <span aria-hidden="true" className={`mt-0.5 flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 transition-colors ${ownModel ? 'justify-end bg-violet-600' : 'justify-start bg-zinc-700'}`}>
                  <span className="h-4 w-4 rounded-full bg-white shadow" />
                </span>
              </button>
              {ownModel && (
                <div className="grid gap-3 border-t border-zinc-800 px-4 py-3 sm:grid-cols-2" data-testid="own-model-fields">
                  <Field label="Provider">
                    <select value={own.provider} onChange={(e) => setOwn((o) => ({ ...o, provider: e.target.value }))} aria-label="Provider"
                      className={inputCls}>
                      {KEY_PROVIDERS.map((p) => <option key={p.value} value={p.value}>{p.label}</option>)}
                    </select>
                  </Field>
                  <Field label="Model" hint="Its name, as the provider writes it.">
                    <input value={own.model} onChange={(e) => setOwn((o) => ({ ...o, model: e.target.value }))} aria-label="Model name"
                      maxLength={200} spellCheck={false} className={`${inputCls} font-mono`} />
                  </Field>
                  <Field label="API key" hint={NO_KEY_PROVIDERS.has(ownProvider) ? 'If its server asks for one.' : 'Kept sealed on the deck; never shown again.'}>
                    <input type="password" value={own.apiKey} onChange={(e) => setOwn((o) => ({ ...o, apiKey: e.target.value }))} aria-label="API key"
                      autoComplete="off" spellCheck={false} className={`${inputCls} font-mono`} />
                  </Field>
                  <Field label="Endpoint" hint="Optional: leave it empty for the provider’s own.">
                    <input value={own.baseUrl} onChange={(e) => setOwn((o) => ({ ...o, baseUrl: e.target.value }))} aria-label="Endpoint"
                      placeholder={ownProvider === 'ollama' ? 'http://127.0.0.1:11434' : 'https://…'} maxLength={500} spellCheck={false}
                      className={`${inputCls} font-mono`} />
                  </Field>
                  <p className="text-[11px] leading-relaxed text-zinc-500 sm:col-span-2">
                    It’s made on the model above, then switched to this one and restarted. Change it later from its ⋯ → Model &amp; key.
                  </p>
                </div>
              )}
            </div>
          </div>
        )}

        {step === 'documents' && (
          <div className="space-y-4" data-testid="documents-step">
            <p className="text-sm text-zinc-400">
              The documents it works from — policies, price lists, FAQs, procedures. Once it’s made, it reads them for the rules and
              facts to keep, and you check what it took before it’s taught. It keeps them whole, to search when visitors ask.
              Optional: you can give it documents later, from its Training.
            </p>
            {docsPicker}
            {training && !training.exempt && !training.byok && training.tokens.limit > 0 && (
              <p className="text-xs leading-relaxed text-zinc-500" data-testid="training-note">
                Reading them spends from your training allowance, not your own: {training.blocked
                  ? 'it’s used up for today, so they’re kept to read tomorrow — or keep them as knowledge only.'
                  : `${fmtTokens(Math.max(0, training.tokens.limit - training.tokens.used))} tokens left today.`}
              </p>
            )}
          </div>
        )}

        {step === 'publish' && pick && (
          <div className="space-y-5">
            <div className="flex items-center gap-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-3">
              <span className="flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-xl bg-zinc-800 text-xl" aria-hidden="true">
                {picture && 'emoji' in picture ? picture.emoji : preview ? <img src={preview} alt="" className="h-full w-full object-cover" /> : name.trim().slice(0, 1).toUpperCase()}
              </span>
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold text-zinc-100">{made?.name || name.trim()}</div>
                <div className="truncate text-xs text-zinc-500">
                  {pick.role || pick.id}{ownModel && ownOk ? ` · ${own.model.trim()}` : tier ? ` · ${tiers.find((t) => t.id === tier)?.label || tier}` : ''}
                  {files.length ? ` · ${files.length} ${files.length === 1 ? 'document' : 'documents'} to read` : ''}
                </div>
              </div>
              {made && <span className="ml-auto inline-flex items-center gap-1 text-xs text-emerald-700 dark:text-emerald-400"><Check className="h-3.5 w-3.5" />Made</span>}
            </div>

            {!mayPublish ? (
              <Notice tone="amber">
                {pub.suspended
                  ? `You can’t publish pages for now: ${pub.suspended.reason}`
                  : !pub.may
                    ? 'You can’t publish pages on this deck.'
                    : `Your plan has ${pub.cap} public ${pub.cap === 1 ? 'page' : 'pages'} and ${pub.cap === 1 ? 'it is' : 'all are'} in use. Make one private to publish this one; the agent is made private for now.`}
              </Notice>
            ) : (
              <>
                <Field label="Address" hint={slugErr || 'Leave it empty for one made from its name.'}>
                  <div className={`flex items-center overflow-hidden ${inputCls} !p-0`}>
                    <span className="shrink-0 select-none border-r border-zinc-800 bg-zinc-900/60 px-3 py-2 font-mono text-xs text-zinc-500">
                      {window.location.host}/a/
                    </span>
                    <input value={slug} onChange={(e) => setSlug(e.target.value.toLowerCase().replace(/\s+/g, '-'))}
                      placeholder={agentSlug(name.trim())} aria-label="Address" maxLength={48}
                      className="min-w-0 flex-1 bg-transparent px-3 py-2 font-mono text-sm text-zinc-100 outline-none placeholder:text-zinc-600" />
                  </div>
                </Field>
                <div>
                  <span className="mb-1.5 block text-xs font-medium text-zinc-400">Who can come in</span>
                  <div role="radiogroup" aria-label="Who can come in" className="grid gap-2 sm:grid-cols-2">
                    {([
                      { value: 'link', icon: Link2, label: 'Anyone with the link', hint: 'Each new visitor gets a code of their own from the page.' },
                      { value: 'code', icon: KeyRound, label: 'Only people with a code', hint: 'You make the codes and hand them out.' },
                    ] as const).map((o) => {
                      const on = open === o.value
                      return (
                        <button key={o.value} type="button" role="radio" aria-checked={on} onClick={() => setOpen(o.value)}
                          className={`flex items-start gap-2.5 rounded-xl border px-3.5 py-3 text-left transition-colors ${on
                            ? 'border-violet-500/60 bg-violet-500/[0.07]' : 'border-zinc-800 hover:border-zinc-700 hover:bg-zinc-900'}`}>
                          <o.icon className={`mt-0.5 h-4 w-4 shrink-0 ${on ? 'text-violet-600 dark:text-violet-400' : 'text-zinc-500'}`} />
                          <span>
                            <span className="block text-sm font-medium text-zinc-100">{o.label}</span>
                            <span className="mt-0.5 block text-xs text-zinc-500">{o.hint}</span>
                          </span>
                        </button>
                      )
                    })}
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-zinc-500">
                  Visitors are told on the page that you can see their conversations. Their use counts against your plan’s visitor allowance.
                </p>
              </>
            )}
            {busy && <p role="status" className="flex items-center gap-2 text-sm text-zinc-400"><Loader2 className="h-4 w-4 animate-spin" />{busy}</p>}
            {err && <Notice tone="red">{err}{made ? ' Your agent is made: try again, or keep it private for now.' : ''}</Notice>}
          </div>
        )}

        {step === 'done' && result && (
          <div className="space-y-5 text-center">
            <span className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-emerald-500/10 text-emerald-600 dark:text-emerald-400">
              <Check className="h-7 w-7" />
            </span>
            <div>
              <p className="text-base font-semibold text-zinc-100">{made?.name} has a page of its own</p>
              <p className="mt-1 text-sm text-zinc-500">
                {open === 'link' ? 'Share the link: anyone who opens it can start chatting.' : 'Make codes for your visitors in its Visitors section, then share the link.'}
              </p>
              {toRead && (
                <p className="mt-2 text-sm text-zinc-400" data-testid="documents-next-note">
                  Next, it reads {files.length ? `your ${files.length === 1 ? 'document' : `${files.length} documents`}${instructions ? ' and what you said' : ''}` : 'what you said it’s for'}:
                  you check what it took before it’s taught.
                </p>
              )}
            </div>
            <div className="mx-auto flex max-w-md items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-900/60 py-1 pl-3 pr-1 text-left">
              <span className="min-w-0 flex-1 truncate font-mono text-xs text-zinc-300" data-testid="page-link">{pageUrl(result.path).replace(/^https?:\/\//, '')}</span>
              <CopyButton text={pageUrl(result.path)} compact label="Copy the link" />
              <button type="button" onClick={() => setQr(true)} aria-label="QR code" title="QR code"
                className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
                <QrCode className="h-4 w-4" />
              </button>
            </div>
            <a href={pageUrl(result.path)} target="_blank" rel="noreferrer"
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-violet-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-violet-500">
              <ExternalLink className="h-4 w-4" />Open the page
            </a>
            {studio.page?.handle && (
              // Listed by default: it's on the creator's own page too (C5).
              <p className="text-xs text-zinc-500" data-testid="on-creator-page">
                It’s on your page too:{' '}
                <a href={studio.page.path} target="_blank" rel="noreferrer" className="font-mono text-zinc-300 underline-offset-2 hover:underline">{studio.page.path}</a>
              </p>
            )}
          </div>
        )}
      </Dialog>
      {terms && (
        <CreatorTermsDialog onClose={() => setTerms(false)}
          onAccepted={() => { termsOk.current = true; void finish(true) }} />
      )}
      {qr && result && (
        <QrDialog text={pageUrl(result.path)} title={`${made?.name || 'Your page'} — QR code`}
          hint="Print it or put it on a slide: a phone's camera opens the page."
          filename={`${result.slug}-qr`} onClose={() => setQr(false)} />
      )}
    </>
  )
}

function TemplateCard({ a, big = false, onPick }: { a: Archetype; big?: boolean; onPick: (a: Archetype) => void }) {
  const look = archetypeLook(a.id, a.family)
  const Icon = look.icon
  return (
    <button type="button" onClick={() => onPick(a)} data-testid={`template-${a.id}`}
      className={`group flex w-full items-start gap-3 rounded-xl border border-zinc-800 text-left transition-colors hover:border-violet-500/50 hover:bg-zinc-900 ${big ? 'p-3.5' : 'px-3 py-2.5'}`}>
      <span className={`flex shrink-0 items-center justify-center rounded-lg ring-1 ${look.bg} ${look.ring} ${look.text} ${big ? 'h-9 w-9' : 'h-8 w-8'}`}>
        <Icon className="h-4 w-4" />
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-medium text-zinc-100">{a.role || a.id}</span>
        <span className={`mt-0.5 block text-xs leading-relaxed text-zinc-500 ${big ? 'line-clamp-2' : 'truncate'}`}>{a.description}</span>
      </span>
      <ArrowRight className="mt-2 h-4 w-4 shrink-0 text-zinc-600 opacity-0 transition-opacity group-hover:opacity-100" />
    </button>
  )
}
