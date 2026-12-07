// "Build it" (agent_app_builds.py): Code's pipeline writes an agent app — an
// architect plans, a developer builds, reviewers and the app check (a browser
// at phone size) test it, fix rounds close what they find. This panel follows a
// build: where it is, what each step said, the live log, the spend, the check.

import { useEffect, useMemo, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { AlertTriangle, Check, CircleStop, Hammer, ListTree, ScrollText, X } from 'lucide-react'
import {
  appBuild, appBuilds, stopAppBuild,
  type AppBuild, type AppBuildRow, type BuildCheck, type BuildEvent, type BuildMessage,
} from '../../services/agentApps'
import { Button, Notice, Pill, Segmented } from '../console/parts'

const POLL_MS = 2000
const STEPS = ['Plan', 'Build', 'Review', 'Check', 'Fix'] as const

/** Which of STEPS a Code phase belongs to; -1 for an agent's own "… working". */
export function stepOf(phase: string): number {
  if (phase === 'Routing' || phase.startsWith('Planning (')) return 0
  if (/^(Building|Deep build|Planning the build)/.test(phase)) return 1
  if (phase.startsWith('Reviewing')) return 2
  if (/^(Running tests|Checking acceptance)/.test(phase)) return 3
  if (phase.startsWith('Fixing')) return 4
  return -1
}

/** The steps reached, the one now (and its words), how many fix rounds ran,
 * and who's at work. */
export function progressOf(log: BuildEvent[]) {
  const reached = new Set<number>()
  let current = -1
  let label = ''
  let fixes = 0
  let working = ''
  for (const e of log) {
    if (e.stage !== 'phase') continue
    const s = stepOf(e.message)
    if (s >= 0) {
      current = s
      label = e.message
      reached.add(s)
      if (s === 4) fixes += 1
      working = ''
    } else if (e.message.endsWith(' working')) {
      working = e.message.slice(0, -' working'.length)
      // A quick change: a developer goes straight to work, no plan.
      if (current <= 0 && !/planner|architect/i.test(working)) { current = 1; reached.add(1) }
    }
  }
  return { reached, current, label, fixes, working }
}

export function useAppBuild(agentRef: string, id: string, onFinish: (b: AppBuild) => void) {
  const [build, setBuild] = useState<AppBuild | null>(null)
  const [error, setError] = useState('')
  const [kick, setKick] = useState(0)
  const finish = useRef(onFinish)
  finish.current = onFinish
  useEffect(() => {
    if (!id) { setBuild(null); return }
    let stopped = false
    let timer = 0
    let wasRunning = false
    const tick = async () => {
      try {
        const { build: b } = await appBuild(agentRef, id)
        if (stopped) return
        setBuild(b)
        setError('')
        if (b.status === 'running') {
          wasRunning = true
          timer = window.setTimeout(tick, POLL_MS)
        } else if (wasRunning) {
          finish.current(b)
        }
      } catch (e) {
        if (stopped) return
        setError(e instanceof Error ? e.message : 'Couldn’t read the build')
        timer = window.setTimeout(tick, POLL_MS * 3)
      }
    }
    void tick()
    return () => { stopped = true; window.clearTimeout(timer) }
  }, [agentRef, id, kick])
  return { build, error, follow: () => setKick((k) => k + 1) }
}

function clock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  const m = Math.floor(s / 60)
  return m >= 60 ? `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m` : `${m}:${String(s % 60).padStart(2, '0')}`
}

function hms(ts: number): string {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

function money(usd: number, tokens: number): string {
  const t = tokens >= 1_000_000 ? `${(tokens / 1_000_000).toFixed(1)}M` : tokens >= 1000 ? `${Math.round(tokens / 1000)}K` : `${tokens}`
  return `${usd > 0 ? `$${usd < 0.01 ? usd.toFixed(3) : usd.toFixed(2)} · ` : ''}${t} tokens`
}

function useNow(on: boolean): number {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    if (!on) return
    const t = window.setInterval(() => setNow(Date.now() / 1000), 1000)
    return () => window.clearInterval(t)
  }, [on])
  return now
}

export function AppBuildPanel({ agentRef, build, error, onStopped }: {
  agentRef: string; build: AppBuild; error: string; onStopped: () => void
}) {
  const [tab, setTab] = useState<'steps' | 'log'>('steps')
  const [stopping, setStopping] = useState(false)
  const running = build.status === 'running'
  const now = useNow(running)
  const { reached, current, label, fixes, working } = useMemo(() => progressOf(build.log), [build.log])
  const lastTs = build.log.length ? build.log[build.log.length - 1].ts : now
  const elapsed = (running ? now : lastTs) - (build.started || build.created)

  useEffect(() => { if (!running) setStopping(false) }, [running])

  const stop = async () => {
    setStopping(true)
    try { await stopAppBuild(agentRef, build.id); onStopped() } catch { setStopping(false) }
  }

  return (
    <div className="space-y-3 rounded-2xl border border-zinc-800 bg-zinc-950/60 p-4" data-testid="app-build">
      <div className="flex flex-wrap items-center gap-2">
        <StatusPill build={build} stopping={stopping} />
        <span className="min-w-0 flex-1 truncate text-sm text-zinc-300">
          {running ? <>{label || build.phase || 'Starting'}{working && <span className="text-zinc-500"> · {working} at work</span>}</> : build.title}
        </span>
        <span className="text-xs tabular-nums text-zinc-500">{clock(elapsed)} · {money(build.usd, build.tokens)}</span>
        {running && (
          <Button variant="danger" icon={CircleStop} busy={stopping} onClick={() => void stop()} className="!px-2.5 !py-1 text-xs">
            Stop
          </Button>
        )}
      </div>

      <ol className="flex flex-wrap items-center gap-1 text-xs" aria-label="Build steps">
        {STEPS.map((name, i) => {
          const now = running && i === current
          const done = reached.has(i) && !now
          return (
            <li key={name} className="flex items-center gap-1">
              {i > 0 && <span className={`h-px w-4 ${reached.has(i) ? 'bg-violet-500/60' : 'bg-zinc-800'}`} />}
              <span aria-current={now ? 'step' : undefined}
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 ${
                  now ? 'bg-violet-500/15 text-violet-300 ring-1 ring-violet-500/40'
                    : done ? 'text-zinc-300' : 'text-zinc-600'}`}>
                {done && <Check className="h-3 w-3 text-emerald-400" />}
                {now && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-violet-400" />}
                {name}{i === 4 && fixes > 0 ? ` ×${fixes}` : ''}
              </span>
            </li>
          )
        })}
      </ol>

      <Segmented label="Show" value={tab} onChange={setTab} options={[
        { value: 'steps', label: <><ListTree className="h-3.5 w-3.5" /> Steps</> },
        { value: 'log', label: <><ScrollText className="h-3.5 w-3.5" /> Log</>, count: build.log_total },
      ]} />
      {tab === 'steps' ? <StepsList messages={build.messages} /> : <LogList log={build.log} total={build.log_total} />}

      {error && <Notice tone="amber">{error}</Notice>}
      {!running && <CheckResult build={build} />}
      <p className="text-[11px] text-zinc-600">
        Runs on your Code models. The build’s folder is in Code, project “{build.project}”.
      </p>
    </div>
  )
}

function StatusPill({ build, stopping }: { build: AppBuild; stopping: boolean }) {
  if (build.status === 'running') return <Pill tone="violet" icon={Hammer}>{stopping ? 'Stopping' : 'Building'}</Pill>
  if (build.status === 'stopped') return <Pill tone="amber" icon={CircleStop}>Cut off</Pill>
  if (!build.html) return <Pill tone="red" icon={X}>No app</Pill>
  if (build.check && !build.check.ok) return <Pill tone="amber" icon={AlertTriangle}>Done, with faults</Pill>
  return <Pill tone="emerald" icon={Check}>Done</Pill>
}

function CheckResult({ build }: { build: AppBuild }) {
  if (build.status === 'stopped') {
    return <Notice tone="amber">This build was cut off (Flight Deck restarted). Describe what’s left and press Change it to go on.</Notice>
  }
  if (!build.html) {
    return <Notice tone="red">The build stopped before it wrote the app. Look at the steps, then try again.</Notice>
  }
  const c = build.check
  if (!c) return null
  return (
    <div className="space-y-1.5 text-xs" data-testid="app-build-check">
      <CheckFindings check={c} passed=". It’s in the preview: try it, then save." />
      {!c.ok && <p className="text-zinc-500">Press Change it with “fix the app check” to have it debugged.</p>}
    </div>
  )
}

/** What the app check found: its verdict, each fault and warning, its notes. */
export function CheckFindings({ check: c, passed = '' }: { check: BuildCheck; passed?: string }) {
  return (
    <>
      <p className={c.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-700 dark:text-amber-300'}>
        {c.ok ? 'The app check passed' : `The app check found ${c.errors.length} fault${c.errors.length === 1 ? '' : 's'}`}
        {c.warnings.length > 0 && <span className="text-zinc-500"> · {c.warnings.length} warning{c.warnings.length === 1 ? '' : 's'}</span>}
        {c.ok && passed && <span className="text-zinc-500">{passed}</span>}
      </p>
      {[...c.errors.map((t) => ['red', t] as const), ...c.warnings.map((t) => ['amber', t] as const)].map(([tone, t], i) => (
        <p key={i} className={`flex gap-1.5 leading-relaxed ${tone === 'red' ? 'text-red-600 dark:text-red-300' : 'text-zinc-400'}`}>
          <span className="shrink-0">{tone === 'red' ? '✗' : '!'}</span><span className="break-words">{t}</span>
        </p>
      ))}
      {c.notes.map((t, i) => <p key={`n${i}`} className="text-zinc-500">{t}</p>)}
    </>
  )
}

const WHO: Record<string, string> = {
  architect: 'Architect', 'light-planner': 'Planner', 'long-horizon-planner': 'Planner',
  'code-implementer': 'Developer', 'quick-dirty': 'Developer', debugger: 'Debugger',
  'code-reviewer': 'Code reviewer', 'security-reviewer': 'Security reviewer', 'qa-engineer': 'QA engineer',
  simplifier: 'Simplifier', 'code-cartographer': 'Cartographer',
}

/** The owner's own words in a build's turn (the turn wraps them in the brief). */
function asked(text: string): string {
  const i = text.lastIndexOf('The app: ')
  return i >= 0 ? text.slice(i + 'The app: '.length) : text
}

/** Keeps a scrolling box at its end while the reader is there. */
function useStickToEnd<T>(dep: T) {
  const box = useRef<HTMLDivElement>(null)
  const pinned = useRef(true)
  useEffect(() => {
    const el = box.current
    if (el && pinned.current) el.scrollTop = el.scrollHeight
  }, [dep])
  const onScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget
    pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40
  }
  return { box, onScroll }
}

function StepsList({ messages }: { messages: BuildMessage[] }) {
  const { box, onScroll } = useStickToEnd(messages.length)
  if (!messages.length) return <p className="text-xs text-zinc-500">Starting…</p>
  return (
    <div ref={box} onScroll={onScroll} className="max-h-96 space-y-3 overflow-y-auto pr-1" data-testid="app-build-steps">
      {messages.map((m, i) => {
        if (m.role === 'user' && !m.kind) {
          return (
            <div key={i} className="rounded-xl bg-zinc-900 px-3 py-2 text-sm text-zinc-200">
              <span className="mb-0.5 block text-[11px] text-zinc-500">You asked</span>
              <span className="whitespace-pre-wrap">{asked(m.text)}</span>
            </div>
          )
        }
        if (m.kind === 'note' || m.kind === 'approval' || m.role === 'user') {
          return <p key={i} className={`text-xs ${m.ok === false ? 'text-amber-300' : 'text-zinc-500'}`}>{m.text.replace(/^_|_$/g, '')}</p>
        }
        const who = WHO[m.archetype || ''] || m.archetype || 'Captain'
        const title = m.kind === 'plan' ? `${who}’s plan` : m.kind === 'fix' ? `${who}, fix round ${m.round ?? ''}` : who
        return <Step key={i} title={title} text={m.text} long={m.kind === 'plan'} ok={m.ok} />
      })}
    </div>
  )
}

function Step({ title, text, long, ok }: { title: string; text: string; long: boolean; ok?: boolean }) {
  const [open, setOpen] = useState(!long)
  const clipped = !open && text.length > 600
  return (
    <div className="border-l-2 border-zinc-800 pl-3">
      <p className={`mb-1 text-[11px] font-medium ${ok === false ? 'text-amber-300' : 'text-zinc-400'}`}>{title}</p>
      <div className={`fd-markdown break-words text-[13px] leading-relaxed text-zinc-300 [&_ol]:list-decimal [&_ul]:list-disc ${clipped ? 'max-h-40 overflow-hidden' : ''}`}>
        <Markdown remarkPlugins={[remarkGfm]}>{text}</Markdown>
      </div>
      {text.length > 600 && (
        <button type="button" onClick={() => setOpen((o) => !o)} className="mt-1 text-[11px] text-violet-300 hover:text-violet-200">
          {open ? 'Show less' : 'Show all'}
        </button>
      )}
    </div>
  )
}

function LogList({ log, total }: { log: BuildEvent[]; total: number }) {
  const { box, onScroll } = useStickToEnd(log)
  return (
    <div ref={box} onScroll={onScroll}
      className="max-h-96 overflow-y-auto rounded-xl border border-zinc-800 bg-zinc-900/70 p-2 font-mono text-[11.5px] leading-5"
      data-testid="app-build-log">
      {total > log.length && <p className="text-zinc-500">… {total - log.length} earlier lines</p>}
      {log.map((e, i) => (
        <p key={i} className={`flex gap-2 ${e.stage === 'phase' ? 'mt-1 font-semibold text-violet-400' : e.stage === 'note' ? 'text-amber-500' : e.stage === 'cost' ? 'text-emerald-500' : 'text-zinc-300'}`}>
          <span className="shrink-0 text-zinc-500">{hms(e.ts)}</span>
          <span className="min-w-0 break-words">{e.stage === 'phase' ? `▸ ${e.message}` : e.message}</span>
        </p>
      ))}
      {!log.length && <p className="text-zinc-600">Nothing yet.</p>}
    </div>
  )
}

/** The agent's earlier builds, to follow one again after the editor was closed. */
export function EarlierBuilds({ agentRef, onPick }: { agentRef: string; onPick: (id: string) => void }) {
  const [rows, setRows] = useState<AppBuildRow[]>([])
  useEffect(() => {
    appBuilds(agentRef).then((r) => setRows((r.builds || []).slice(0, 5))).catch(() => setRows([]))
  }, [agentRef])
  if (!rows.length) return null
  return (
    <div className="space-y-1" data-testid="earlier-builds">
      <p className="text-[11px] text-zinc-500">Earlier builds of this agent’s apps</p>
      {rows.map((b) => (
        <button key={b.id} type="button" onClick={() => onPick(b.id)}
          className="flex w-full items-center gap-2 rounded-lg px-2 py-1 text-left text-xs text-zinc-300 hover:bg-zinc-800/70">
          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${b.status === 'running' ? 'animate-pulse bg-violet-400' : b.status === 'stopped' ? 'bg-amber-500' : 'bg-zinc-600'}`} />
          <span className="min-w-0 flex-1 truncate">{b.title.replace(/^App: /, '')}</span>
          <span className="shrink-0 text-zinc-600">{b.status === 'running' ? 'building' : new Date(b.created * 1000).toLocaleDateString()}</span>
        </button>
      ))}
    </div>
  )
}
