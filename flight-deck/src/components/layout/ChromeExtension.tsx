import { useEffect, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import {
  AlertTriangle, ArrowRight, Bot, Check, CheckCircle2, CircleDot, Copy, Download, Globe, Loader2, Send, ShieldCheck, X, XCircle, Zap,
} from 'lucide-react'
import {
  EXTENSION_ZIP, FIREFOX_XPI, FIREFOX_ZIP, IN_FIREFOX, isFirefox, type ChromeActivity, type ChromeActNow,
} from '../../services/browserClip'
import { timeAgo } from '../console/format'

// ── Captain for Chrome (and Firefox) in the sidebar ──────────────────
//
// Named for the person's browser: "Firefox" when theirs are all Firefox (or,
// none paired yet, Flight Deck is open in Firefox), "browser" when mixed.
// The Browser group's row: whether the person's Chrome is connected to this
// Flight Deck and, when it is, what it's doing for their agents right now
// (browser_clip.browser_activity on the deck). Not connected — a warning
// pill; the row opens a dialog with the download, how to put it in Chrome
// and what it's for. Connected — the dialog shows the browsers, what runs
// now and what ran last. The deck is asked again every few seconds, quicker
// while something runs or the dialog is open, never while the tab is hidden.

type Tone = 'off' | 'ready' | 'busy' | 'needs'

interface Status {
  tone: Tone
  /** The warning pill (not connected, or an update). */
  pill?: string
  /** The second line: what it's doing, or how it is. */
  line?: string
  /** Said in full: the tooltip and the screen reader's label. */
  words: string
}

type Word = 'Chrome' | 'Firefox' | 'browser'

/** Which browser the person uses with Flight Deck, for the words. */
function browserWord(d: ChromeActivity): Word {
  const names = [...d.browsers.map((b) => b.name), ...d.paired.map((p) => p.name)]
  if (!names.length) return IN_FIREFOX ? 'Firefox' : 'Chrome'
  return names.every(isFirefox) ? 'Firefox' : names.some(isFirefox) ? 'browser' : 'Chrome'
}

const rowName = (w: Word) => (w === 'browser' ? 'Browser extension' : `${w} extension`)
const productName = (w: Word) => (w === 'browser' ? 'Captain for your browser' : `Captain for ${w}`)

function doingLine(a: ChromeActNow): string {
  return a.site && !a.doing.includes(a.site) ? `${a.doing} · ${a.site}` : a.doing
}

function chromeStatus(d: ChromeActivity): Status {
  const w = browserWord(d)
  if (d.state !== 'connected') {
    const words = d.state === 'offline'
      ? `Paired with ${d.paired.map((p) => p.name).join(', ')}, but not connected now — open ${w === 'browser' ? 'it' : w}. Click for help.`
      : `Not connected — your agents can't use your ${w} yet. Click to get the extension.`
    return { tone: 'off', pill: 'Not connected', words }
  }
  const waiting = d.now.find((a) => a.needs_you)
  if (waiting) {
    const line = `${waiting.agent} needs you · robot check${waiting.site ? ` on ${waiting.site}` : ''}`
    return { tone: 'needs', line, words: `Connected — ${line}. It's open in your ${w}.` }
  }
  if (d.now.length) {
    const latest = d.now[d.now.length - 1]
    const more = d.now.length > 1 ? ` +${d.now.length - 1}` : ''
    const line = `${latest.agent} · ${doingLine(latest)}${more}`
    return { tone: 'busy', line, words: `Connected — ${line}` }
  }
  const update = d.browsers.some((b) => b.version_state === 'update')
  const pill = update ? 'Update' : undefined
  if (!d.lent) {
    return { tone: 'ready', pill, line: "Agents can't use it yet",
      words: 'Connected, but "Agents can use this browser" is off in its Settings.' }
  }
  const last = d.recent[0]
  const line = last ? `Ready · used ${timeAgo(last.at)}` : 'Ready for your agents'
  return { tone: 'ready', pill, line, words: `Connected — ${line}${update ? ' · a newer extension is ready' : ''}` }
}

const DOT: Record<Tone, string> = {
  off: 'bg-amber-500',
  ready: 'bg-emerald-500',
  busy: 'bg-amber-500 animate-pulse dark:bg-amber-400',
  needs: 'bg-[var(--fd-accent)] animate-pulse',
}

const LINE: Record<Tone, string> = {
  off: 'text-zinc-500',
  ready: 'text-zinc-500',
  busy: 'text-amber-700 dark:text-amber-400',
  needs: 'font-medium text-[var(--fd-accent-text)]',
}

const PILL = 'shrink-0 rounded-full border border-amber-500/30 bg-amber-500/15 px-1.5 text-[10px] font-semibold leading-[18px] text-amber-700 dark:text-amber-300'

/** The Browser group's row in the open column: its name, and under it the
 *  warning pill (not connected, an update) and what it's doing. */
export function ChromeNavRow({ data, onOpen, open }: { data: ChromeActivity; onOpen: () => void; open: boolean }) {
  const s = chromeStatus(data)
  return (
    <button onClick={onOpen} title={s.words} aria-label={`${rowName(browserWord(data))} — ${s.words}`} aria-haspopup="dialog"
      aria-current={open ? 'page' : undefined} className="fd-nav-item py-1.5">
      <span className="relative shrink-0 self-start pt-0.5">
        <Globe className="fd-nav-icon" />
        <span className={`absolute -right-0.5 bottom-0 h-2 w-2 rounded-full ring-2 ring-[var(--fd-shell)] ${DOT[s.tone]}`} />
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate">{rowName(browserWord(data))}</span>
        {(s.pill || s.line) && (
          <span className="mt-0.5 flex min-w-0 items-center gap-1.5">
            {s.pill && <span className={PILL}>{s.pill}</span>}
            {s.line && <span className={`min-w-0 truncate text-[11px] leading-4 ${LINE[s.tone]}`}>{s.line}</span>}
          </span>
        )}
      </span>
    </button>
  )
}

/** The same on the folded rail: the icon, its state on the corner. */
export function ChromeRailButton({ data, onOpen, open }: { data: ChromeActivity; onOpen: () => void; open: boolean }) {
  const s = chromeStatus(data)
  return (
    <button onClick={onOpen} title={`${rowName(browserWord(data))} — ${s.words}`} aria-label={`${rowName(browserWord(data))} — ${s.words}`}
      aria-haspopup="dialog" aria-current={open ? 'page' : undefined} className="fd-nav-item fd-nav-rail">
      <Globe className="fd-nav-icon" />
      <span className={`absolute right-1.5 top-1.5 h-2 w-2 rounded-full ring-2 ring-[var(--fd-shell)] ${DOT[s.tone]}`} />
    </button>
  )
}

// ── The dialog ───────────────────────────────────────────────────────

function CopyText({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false)
  const copy = () => {
    navigator.clipboard?.writeText(text).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    }).catch(() => {})
  }
  return (
    <span className="inline-flex max-w-full items-center gap-1 align-middle">
      <code className="truncate rounded bg-zinc-800 px-1.5 py-0.5 text-xs text-zinc-100">{text}</code>
      <button onClick={copy} aria-label={`Copy ${label}`} title={`Copy ${label}`}
        className="inline-flex shrink-0 items-center gap-1 rounded px-1 py-0.5 text-xs text-violet-700 hover:bg-violet-500/10 dark:text-violet-300">
        {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}{copied ? 'Copied' : 'Copy'}
      </button>
    </span>
  )
}

function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">{title}</h3>
        {aside}
      </div>
      {children}
    </section>
  )
}

const USES: { icon: typeof Globe; title: string; text: ReactNode }[] = [
  { icon: Send, title: 'Send a page to an agent',
    text: <>Click the Captain icon on any page (or <b className="text-zinc-300">Alt+Shift+C</b>, or right-click) and pick an agent: summarize it, grab its files, pull out the data, watch it for changes.</> },
  { icon: Bot, title: 'Let agents use your browser',
    text: <>With <b className="text-zinc-300">Agents can use this browser</b> on, your agents work in tabs of their own tab group, signed in as you. You watch them, and Stop any of them from the panel.</> },
  { icon: Zap, title: 'Run playbooks in it',
    text: <>Ready-made web tasks — prices, bookings, orders — run in your browser whenever it's connected. They stop before anything that pays or sends.</> },
  { icon: ShieldCheck, title: 'Get past sites that block bots',
    text: <>When a site turns the server's browser away, agents carry on in yours. Web searches and page reads can go through it too: <b className="text-zinc-300">Profile → Web searches</b> and <b className="text-zinc-300">Web pages</b>.</> },
  { icon: CircleDot, title: 'Record a process once',
    text: <>Record what you do in the panel; an agent does it again with new inputs, as often as you like.</> },
]

function HowToUse() {
  return (
    <ul className="grid gap-2 wide:grid-cols-2">
      {USES.map(({ icon: Icon, title, text }) => (
        <li key={title} className="flex gap-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-3">
          <Icon className="mt-0.5 h-4 w-4 shrink-0 text-violet-500 dark:text-violet-400" />
          <div className="min-w-0">
            <div className="text-sm font-medium text-zinc-100">{title}</div>
            <p className="mt-0.5 text-xs leading-relaxed text-zinc-400">{text}</p>
          </div>
        </li>
      ))}
    </ul>
  )
}

const STEP = 'flex gap-3'
const NUM = 'flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-violet-500/15 text-xs font-semibold text-violet-700 dark:text-violet-300'

/** How to put it in a browser: Chrome's steps or Firefox's (the one Flight Deck is open in first). */
function GetIt({ data }: { data: ChromeActivity }) {
  const [firefox, setFirefox] = useState(IN_FIREFOX)
  const tab = (on: boolean) => `rounded-md px-2.5 py-1 text-xs font-medium ${on
    ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-200'}`
  return (
    <div className="space-y-3">
      <div role="tablist" aria-label="Your browser" className="inline-flex gap-1 rounded-lg border border-zinc-800 p-0.5">
        <button role="tab" aria-selected={!firefox} onClick={() => setFirefox(false)} className={tab(!firefox)}>Chrome, Edge, Brave, Arc</button>
        <button role="tab" aria-selected={firefox} onClick={() => setFirefox(true)} className={tab(firefox)}>Firefox</button>
      </div>
      {firefox ? <GetItFirefox data={data} /> : <GetItChrome data={data} />}
    </div>
  )
}

/** The last steps, the same in every browser: connect to this deck, lend it to the agents. */
function ConnectSteps({ from, word }: { from: number; word: string }) {
  const deck = window.location.origin
  return (
    <>
      <li className={STEP}>
        <span className={NUM}>{from}</span>
        <div className="min-w-0 space-y-1">
          <p>Click the Captain icon, type this Flight Deck's address and press <b>Connect this browser</b>:</p>
          <CopyText text={deck} label="this Flight Deck's address" />
          <p className="text-xs text-zinc-500">A tab opens here with a code — check it matches the panel and approve it.</p>
          <p className="text-xs text-zinc-500">Already connected to another Flight Deck? Click the deck's name at the top of the panel, then <b>Connect another Flight Deck</b> — the browser stays connected to both.</p>
        </div>
      </li>
      <li className={STEP}>
        <span className={NUM}>{from + 1}</span>
        <p className="min-w-0">In the panel's <b>Settings</b>, turn on <b>Agents can use this browser</b> — and <b>Work on every site</b> if agents should read pages there ({word} asks you once).</p>
      </li>
    </>
  )
}

function GetItFirefox({ data }: { data: ChromeActivity }) {
  const signed = data.firefox?.version || ''
  return (
    <ol className="space-y-3 text-sm text-zinc-300">
      <li className={STEP}>
        <span className={NUM}>1</span>
        <div className="min-w-0 space-y-1.5">
          {signed ? (
            <>
              <a href={FIREFOX_XPI} className="fd-btn-primary inline-flex h-9 items-center gap-1.5 px-3.5 text-xs">
                <Download className="h-4 w-4" />Install Captain for Firefox {signed}
              </a>
              <p className="text-xs text-zinc-500">Click it with this page open in Firefox: Firefox asks you to let this site install it (<b>Continue to Installation</b>), then to <b>Add</b> it. Firefox 140 or newer.</p>
            </>
          ) : data.firefox?.build ? (
            <>
              <p className="text-xs text-zinc-400">This Flight Deck has no build signed by Mozilla yet (whoever runs it makes one with <code className="rounded bg-zinc-800 px-1 py-0.5 text-xs">scripts/firefox-extension.sh sign</code>). To try it until then:</p>
              <a href={FIREFOX_ZIP} download className="fd-btn-quiet inline-flex h-9 items-center gap-1.5 px-3.5 text-xs">
                <Download className="h-4 w-4" />Download the test build
              </a>
              <p className="text-xs text-zinc-500">Open <CopyText text="about:debugging#/runtime/this-firefox" label="the add-on debugging address" /> in Firefox, press <b>Load Temporary Add-on…</b> and pick the zip. Firefox removes it when it restarts.</p>
            </>
          ) : (
            <p className="text-xs text-zinc-400">This Flight Deck has no copy of the extension to hand out — ask whoever runs it.</p>
          )}
        </div>
      </li>
      <li className={STEP}>
        <span className={NUM}>2</span>
        <p className="min-w-0">Its icon goes on the toolbar; <b>Alt+Shift+C</b> opens its sidebar too.</p>
      </li>
      <ConnectSteps from={3} word="Firefox" />
    </ol>
  )
}

function GetItChrome({ data }: { data: ChromeActivity }) {
  const step = STEP
  const num = NUM
  return (
    <ol className="space-y-3 text-sm text-zinc-300">
      <li className={step}>
        <span className={num}>1</span>
        <div className="min-w-0 space-y-1.5">
          {data.download ? (
            <>
              <a href={EXTENSION_ZIP} download className="fd-btn-primary inline-flex h-9 items-center gap-1.5 px-3.5 text-xs">
                <Download className="h-4 w-4" />Download Captain for Chrome{data.extension_version ? ` ${data.extension_version}` : ''}
              </a>
              <p className="text-xs text-zinc-500">Unzip it somewhere it can stay — Chrome runs it from that folder.</p>
            </>
          ) : (
            <p className="text-xs text-zinc-400">This Flight Deck has no copy of the extension to hand out — ask whoever runs it.</p>
          )}
        </div>
      </li>
      <li className={step}>
        <span className={num}>2</span>
        <div className="min-w-0 space-y-1">
          <p>Open <CopyText text="chrome://extensions" label="the extensions address" /> in Chrome, turn on <b>Developer mode</b> (top right), press <b>Load unpacked</b> and pick the <code className="rounded bg-zinc-800 px-1 py-0.5 text-xs">captain-for-chrome</code> folder.</p>
          <p className="text-xs text-zinc-500">Pin the Captain icon from the puzzle-piece menu. Edge, Brave and Arc take it too.</p>
        </div>
      </li>
      <ConnectSteps from={3} word="Chrome" />
    </ol>
  )
}

function Waiting({ word }: { word: Word }) {
  return (
    <p className="flex items-center gap-2 rounded-lg border border-dashed border-zinc-700 px-3 py-2 text-xs text-zinc-400" role="status">
      <Loader2 className="h-3.5 w-3.5 animate-spin" />Watching for your {word} — this turns green once it connects.
    </p>
  )
}

function NotConnected({ data }: { data: ChromeActivity }) {
  const w = browserWord(data)
  if (data.state === 'offline') {
    return (
      <>
        <div className="flex gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
          <div className="min-w-0">
            <div className="text-sm font-semibold text-zinc-100">Paired, but not connected right now</div>
            <p className="mt-1 text-xs leading-relaxed text-zinc-400">
              {data.paired.map((p) => p.name).join(', ')} {data.paired.length === 1 ? 'is' : 'are'} set up for your
              agents{data.paired[0]?.last_used_at ? ` (last used ${timeAgo(data.paired[0].last_used_at)})` : ''}, but
              none is talking to Flight Deck now. Until one is, agents work in the server's browser.
            </p>
          </div>
        </div>
        <Section title="Bring it back">
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-zinc-300">
            <li>Open {w === 'browser' ? 'your browser' : w} — it connects while {w === 'browser' ? 'it' : w} runs.</li>
            <li>Click the Captain icon to open its panel; that wakes it if {w === 'browser' ? 'the browser' : w} put it to sleep.</li>
            <li>In the panel's <b>Settings</b>, check <b>Agents can use this browser</b> is on — when it's off, and web searches and page reads are too, it doesn't connect at all.</li>
            <li>Still nothing? It may have been disconnected — set it up again below.</li>
          </ul>
          <Waiting word={w} />
        </Section>
        <details className="group rounded-xl border border-zinc-800 px-4 py-3">
          <summary className="cursor-pointer text-sm font-medium text-zinc-200">Set it up again, or in another browser</summary>
          <div className="mt-3"><GetIt data={data} /></div>
        </details>
      </>
    )
  }
  return (
    <>
      <div className="flex gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
        <div className="min-w-0">
          <div className="text-sm font-semibold text-zinc-100">Not connected</div>
          <p className="mt-1 text-xs leading-relaxed text-zinc-400">
            Your agents browse with a browser on the server, which many sites block or keep signed out. {productName(w)}{' '}
            lets them work in your {w} instead — signed in as you, in tabs you can watch and stop.
          </p>
        </div>
      </div>
      <Section title="Get it — two minutes">
        <GetIt data={data} />
        <Waiting word={w} />
      </Section>
    </>
  )
}

function Connected({ data }: { data: ChromeActivity }) {
  return (
    <>
      {data.browsers.map((b) => (
        <div key={b.name} className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-600 dark:text-emerald-400" />
            <div className="min-w-0 flex-1 truncate text-sm font-semibold text-zinc-100">Connected · {b.name}</div>
            {b.version && <span className="shrink-0 text-[11px] text-zinc-500">extension {b.version}</span>}
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5 text-[11px]">
            <span className={`rounded-full border px-2 py-0.5 ${b.agents_can_use
              ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
              : 'border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300'}`}>
              {b.agents_can_use ? 'Agents can use it' : "Agents can't use it"}
            </span>
            {b.searches.length > 0 && (
              <span className="rounded-full border border-zinc-700 px-2 py-0.5 text-zinc-300">Web searches on {b.searches.join(', ')}</span>
            )}
            {b.reads_pages && <span className="rounded-full border border-zinc-700 px-2 py-0.5 text-zinc-300">Reads pages for agents</span>}
          </div>
          {!b.agents_can_use && (
            <p className="mt-2 text-xs text-zinc-400">Turn on <b className="text-zinc-200">Settings → Agents can use this browser</b> in the Captain panel so agents can work in it.</p>
          )}
          {b.version_state === 'update' && (isFirefox(b.name) ? (
            <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
              Version {data.firefox?.version} is ready —{' '}
              <a href={FIREFOX_XPI} className="underline hover:no-underline">install it</a> in that Firefox (or press
              Update in Captain's sidebar); it replaces this one.
            </p>
          ) : (
            <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
              Version {data.extension_version} is ready —{' '}
              <a href={EXTENSION_ZIP} download className="underline hover:no-underline">download it</a>, unzip it over the folder
              this browser loaded, then press ↻ on Captain in chrome://extensions.
            </p>
          ))}
        </div>
      ))}

      <ActivityLog data={data} />
    </>
  )
}

// ── The activity log ─────────────────────────────────────────────────
//
// One box of a fixed height that scrolls: what runs now pinned on top, then
// what ended, newest first — each said in full ("Clicked button “Post”"),
// with the agent, the page it was on, how long it took and, when it failed,
// why. The dialog keeps its size however many there are.

/** The clock time today; the date too for older ones. */
function clockOf(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  if (d.toDateString() === new Date().toDateString()) return time
  return `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
}

function tookOf(s: number): string {
  if (s < 0.1) return 'under 0.1 s'
  if (s < 10) return `${s.toFixed(1)} s`
  if (s < 60) return `${Math.round(s)} s`
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`
}

const ROBOT: Record<string, string> = {
  waiting: 'waiting for you to answer its robot check',
  solved: 'you answered its robot check',
  timeout: "its robot check wasn't answered in time",
  closed: 'the robot check tab was closed',
  cancelled: 'the agent stopped waiting for its robot check',
}

/** The second line: the agent, the page (unless the first line says it), and more. */
function contextOf(parts: { agent: string; says: string; page: string; site: string; title: string }, more: string[]): string {
  const where = parts.page || parts.site
  return [parts.agent, parts.title, where && !parts.says.includes(where) ? where : '', ...more].filter(Boolean).join(' · ')
}

function ActivityLog({ data }: { data: ChromeActivity }) {
  const several = data.browsers.length > 1
  const running = [...data.now].reverse()
  const empty = running.length === 0 && data.recent.length === 0
  return (
    <Section title="Activity" aside={running.length > 0
      ? <span className="text-[11px] font-medium text-amber-700 dark:text-amber-400">{running.length} running</span>
      : data.recent.length > 0 ? <span className="text-[11px] tabular-nums text-zinc-500">last {data.recent.length}</span> : undefined}>
      <div role="log" aria-label={`What your ${browserWord(data)} did for your agents`}
        className="h-[clamp(12rem,34vh,20rem)] overflow-y-auto overscroll-contain rounded-xl border border-zinc-800 bg-zinc-900/30">
        {empty ? (
          <p className="flex h-full items-center justify-center px-6 text-center text-sm text-zinc-500">
            Nothing yet. Your agents use it when a task needs your signed-in browser — each step shows up here.
          </p>
        ) : (
          <ul className="divide-y divide-zinc-800/70">
            {running.map((a, i) => (
              <li key={`now-${a.slug}-${i}`} className="flex gap-2.5 bg-amber-500/5 px-3 py-2">
                <span className={`mt-1.5 h-2 w-2 shrink-0 animate-pulse rounded-full ${a.needs_you ? 'bg-[var(--fd-accent)]' : 'bg-amber-500 dark:bg-amber-400'}`} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline gap-2">
                    <span className="min-w-0 flex-1 truncate text-[13px] font-medium text-zinc-100" title={a.says || a.doing}>{a.says || a.doing}…</span>
                    <span className="shrink-0 text-[11px] tabular-nums text-amber-700 dark:text-amber-400">{a.for_s} s</span>
                  </div>
                  <div className="truncate text-[11px] text-zinc-500">
                    {contextOf({ ...a, says: a.says || a.doing }, several ? [a.browser] : [])}
                  </div>
                  {a.needs_you && <div className="text-xs font-medium text-[var(--fd-accent-text)]">A robot check is open in your {browserWord(data)} — answer it there and the agent carries on.</div>}
                </div>
              </li>
            ))}
            {data.recent.map((r, i) => {
              const says = r.says || r.did
              const context = contextOf({ ...r, says }, [tookOf(r.took_s), several ? r.browser : ''])
              const robot = r.robot?.outcome ? ROBOT[r.robot.outcome] || `robot check: ${r.robot.outcome}` : ''
              return (
                <li key={`${r.at}-${i}`} className="flex gap-2.5 px-3 py-2">
                  {r.ok ? <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-label="Done" />
                    : <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-500 dark:text-red-400" aria-label="Didn't work" />}
                  <div className="min-w-0 flex-1">
                    <div className="flex items-baseline gap-2">
                      <span className="min-w-0 flex-1 truncate text-[13px] text-zinc-100" title={says}>{says}</span>
                      <time dateTime={r.at} title={`${new Date(r.at).toLocaleString()} · ${timeAgo(r.at)}`}
                        className="shrink-0 text-[11px] tabular-nums text-zinc-500">{clockOf(r.at)}</time>
                    </div>
                    <div className="truncate text-[11px] text-zinc-500" title={context}>{context}</div>
                    {!r.ok && (
                      <div className="truncate text-[11px] text-red-600 dark:text-red-400" title={r.error}>
                        {r.error || "Didn't work."}
                      </div>
                    )}
                    {robot && <div className="truncate text-[11px] text-zinc-400">{r.robot?.site ? `${r.robot.site}: ` : ''}{robot}</div>}
                  </div>
                </li>
              )
            })}
          </ul>
        )}
      </div>
      <p className="text-[11px] text-zinc-500">Typed text, form values and scripts are never shown. Kept until Flight Deck restarts.</p>
    </Section>
  )
}

/** Captain for Chrome or Firefox: get it and how to use it, or what it's doing. */
export function ChromeExtensionDialog({ data, onClose, onConnections }: {
  data: ChromeActivity
  onClose: () => void
  /** Connections → Browser: every browser and Mac, recordings, disconnect. */
  onConnections: () => void
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  const connected = data.state === 'connected'
  return createPortal(
    <div className="fixed inset-0 z-50 flex items-stretch justify-center bg-black/60 wide:items-center wide:p-4" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={productName(browserWord(data))}
        className="relative flex h-[100dvh] w-full flex-col overflow-hidden bg-zinc-950 shadow-2xl wide:h-auto wide:max-h-[85vh] wide:max-w-2xl wide:rounded-2xl wide:border wide:border-zinc-800"
        onClick={(e) => e.stopPropagation()}>
        <div className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-zinc-800 px-4 wide:px-5">
          <h2 className="flex min-w-0 items-center gap-2 text-base font-semibold text-zinc-100">
            <Globe className="h-4 w-4 shrink-0 text-violet-400" />
            <span className="truncate">{productName(browserWord(data))}</span>
            {connected
              ? <span className="shrink-0 rounded-full border border-emerald-500/30 bg-emerald-500/15 px-2 text-[11px] font-semibold leading-5 text-emerald-700 dark:text-emerald-300">Connected</span>
              : <span className={`${PILL} px-2 text-[11px] leading-5`}>Not connected</span>}
          </h2>
          <button onClick={onClose} aria-label="Close" className="rounded-lg p-2 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto overscroll-contain p-4 wide:p-5">
          {connected ? <Connected data={data} /> : <NotConnected data={data} />}
          {connected ? (
            <details className="rounded-xl border border-zinc-800 px-4 py-3">
              <summary className="cursor-pointer text-sm font-medium text-zinc-200">How to use it</summary>
              <div className="mt-3"><HowToUse /></div>
            </details>
          ) : (
            <Section title="How to use it"><HowToUse /></Section>
          )}
        </div>

        <div className="flex shrink-0 items-center justify-between gap-2 border-t border-zinc-800 px-4 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] wide:px-5">
          <button onClick={onConnections} className="inline-flex items-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium text-violet-700 hover:bg-violet-500/10 dark:text-violet-300">
            Browsers, recordings, disconnect<ArrowRight className="h-3.5 w-3.5" />
          </button>
          <button onClick={onClose} className="fd-btn-quiet h-9 px-4 text-xs">Done</button>
        </div>
      </div>
    </div>,
    document.body,
  )
}
