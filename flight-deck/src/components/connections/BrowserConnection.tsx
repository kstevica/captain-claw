import { useCallback, useEffect, useState } from 'react'
import { AlertCircle, Check, Copy, Download, Globe, Hand, Loader2, Lock, Monitor, Square, Trash2 } from 'lucide-react'
import {
  EXTENSION_ZIP, MAC_APP_ZIP, WIN_APP_ZIP, listConnections, macActivity, removeBrowser, stopOnMac,
  type ConnectedBrowser, type MacActivity,
} from '../../services/browserClip'
import BrowserRecordings from './BrowserRecordings'

// Connections → Browser: Captain for Chrome — how to put it in Chrome — and
// Captain for Mac (the same for any app on a Mac) and Captain for Windows (the same on a PC), with the browsers, Macs and PCs
// connected to this account (each holds a token of its own).

export interface BrowsersStatus {
  connected: number
}

function when(ts: string | null): string {
  if (!ts) return 'never'
  try { return new Date(ts).toLocaleString() } catch { return ts }
}

const ACTIONS: [string, string][] = [
  ['Handle it', 'the agent decides what is useful'],
  ['Summarize', 'gist, key points, what to act on'],
  ['Save to space', 'the whole page and its files, with notes'],
  ['Grab files', 'the documents it links to, downloaded and named'],
  ['Extract data', 'tables, prices, people and dates as CSV'],
  ['Dig deeper · Fact-check', 'beyond the page, with sources'],
  ['Draft a reply · Make tasks', 'what to send, what to do next'],
  ['Watch it · Remember', 'a daily check; facts kept for later'],
]

// A connected Mac or PC and its agents: whether it lends its hands, what an agent
// is doing there now, and Stop. Switching it on, answering for an app and letting
// a stopped agent again happen at that computer only.
function MacHandsLine({ id, pc, hands, onStop }: { id: string; pc: boolean; hands: MacActivity | null; onStop: (agent: string) => void }) {
  if (!hands) return null
  const kind = pc ? 'PC' : 'Mac'
  const mac = hands.macs.find((m) => m.id === id)
  if (!mac) {
    return (
      <div className="mt-0.5 text-[11px] text-zinc-500">
        Agents can't use this {kind} now — it lends its hands while {pc ? 'Captain for Windows' : 'Captain for Mac'} is open there with{' '}
        <b className="text-zinc-400">Settings › Hands › Agents can use this {kind}</b> switched on.
      </div>
    )
  }
  const now = hands.now.filter((a) => a.mac === mac.name)
  const last = hands.recent.find((a) => a.mac === mac.name)
  return (
    <div className="mt-1 space-y-1">
      <div className="flex items-center gap-1.5 text-[11px] text-emerald-600 dark:text-emerald-400">
        <Hand className="h-3 w-3" /> Your agents can use this {kind} — each app only after you say so there.
      </div>
      {mac.locked && (
        <div className="flex items-center gap-1.5 text-[11px] text-amber-600 dark:text-amber-400">
          <Lock className="h-3 w-3" /> Its screen is locked: nothing is read or worked there until you unlock it.
        </div>
      )}
      {now.map((a) => (
        <div key={a.slug + (a.doing || '')} className="flex items-center gap-2 text-[11px] text-zinc-300">
          <Loader2 className="h-3 w-3 animate-spin text-zinc-500" />
          <span className="min-w-0 truncate">
            <b>{a.agent}</b> — {a.paused ? 'paused: you are using the window' : a.doing}
          </span>
          <button
            onClick={() => onStop(a.slug)}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-red-600 dark:text-red-400 hover:bg-red-500/10"
          >
            <Square className="h-3 w-3" /> Stop
          </button>
        </div>
      ))}
      {now.length === 0 && mac.working && (
        <div className="flex items-center gap-2 text-[11px] text-zinc-400">
          <span className="min-w-0 truncate">
            An agent has a window of {mac.working.app || 'an app'} in hand{mac.working.paused ? ' (paused: you are using it)' : ''}.
          </span>
          <button
            onClick={() => onStop(mac.working!.agent)}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-red-600 dark:text-red-400 hover:bg-red-500/10"
          >
            <Square className="h-3 w-3" /> Stop
          </button>
        </div>
      )}
      {mac.stopped.length > 0 && (
        <div className="text-[11px] text-amber-600 dark:text-amber-400">
          Stopped there: {mac.stopped.join(', ')}. Only you let it again, at the {kind} (Settings › Hands).
        </div>
      )}
      {now.length === 0 && last && (
        <div className="text-[11px] text-zinc-500 truncate">
          Last: <b className="text-zinc-400">{last.agent}</b> — {last.ok ? last.says : (last.error || last.says)}
          {last.at ? ` · ${when(last.at)}` : ''}
        </div>
      )}
    </div>
  )
}

export default function BrowserConnection({ active = true, onStatus }: { active?: boolean; onStatus?: (s: BrowsersStatus) => void }) {
  const [browsers, setBrowsers] = useState<ConnectedBrowser[] | null>(null)
  const [macApp, setMacApp] = useState(false)
  const [extVersion, setExtVersion] = useState('')
  const [macVersion, setMacVersion] = useState('')
  const [macNotarized, setMacNotarized] = useState(false)
  const [winApp, setWinApp] = useState(false)
  const [winVersion, setWinVersion] = useState('')
  const [winSigned, setWinSigned] = useState('')
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)
  const [removing, setRemoving] = useState('')
  const [hands, setHands] = useState<MacActivity | null>(null)
  const deck = window.location.origin

  const load = useCallback(async () => {
    try {
      const { browsers: list, macApp: hasMac, extensionVersion, macAppVersion, macAppNotarized, winApp: hasWin, winAppVersion, winAppSigned } = await listConnections()
      setBrowsers(list)
      setMacApp(hasMac)
      setExtVersion(extensionVersion)
      setMacVersion(macAppVersion)
      setMacNotarized(macAppNotarized)
      setWinApp(hasWin)
      setWinVersion(winAppVersion)
      setWinSigned(winAppSigned)
      setError('')
      onStatus?.({ connected: list.length })
      // What a connected Mac does for the agents (a deck from before this has no such page).
      if (list.some((b) => b.kind === 'desktop')) setHands(await macActivity().catch(() => null))
      else setHands(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load browsers')
    }
  }, [onStatus])

  const stopAgent = async (mac: string, agent: string) => {
    try {
      await stopOnMac(mac, agent)
      await load()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not stop it')
    }
  }

  // A browser connects from another tab: the list follows while it shows
  // (faster while an agent is working a Mac, so Stop is at hand).
  const busy = !!hands && (hands.now.length > 0 || hands.macs.some((m) => m.working))
  useEffect(() => {
    load()
    if (!active) return
    const t = setInterval(load, busy ? 2500 : 10000)
    return () => clearInterval(t)
  }, [active, load, busy])

  const copy = () => {
    navigator.clipboard?.writeText(deck).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    }).catch(() => {})
  }

  const remove = async (b: ConnectedBrowser) => {
    const what = b.kind === 'desktop' ? 'send what is on its screen' : 'send pages'
    if (!confirm(`Disconnect “${b.name}”? It will need to be connected again to ${what}.`)) return
    setRemoving(b.id)
    try {
      await removeBrowser(b.id)
      await load()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not disconnect')
    }
    setRemoving('')
  }

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 overflow-hidden">
      <div className="flex items-center gap-3 px-5 py-4 border-b border-zinc-800">
        <div className="h-10 w-10 rounded-md bg-gradient-to-br from-violet-500/20 to-sky-500/20 border border-zinc-800 flex items-center justify-center">
          <Globe className="h-5 w-5 text-zinc-200" />
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="text-sm font-semibold text-zinc-100">Captain for Chrome</h3>
            {browsers && browsers.length > 0 && (
              <span className="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full border bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30">
                {browsers.length} connected
              </span>
            )}
          </div>
          <p className="text-xs text-zinc-500 mt-0.5">
            Send the page you're on to one of your agents — read in your own browser, signed in, with the files it links to.
            It lands in your <b className="text-zinc-300">web-clips</b> shared folder and in the agent's chat.
          </p>
        </div>
      </div>

      <div className="px-5 py-4 space-y-5">
        {error && (
          <div className="flex items-center gap-2 text-xs text-red-500 dark:text-red-400"><AlertCircle className="h-3.5 w-3.5" />{error}</div>
        )}

        <section className="space-y-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">Put it in Chrome</h4>
          <ol className="space-y-2 text-sm text-zinc-300 list-decimal pl-5">
            <li>
              <a
                href={EXTENSION_ZIP}
                download
                className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-100 hover:bg-zinc-700"
              >
                <Download className="h-3.5 w-3.5" /> Download the extension
              </a>
              {extVersion && <span className="text-zinc-500"> {extVersion}</span>}
              <span className="text-zinc-500"> and unzip it.</span>
            </li>
            <li>
              Open <code className="rounded bg-zinc-800 px-1 py-0.5 text-xs">chrome://extensions</code>, turn on <b>Developer mode</b>,
              press <b>Load unpacked</b> and pick the <code className="rounded bg-zinc-800 px-1 py-0.5 text-xs">captain-for-chrome</code> folder.
              Pin the Captain icon. (Edge, Brave and Arc take it too.)
            </li>
            <li>
              Click the icon, type this deck's address and approve the code that shows up here:
              <span className="mt-1.5 flex items-center gap-2">
                <code className="rounded bg-zinc-800 px-2 py-1 text-xs text-zinc-100">{deck}</code>
                <button onClick={copy} className="inline-flex items-center gap-1 text-xs text-violet-700 dark:text-violet-300 hover:underline">
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}{copied ? 'Copied' : 'Copy'}
                </button>
              </span>
            </li>
          </ol>
          <p className="text-xs text-zinc-500">Open it with the toolbar icon, <b>Alt+Shift+C</b>, or right-click a page, a selection, a link or a picture.</p>
        </section>

        <section className="space-y-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">What it asks your agent</h4>
          <ul className="grid gap-x-4 gap-y-1 sm:grid-cols-2 text-xs">
            {ACTIONS.map(([name, what]) => (
              <li key={name} className="text-zinc-400"><span className="text-zinc-200 font-medium">{name}</span> — {what}</li>
            ))}
          </ul>
          <p className="text-xs text-zinc-500">
            Each can be read as an investor, a buyer, a lawyer, a skeptic, a competitor, an engineer, a newcomer, your team — or your own angle.
          </p>
        </section>

        <p className="text-xs text-zinc-500">
          Your agents' web searches can run in this browser too, on Google, Bing, DuckDuckGo, Yahoo or Qwant, instead of
          Flight Deck's search service — pick one in <b className="text-zinc-300">Profile → Web searches</b> — and they can
          read pages here signed in as you, for LinkedIn, Facebook and other sites that turn Flight Deck away
          (<b className="text-zinc-300">Profile → Web pages</b>).
        </p>

        <BrowserRecordings active={active} />

        <section className="space-y-2 rounded-md border border-zinc-800 bg-zinc-950/40 px-4 py-3">
          <div className="flex items-center gap-2">
            <Monitor className="h-4 w-4 text-zinc-300" />
            <h4 className="text-sm font-semibold text-zinc-100">Captain for Mac</h4>
            <span className="text-[10px] uppercase tracking-wider text-zinc-500">any app, not just the browser</span>
          </div>
          <p className="text-xs text-zinc-400">
            A menu-bar app: hold <b className="text-zinc-200">fn</b> for a few seconds (or click its icon) and it reads what's on screen —
            the app's text through Accessibility, your selection first, what's under the pointer, a screenshot if you turn it on — and
            sends it, with what you type or say, to one of your agents. It lands in your <b className="text-zinc-300">screen-clips</b> shared
            folder and in the agent's chat; the answer can be pasted back where you were.
          </p>
          <ol className="space-y-1.5 text-sm text-zinc-300 list-decimal pl-5">
            <li>
              {macApp ? (
                <>
                  <a
                    href={MAC_APP_ZIP}
                    download
                    className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-100 hover:bg-zinc-700"
                  >
                    <Download className="h-3.5 w-3.5" /> Download Captain for Mac{macVersion ? ` ${macVersion}` : ''}
                  </a>
                  <span className="text-zinc-500"> — unzip it and move it to Applications.{' '}
                    {macNotarized
                      ? <>It is signed and notarized: macOS opens it like any app.</>
                      : <>This copy isn't notarized: if macOS won't open it, go to System Settings → Privacy &amp; Security and press <b>Open Anyway</b>.</>}
                  </span>
                </>
              ) : (
                <span className="text-zinc-400">
                  This deck has no build of it yet — on a Mac, run{' '}
                  <code className="rounded bg-zinc-800 px-1 py-0.5 text-xs">captain-for-mac/build.sh</code> in the Captain checkout.
                </span>
              )}
            </li>
            <li>Open it, allow <b>Accessibility</b> (and Screen Recording or the microphone if you want them), type this deck's address, press <b>Connect</b> and approve the code here.</li>
          </ol>
        </section>

        <section className="space-y-2 rounded-md border border-zinc-800 bg-zinc-950/40 px-4 py-3">
          <div className="flex items-center gap-2">
            <Monitor className="h-4 w-4 text-zinc-300" />
            <h4 className="text-sm font-semibold text-zinc-100">Captain for Windows</h4>
            <span className="text-[10px] uppercase tracking-wider text-zinc-500">the same on a PC</span>
          </div>
          <p className="text-xs text-zinc-400">
            An app by the clock: hold its key for a moment (or click its icon) and it reads what's on screen — the app's text through
            UI Automation, your selection first, what's under the pointer, a screenshot if you turn it on — and sends it, with what you
            type or say, to one of your agents. Agents can work the PC's apps while you lend it, and it can go live to Twitch, YouTube,
            Facebook or an address of your own.
          </p>
          <ol className="space-y-1.5 text-sm text-zinc-300 list-decimal pl-5">
            <li>
              {winApp ? (
                <>
                  <a
                    href={WIN_APP_ZIP}
                    download
                    className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-100 hover:bg-zinc-700"
                  >
                    <Download className="h-3.5 w-3.5" /> Download Captain for Windows{winVersion ? ` ${winVersion}` : ''}
                  </a>
                  <span className="text-zinc-500"> — unzip it anywhere you like and open <b>Captain for Windows.exe</b>; nothing is installed.{' '}
                    {winSigned
                      ? <>It is signed by {winSigned}.</>
                      : <>This copy isn't signed with a certificate Windows trusts: SmartScreen may warn before it opens — choose <b>More info</b> → <b>Run anyway</b> only if it came from this deck.</>}
                  </span>
                </>
              ) : (
                <span className="text-zinc-400">
                  This deck has no build of it yet — on a PC, run{' '}
                  <code className="rounded bg-zinc-800 px-1 py-0.5 text-xs">captain-for-windows/build.ps1</code> in the Captain checkout.
                </span>
              )}
            </li>
            <li>Open it, type this deck's address in its Settings, press <b>Connect</b> and approve the code here.</li>
          </ol>
        </section>

        <section className="space-y-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">Connected browsers, Macs and PCs</h4>
          {browsers === null ? (
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Loader2 className="h-3.5 w-3.5 animate-spin" />Loading…</div>
          ) : browsers.length === 0 ? (
            <p className="text-xs text-zinc-500">None yet.</p>
          ) : (
            <ul className="divide-y divide-zinc-800 rounded-md border border-zinc-800">
              {browsers.map((b) => (
                <li key={b.id} className="flex items-center gap-3 px-3 py-2">
                  {b.kind === 'desktop'
                    ? <Monitor className="h-4 w-4 text-zinc-500 shrink-0" />
                    : <Globe className="h-4 w-4 text-zinc-500 shrink-0" />}
                  <div className="min-w-0 flex-1">
                    <div className="text-sm text-zinc-200 truncate">{b.name}</div>
                    <div className="text-[11px] text-zinc-500">
                      Connected {when(b.created_at)} · last used {when(b.last_used_at)}
                      {b.version ? ` · ${b.kind !== 'desktop' ? 'extension' : b.os === 'windows' ? 'Captain for Windows' : 'Captain for Mac'} ${b.version}` : ''}
                    </div>
                    {b.kind === 'desktop' && <MacHandsLine id={b.id} pc={b.os === 'windows'} hands={hands} onStop={(agent) => stopAgent(b.id, agent)} />}
                    {b.kind === 'desktop' && b.os === 'windows' && b.version_state === 'update' && (
                      <div className="mt-0.5 text-[11px] text-amber-600 dark:text-amber-400">
                        Version {winVersion} is ready —{' '}
                        <a href={WIN_APP_ZIP} download className="underline hover:no-underline">download it</a>, quit Captain on that PC,
                        unzip the new one in place of the old one and open it. The app says so too, in its menu.
                      </div>
                    )}
                    {b.kind === 'desktop' && b.os === 'windows' && b.version_state === 'ahead' && (
                      <div className="mt-0.5 text-[11px] text-amber-600 dark:text-amber-400">
                        Newer than this Flight Deck's copy ({winVersion}) — some things may not work until Flight Deck is updated.
                      </div>
                    )}
                    {b.kind === 'desktop' && b.os !== 'windows' && b.version_state === 'update' && (
                      <div className="mt-0.5 text-[11px] text-amber-600 dark:text-amber-400">
                        Version {macVersion} is ready —{' '}
                        <a href={MAC_APP_ZIP} download className="underline hover:no-underline">download it</a>, quit Captain on that Mac,
                        put the new app in Applications in place of the old one and open it. The app says so too, in its menu.
                      </div>
                    )}
                    {b.kind === 'desktop' && b.os !== 'windows' && b.version_state === 'ahead' && (
                      <div className="mt-0.5 text-[11px] text-amber-600 dark:text-amber-400">
                        Newer than this Flight Deck's copy ({macVersion}) — some things may not work until Flight Deck is updated.
                      </div>
                    )}
                    {b.kind !== 'desktop' && b.version_state === 'update' && (
                      <div className="mt-0.5 text-[11px] text-amber-600 dark:text-amber-400">
                        Version {extVersion} is ready —{' '}
                        <a href={EXTENSION_ZIP} download className="underline hover:no-underline">download it</a>, unzip it over the
                        folder this browser loaded, then reload the extension.
                      </div>
                    )}
                    {b.kind !== 'desktop' && b.version_state === 'ahead' && (
                      <div className="mt-0.5 text-[11px] text-amber-600 dark:text-amber-400">
                        Newer than this Flight Deck's copy ({extVersion}) — some things may not work until Flight Deck is updated.
                      </div>
                    )}
                  </div>
                  <button
                    onClick={() => remove(b)}
                    disabled={removing === b.id}
                    className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-red-600 dark:text-red-400 hover:bg-red-500/10 disabled:opacity-50"
                  >
                    {removing === b.id ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Trash2 className="h-3.5 w-3.5" />}
                    Disconnect
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  )
}
