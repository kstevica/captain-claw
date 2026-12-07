// Captain for Chrome on the public page: the menu's section (get it, connect
// it to this page, the browsers connected) and the approval a browser asks
// for when it connects (#connect-browser=<code>, opened by the extension).

import { useEffect, useState } from 'react'
import { Copy, Download, Puzzle, Unplug } from 'lucide-react'
import * as api from './api'
import { flash, freshToken, useStore } from './store'
import { GhostButton, PrimaryButton, Spinner } from './ui'

const PAIR_HASH = /(?:^#|&)connect-browser=([^&]+)/

function pageLink(): string {
  return `${window.location.origin}/a/${api.SLUG}`
}

function ago(iso: string): string {
  const t = Date.parse(iso)
  if (!Number.isFinite(t)) return ''
  const s = Math.max(0, (Date.now() - t) / 1000)
  if (s < 120) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  const d = Math.floor(s / 86400)
  return d === 1 ? 'yesterday' : `${d} days ago`
}

async function copyLink(): Promise<void> {
  try {
    await navigator.clipboard.writeText(pageLink())
    flash('Link copied — paste it in Captain for Chrome.')
  } catch {
    flash(pageLink())
  }
}

function BrowserRow({ b, onGone }: { b: api.VisitorBrowser; onGone: () => void }) {
  const [confirm, setConfirm] = useState(false)
  const [working, setWorking] = useState(false)
  const remove = async () => {
    if (!confirm) { setConfirm(true); setTimeout(() => setConfirm(false), 3000); return }
    setWorking(true)
    try {
      await api.removeBrowser(await freshToken(), b.id)
      flash(`${b.name} is disconnected.`)
      onGone()
    } catch (e) {
      flash((e as Error).message || 'Couldn’t disconnect it.')
      setWorking(false)
    }
  }
  const used = ago(b.last_used_at || b.created_at)
  return (
    <li className="flex items-center gap-3 rounded-2xl px-2 py-1.5 hover:bg-pub-hover">
      <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-pub-raised text-pub-accent-text">
        <Puzzle size={17} aria-hidden="true" />
      </span>
      <div className="min-w-0 flex-1">
        <div className="truncate text-[13px] font-medium text-pub-ink">{b.name}</div>
        <div className="text-[11px] text-pub-faint">
          {b.here ? 'Connected' : 'Connected to another page'}{used ? ` · used ${used}` : ''}
        </div>
      </div>
      <button type="button" onClick={() => void remove()} disabled={working}
        className={`pub-icon-btn h-8 w-8 ${confirm ? 'bg-pub-danger/12 text-pub-danger' : 'text-pub-faint hover:bg-pub-raised hover:text-pub-ink'}`}
        aria-label={confirm ? `Confirm: disconnect ${b.name}` : `Disconnect ${b.name}`} title={confirm ? 'Click again to disconnect' : 'Disconnect'}>
        {working ? <Spinner size={14} /> : <Unplug size={15} />}
      </button>
    </li>
  )
}

/** The menu's section: what it does, how to get it, the browsers connected. */
export function BrowserSection() {
  const title = useStore((s) => s.page?.title || 'the agent')
  // The owner's preview shows the steps; it never asks Flight Deck.
  const [state, setState] = useState<{ browsers: api.VisitorBrowser[]; download: boolean; firefox?: { version: string } } | null>(
    () => (api.PREVIEW ? { browsers: [], download: true, firefox: { version: 'preview' } } : null))
  const [failed, setFailed] = useState(false)

  const [tick, setTick] = useState(0)   // asked again after a browser is disconnected

  useEffect(() => {
    if (api.PREVIEW) return
    let live = true
    void (async () => {
      try {
        const r = await api.listBrowsers(await freshToken())
        if (!live) return
        setState({ browsers: r.browsers, download: r.download, firefox: r.firefox })
        setFailed(false)
      } catch {
        if (live) setFailed(true)
      }
    })()
    return () => { live = false }
  }, [tick])

  const connected = state?.browsers || []
  // In Firefox: the build Mozilla signed, when this deck has one.
  const firefox = api.IN_FIREFOX ? (state?.firefox?.version || '') : ''
  const word = api.IN_FIREFOX ? 'Firefox' : 'Chrome'
  return (
    <section className="px-5 py-4">
      <h2 className="mb-2.5 text-xs font-semibold uppercase tracking-[0.08em] text-pub-faint">Captain for {word}</h2>
      <p className="text-[13px] leading-relaxed text-pub-soft">
        Send any web page to {title} from your browser: summarize it, ask about it, pull out its data. It goes into
        your conversation here, with your allowance.
      </p>
      <p className="mt-2 text-[13px] leading-relaxed text-pub-soft">
        When a site won’t open for {title} (a bot check, a sign-in), you can let it open the page in your {word}:
        turn on <span className="font-medium text-pub-ink">Let {title} use this browser</span> in Captain’s panel. It
        works in tabs of its own while you watch, and you can stop it any time.
      </p>
      {connected.length > 0 && (
        <ul className="-mx-2 mt-3 space-y-0.5">
          {connected.map((b) => <BrowserRow key={b.id} b={b} onGone={() => setTick((t) => t + 1)} />)}
        </ul>
      )}
      {state && !connected.length && api.IN_FIREFOX && (
        <ol className="mt-3 list-decimal space-y-1.5 pl-5 text-[13px] leading-relaxed text-pub-soft marker:text-pub-faint">
          <li>
            {firefox
              ? <>Press Install: Firefox asks you to let this site install it, then to add it.</>
              : <>Get Captain for Firefox from the person who runs this page.</>}
          </li>
          <li>Click its icon on the toolbar, paste this page’s link and press Connect.</li>
          <li>Approve it here when this page asks.</li>
        </ol>
      )}
      {state && !connected.length && !api.IN_FIREFOX && (
        <ol className="mt-3 list-decimal space-y-1.5 pl-5 text-[13px] leading-relaxed text-pub-soft marker:text-pub-faint">
          <li>
            {state.download
              ? <>Download it and unzip it.</>
              : <>Get Captain for Chrome from the person who runs this page.</>}
          </li>
          <li>In Chrome, open <span className="font-medium text-pub-ink">chrome://extensions</span>, turn on Developer mode, and choose <span className="font-medium text-pub-ink">Load unpacked</span> with the unzipped folder.</li>
          <li>Open its panel, paste this page’s link and press Connect.</li>
          <li>Approve it here when this page asks.</li>
        </ol>
      )}
      {failed && <p className="mt-3 text-[13px] text-pub-faint">Couldn’t check your connected browsers right now.</p>}
      <div className="mt-3 flex flex-wrap gap-2">
        {firefox && (
          <a href={api.PREVIEW ? undefined : api.FIREFOX_XPI} aria-disabled={api.PREVIEW || undefined}
            onClick={(e) => { if (api.PREVIEW) { e.preventDefault(); flash(api.PREVIEW_MESSAGE) } }}
            className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-pub-raised px-3 text-[13px] font-medium text-pub-ink hover:bg-pub-hover">
            <Download size={14} aria-hidden="true" /> Install
          </a>
        )}
        {state?.download && !api.IN_FIREFOX && (
          <a href={api.PREVIEW ? undefined : api.EXTENSION_ZIP} download aria-disabled={api.PREVIEW || undefined}
            onClick={(e) => { if (api.PREVIEW) { e.preventDefault(); flash(api.PREVIEW_MESSAGE) } }}
            className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-pub-raised px-3 text-[13px] font-medium text-pub-ink hover:bg-pub-hover">
            <Download size={14} aria-hidden="true" /> Download
          </a>
        )}
        <button type="button" onClick={() => void copyLink()}
          className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-pub-raised px-3 text-[13px] font-medium text-pub-ink hover:bg-pub-hover">
          <Copy size={14} aria-hidden="true" /> Copy this page’s link
        </button>
      </div>
    </section>
  )
}

function readPairCode(): string {
  const m = window.location.hash.match(PAIR_HASH)
  if (!m) return ''
  try { return decodeURIComponent(m[1]) } catch { return m[1] }
}

function forgetPairCode(): void {
  const rest = window.location.hash.replace(PAIR_HASH, '').replace(/^#&?/, '')
  history.replaceState(null, '', window.location.pathname + window.location.search + (rest ? `#${rest}` : ''))
}

/** A browser asking to connect to this page: the visitor checks its code and approves. */
export function BrowserConnect() {
  const title = useStore((s) => s.page?.title || 'the agent')
  const [code, setCode] = useState(() => (api.PREVIEW ? '' : readPairCode()))
  const [pair, setPair] = useState<api.BrowserPair | null>(null)
  const [busy, setBusy] = useState<'' | 'yes' | 'no'>('')

  useEffect(() => {
    const onHash = () => { if (!api.PREVIEW) setCode(readPairCode()) }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    if (!code) return
    let live = true
    void (async () => {
      try {
        const got = await api.browserPair(await freshToken(), code)
        if (live) setPair(got)
      } catch (e) {
        if (!live) return
        const err = e as api.ApiError
        flash(err.status === 404 ? 'That connection code has expired — connect again from Captain for Chrome.' : err.message)
        forgetPairCode()
        setCode('')
      }
    })()
    return () => { live = false }
  }, [code])

  const decide = async (approve: boolean) => {
    if (!pair) return
    setBusy(approve ? 'yes' : 'no')
    try {
      await api.decideBrowser(await freshToken(), pair.code, approve)
      flash(approve ? `Connected — send pages from Captain for Chrome to ${title}.` : 'Not connected.')
    } catch (e) {
      flash((e as Error).message || 'Couldn’t do that.')
    }
    forgetPairCode()
    setPair(null)
    setCode('')
    setBusy('')
  }

  useEffect(() => {
    if (!pair) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) { e.preventDefault(); void decide(false) } }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  if (!pair) return null
  return (
    <div className="pub-fade fixed inset-0 z-50 flex items-end justify-center bg-black/40 p-4 backdrop-blur-[2px] sm:items-center"
      role="dialog" aria-modal="true" aria-labelledby="connect-browser-title">
      <div className="pub-rise w-full max-w-sm rounded-[28px] bg-pub-surface p-6 shadow-2xl">
        <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-pub-accent-soft text-pub-accent-text">
          <Puzzle size={22} aria-hidden="true" />
        </span>
        <h2 id="connect-browser-title" className="mt-4 text-lg font-semibold text-pub-ink">Connect Captain for Chrome?</h2>
        <p className="mt-1.5 text-[14px] leading-relaxed text-pub-soft">
          <span className="font-medium text-pub-ink">{pair.browser}</span> wants to send pages to your conversations
          with {title}. Connect it only if Captain for Chrome shows this code:
        </p>
        <div className="mt-4 rounded-2xl bg-pub-raised py-3 text-center font-mono text-2xl font-semibold tracking-[0.12em] text-pub-ink">
          {pair.code}
        </div>
        {!pair.same_network && (
          <p className="mt-3 text-[13px] leading-relaxed text-pub-warn">
            It asked from another network than this page. If you didn’t just press Connect in Captain for Chrome, choose Not now.
          </p>
        )}
        <div className="mt-5 flex flex-col gap-2">
          <PrimaryButton busy={busy === 'yes'} disabled={!!busy} onClick={() => void decide(true)} autoFocus>Connect</PrimaryButton>
          <GhostButton disabled={!!busy} onClick={() => void decide(false)}>Not now</GhostButton>
        </div>
      </div>
    </div>
  )
}
