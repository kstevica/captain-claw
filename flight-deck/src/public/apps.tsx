// Apps the agent's owner made for visitors (agent_apps.py): listed in the
// header, the empty chat and the menu; one runs in a sheet over the chat
// (full screen on a phone), in a sandboxed frame whose only way out is the
// bridge (utils/appBridge.ts). Its records are the visitor's own rows in the
// app's table on the agent; captain.send puts a message in the chat.

import { useEffect, useRef, useState } from 'react'
import { create } from 'zustand'
import { ChevronRight, LayoutGrid, X } from 'lucide-react'
import {
  CONTAINED_SANDBOX, FRAME_SANDBOX, attachBridge, frameSrc, newNonce, type AppHandlers,
} from '../utils/appBridge'
import {
  EMBED, addAppRecords, appRecords, deleteAppRecord, listApps, openApp, updateAppRecord,
  type ApiError, type OpenedApp, type PageApp,
} from './api'
import { flash, freshToken, send, useStore } from './store'
import { Spinner } from './ui'

interface Running extends OpenedApp { nonce: string }

interface AppsState {
  apps: PageApp[] | null
  running: Running | null
  opening: string
}

export const useApps = create<AppsState>(() => ({ apps: null, running: null, opening: '' }))

let loading: Promise<void> | null = null
let loadedAt = 0
const FRESH_MS = 3000

export function loadApps(force = false): Promise<void> {
  if (loading && !force) return loading
  loading = (async () => {
    try {
      useApps.setState({ apps: (await listApps(await freshToken())).apps })
      loadedAt = Date.now()
    } catch {
      useApps.setState((s) => ({ apps: s.apps ?? [] }))
    } finally {
      loading = null
    }
  })()
  return loading
}

/** Lists the apps again, unless a list is on its way or came a moment ago. */
function refreshApps(): void {
  if (loading || Date.now() - loadedAt < FRESH_MS) return
  void loadApps(true)
}

// Every connection (the first, a reconnect, another chat) lists the apps
// again: the owner may have added, changed or closed one in the meantime.
useStore.subscribe((s, prev) => {
  if (s.conn === 'open' && prev.conn !== 'open' && s.me) refreshApps()
})

function problem(e: unknown, fallback: string): string {
  const err = e as ApiError
  if (err?.status === 404) return 'This app isn’t available any more.'
  return err?.message || fallback
}

export async function startApp(id: string): Promise<void> {
  if (useApps.getState().opening) return
  useApps.setState({ opening: id })
  try {
    const opened = await openApp(await freshToken(), id)
    useApps.setState({ running: { ...opened, nonce: newNonce() } })
  } catch (e) {
    flash(problem(e, 'Couldn’t open that app.'))
    if ((e as ApiError)?.status === 404) void loadApps(true)
  } finally {
    useApps.setState({ opening: '' })
  }
}

export function closeApp(): void {
  useApps.setState({ running: null })
}

function AppIcon({ app, size = 36 }: { app: PageApp; size?: number }) {
  return (
    <span className="flex shrink-0 items-center justify-center rounded-xl bg-pub-accent-soft text-pub-accent-text"
      style={{ width: size, height: size, fontSize: Math.round(size * 0.5) }} aria-hidden="true">
      {app.icon || <LayoutGrid size={Math.round(size * 0.48)} />}
    </span>
  )
}

function usePageApps(): PageApp[] {
  const signedIn = useStore((s) => !!s.me)
  const apps = useApps((s) => s.apps)
  useEffect(() => { if (signedIn) refreshApps() }, [signedIn])
  return apps || []
}

/** The header's Apps button: a short list under it. */
// In a bubble on another website: an app's frame allows only the deck around
// it (agent_apps.py), so apps wait for the full page.
const NO_APPS: PageApp[] = []

export function AppsButton() {
  const all = usePageApps()
  const apps = EMBED ? NO_APPS : all
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement | null>(null)
  useEffect(() => {
    if (!open) return
    const onDown = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false) }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    window.addEventListener('pointerdown', onDown)
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('pointerdown', onDown); window.removeEventListener('keydown', onKey) }
  }, [open])
  if (!apps.length) return null
  const only = apps.length === 1 ? apps[0] : null
  return (
    <div ref={box} className="relative">
      <button type="button" onClick={() => (only ? void startApp(only.id) : setOpen((v) => !v))}
        className="pub-icon-btn text-pub-soft hover:bg-pub-hover hover:text-pub-ink"
        aria-label={only ? `Open ${only.name}` : 'Apps'} title={only ? only.name : 'Apps'}
        aria-haspopup={only ? undefined : 'menu'} aria-expanded={only ? undefined : open}>
        <LayoutGrid size={19} />
      </button>
      {open && (
        <div role="menu" className="pub-rise absolute right-0 top-11 z-30 w-72 overflow-hidden rounded-2xl bg-pub-surface p-1.5 shadow-2xl ring-1 ring-pub-line">
          {apps.map((a) => (
            <button key={a.id} type="button" role="menuitem" onClick={() => { setOpen(false); void startApp(a.id) }}
              className="flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left hover:bg-pub-hover">
              <AppIcon app={a} size={34} />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[14px] font-medium text-pub-ink">{a.name}</span>
                {a.description && <span className="block truncate text-[12px] text-pub-faint">{a.description}</span>}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

/** Cards under the welcome, in an empty chat. */
export function AppCards() {
  const all = usePageApps()
  const apps = EMBED ? NO_APPS : all
  const opening = useApps((s) => s.opening)
  if (!apps.length) return null
  return (
    <div className="mt-6 w-full max-w-2xl">
      <p className="mb-2 text-left text-xs font-semibold uppercase tracking-[0.08em] text-pub-faint">Apps</p>
      <div className="grid gap-2.5 sm:grid-cols-2">
        {apps.map((a, i) => (
          <button key={a.id} type="button" onClick={() => void startApp(a.id)} disabled={!!opening}
            className="pub-rise flex items-center gap-3 rounded-2xl bg-pub-surface p-3.5 text-left shadow-sm ring-1 ring-pub-line transition hover:-translate-y-0.5 hover:shadow-[var(--pub-shadow)] hover:ring-pub-accent/40 disabled:opacity-60"
            style={{ animationDelay: `${200 + i * 50}ms` }}>
            <AppIcon app={a} size={40} />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[14px] font-medium text-pub-ink">{a.name}</span>
              {a.description && <span className="line-clamp-2 text-[12px] leading-snug text-pub-soft">{a.description}</span>}
            </span>
            {opening === a.id ? <Spinner /> : <ChevronRight size={16} className="text-pub-faint" aria-hidden="true" />}
          </button>
        ))}
      </div>
    </div>
  )
}

/** The menu's list. */
export function AppsList({ onOpen }: { onOpen: () => void }) {
  const apps = usePageApps()
  if (!apps.length) return null
  return (
    <ul className="-mx-2 space-y-0.5">
      {apps.map((a) => (
        <li key={a.id}>
          <button type="button" onClick={() => { onOpen(); void startApp(a.id) }}
            className="flex w-full items-center gap-3 rounded-2xl px-2 py-1.5 text-left hover:bg-pub-hover">
            <AppIcon app={a} />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[13px] font-medium text-pub-ink">{a.name}</span>
              {a.description && <span className="block truncate text-[11px] text-pub-faint">{a.description}</span>}
            </span>
            <ChevronRight size={16} className="text-pub-faint" aria-hidden="true" />
          </button>
        </li>
      ))}
    </ul>
  )
}

function handlers(run: Running): AppHandlers {
  const id = run.app.id
  const fail = (e: unknown): never => { throw new Error(problem(e, 'That didn’t work')) }
  return {
    me: async () => ({ name: useStore.getState().me?.name || '', kind: 'visitor' }),
    list: async (o) => {
      try { return await appRecords(await freshToken(), id, o.limit ?? 100, o.offset ?? 0, o.order ?? 'newest') } catch (e) { return fail(e) }
    },
    save: async (rows) => {
      try { return (await addAppRecords(await freshToken(), id, rows)).rows } catch (e) { return fail(e) }
    },
    update: async (rid, values) => {
      try { return (await updateAppRecord(await freshToken(), id, rid, values)).row } catch (e) { return fail(e) }
    },
    remove: async (rid) => {
      try { await deleteAppRecord(await freshToken(), id, rid); return true } catch (e) { return fail(e) }
    },
    send: async (text) => {
      if (!run.app.chat) throw new Error('This app can’t write in the chat.')
      if (useStore.getState().busy) throw new Error('The agent is still answering. Try again in a moment.')
      if (!send(text, [], run.app.name)) throw new Error('Couldn’t send that to the chat.')
      closeApp()
      return true
    },
    close: closeApp,
  }
}

/** The running app, over the chat. */
export function AppRunner() {
  const run = useApps((s) => s.running)
  const title = useStore((s) => s.page?.title || 'the agent')
  const trusted = useStore((s) => s.page?.trusted !== false)
  const frame = useRef<HTMLIFrameElement | null>(null)
  const panel = useRef<HTMLDivElement | null>(null)
  const [loaded, setLoaded] = useState(false)

  useEffect(() => {
    if (!run || !frame.current) return
    setLoaded(false)
    return attachBridge(frame.current, run.nonce, handlers(run))
  }, [run])

  useEffect(() => {
    if (!run) return
    const prev = document.activeElement as HTMLElement | null
    panel.current?.focus()
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); closeApp() } }
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('keydown', onKey); prev?.focus?.() }
  }, [run])

  if (!run) return null
  return (
    <div className="pub-fade fixed inset-0 z-50 flex items-stretch justify-center bg-black/40 backdrop-blur-[2px] sm:items-center sm:p-6"
      role="dialog" aria-modal="true" aria-label={run.app.name}
      onClick={(e) => { if (e.target === e.currentTarget) closeApp() }}>
      <div ref={panel} tabIndex={-1}
        className="pub-rise flex w-full max-w-5xl flex-col overflow-hidden bg-pub-surface shadow-2xl outline-none sm:h-[88vh] sm:rounded-[28px]">
        <div className="flex items-center gap-3 border-b border-pub-line px-4 pt-[max(.75rem,env(safe-area-inset-top))] pb-3 sm:px-5 sm:pt-4">
          <AppIcon app={run.app} />
          <div className="min-w-0 flex-1">
            <div className="truncate text-[15px] font-semibold text-pub-ink">{run.app.name}</div>
            <div className="truncate text-xs text-pub-faint">What you save here is kept for you by {title}</div>
          </div>
          <button type="button" onClick={closeApp} className="pub-icon-btn text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="Close app">
            <X size={20} />
          </button>
        </div>
        <div className="relative min-h-0 flex-1 bg-pub-surface">
          {!loaded && (
            <div className="absolute inset-0 flex items-center justify-center bg-pub-surface"><Spinner /></div>
          )}
          <iframe ref={frame} key={run.nonce} title={run.app.name} src={frameSrc(run.url, run.nonce)}
            sandbox={trusted ? FRAME_SANDBOX : CONTAINED_SANDBOX} allow="" referrerPolicy="no-referrer" onLoad={() => setLoaded(true)}
            className="h-full w-full border-0" data-testid="app-frame" />
        </div>
      </div>
    </div>
  )
}
