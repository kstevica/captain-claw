import { create } from 'zustand'
import { useUIStore } from './uiStore'
import { useAuthStore } from './authStore'
import type { ViewMode } from '../types'
import { USERS_TAB_KEY, type UsersTab } from '../components/admin/deckConfig'
import { ADMIN_TAB_KEY } from '../services/sharedIntegrations'
import { isAppShell, isKioskOnly } from '../services/desktopShell'
import { hasTierSets } from '../services/tierConfig'
import { listProcesses, listContainers } from '../services/docker'
import { isManagedProcess } from '../utils/managedAgents'

// The Admin console (layoutMode 'console'): the deck's admin work on pages of
// its own — no chat, no agent desktop. Each page has an address,
// <deck>/console/<page>, so a link (or a desktop app) can open it straight
// away, and Back / Forward move between pages.

export type ConsolePage = 'overview' | 'models' | 'archetypes' | 'connections' | 'network' | 'users' | 'activity' | 'usage' | 'audit' | 'updates' | 'settings'
  // A serving deck's own (serving_lessons.py, serving_releases.py).
  | 'lessons' | 'releases'
  // A deck with public agents (FD_PUBLIC_AGENTS).
  | 'public' | 'creators'

export const CONSOLE_PAGES: ConsolePage[] = ['overview', 'models', 'archetypes', 'connections', 'network', 'users', 'activity', 'usage', 'audit', 'updates', 'settings', 'lessons', 'releases', 'public', 'creators']

export const CONSOLE_PATH = '/console'

// The page this browser had open last — a per-viewer convenience only.
const LAST_PAGE_KEY = 'fd:console-page'

/** The console page an address asks for, or null when it isn't a console address. */
export function pageFromPath(path: string): ConsolePage | null {
  if (path !== CONSOLE_PATH && !path.startsWith(`${CONSOLE_PATH}/`)) return null
  const p = path.slice(CONSOLE_PATH.length + 1).split('/')[0] as ConsolePage
  return CONSOLE_PAGES.includes(p) ? p : 'overview'
}

function lastPage(): ConsolePage {
  try {
    const p = localStorage.getItem(LAST_PAGE_KEY) as ConsolePage | null
    if (p && CONSOLE_PAGES.includes(p)) return p
  } catch { /* storage blocked */ }
  return 'overview'
}

function remember(page: ConsolePage) {
  try { localStorage.setItem(LAST_PAGE_KEY, page) } catch { /* storage blocked */ }
}

/** Where a page should open when another page sends you there. */
export interface ConsoleIntent {
  usersTab?: UsersTab
  connection?: string
  // Models: open "New tier set" straight away (no tier set exists yet).
  createSet?: boolean
}

interface ConsoleStore {
  page: ConsolePage
  // The console was asked for — the address bar (<deck>/console…), a sign-in,
  // a click: it shows for an admin whatever layout their saved settings bring.
  requested: boolean
  intent: ConsoleIntent
  // ConsoleLayout is on screen (not merely the saved layout).
  shown: boolean
  go: (page: ConsolePage, intent?: ConsoleIntent) => void
  /** A page took its intent: don't apply it again on the next visit. */
  takeIntent: () => ConsoleIntent
}

const initialPage = pageFromPath(window.location.pathname)

export const useConsoleStore = create<ConsoleStore>((set, get) => ({
  page: initialPage ?? lastPage(),
  requested: initialPage !== null,
  intent: {},
  shown: false,

  go: (page, intent = {}) => {
    remember(page)
    if (window.location.pathname !== `${CONSOLE_PATH}/${page}`) {
      window.history.pushState(null, '', `${CONSOLE_PATH}/${page}`)
    }
    set({ page, intent })
  },
  takeIntent: () => {
    const intent = get().intent
    if (intent.usersTab || intent.connection || intent.createSet) set({ intent: {} })
    return intent
  },
}))

/** Who may use the console: a signed-in admin, or on a deck without sign-in
 *  (the desktop app) whoever runs it — the server treats them as its admin. */
export function selectConsoleAdmin(s: ReturnType<typeof useAuthStore.getState>): boolean {
  return s.authEnabled === false || (s.authEnabled === true && s.user?.role === 'admin')
}

/** Who gets the console: an admin (selectConsoleAdmin), or on a serving deck
 *  anyone signed in — a served agent's manager is no admin there, and the
 *  console's Lessons page is their way to review what users taught it. */
export function selectConsoleOpen(s: ReturnType<typeof useAuthStore.getState>): boolean {
  return selectConsoleAdmin(s) || (s.serving && s.authEnabled === true && !!s.user)
}

/** Open the Admin console (admins only — App falls back to the usual layout otherwise). */
export function openConsole(page?: ConsolePage, intent?: ConsoleIntent) {
  useConsoleStore.setState({ requested: true })
  useUIStore.getState().setLayoutMode('console')
  useConsoleStore.getState().go(page ?? useConsoleStore.getState().page, intent)
}

/** Back to Flight Deck's full layout, optionally on one of its pages. */
export function leaveConsole(view?: ViewMode) {
  useConsoleStore.setState({ requested: false })
  useAuthStore.getState().setAdminStartPending(false)   // their choice beats the sign-in landing
  if (pageFromPath(window.location.pathname)) window.history.pushState(null, '', '/')
  useUIStore.getState().setLayoutMode('full')
  if (view) useUIStore.getState().setView(view)
}

// ── The apps (desktop, Android): the Admin console or the users' kiosk, nothing else ──

// Set once per desktop-app window: a reload is not a new launch.
const LAUNCHED_KEY = 'fd:desktop-launched'

/** The page an admin with nothing set up should land on: Models, until a tier set exists. */
export function consoleHome(): ConsolePage {
  // A serving deck has no models or overview to set up: its releases.
  if (useAuthStore.getState().serving) return 'releases'
  return hasTierSets() ? 'overview' : 'models'
}

// The user's own agents — what the users' kiosk would list (not the workers
// Flight Deck runs for team runs). 0 when they can't be read in time.
async function ownAgentCount(): Promise<number> {
  // Each listing on its own clock: a slow one must not drop the other's count.
  const within = (p: Promise<number>) =>
    Promise.race([p.catch(() => 0), new Promise<number>((resolve) => setTimeout(() => resolve(0), 4000))])
  const [p, c] = await Promise.all([
    within(listProcesses().then((ps) => ps.filter((x) => !isManagedProcess(x)).length)),
    within(listContainers().then((cs) => cs.length)),
  ])
  return p + c
}

/**
 * Where the app (desktop or Android) opens for an admin. A launch (or a sign-in): the
 * users' kiosk when there are agents to work with, else the Admin console —
 * on Models while no tier set exists. A reload keeps the view it had.
 */
export async function startDesktop({ signedIn = false }: { signedIn?: boolean } = {}): Promise<void> {
  let launched = false
  try { launched = sessionStorage.getItem(LAUNCHED_KEY) === '1' } catch { /* storage blocked */ }
  if (launched && !signedIn) {
    if (!useAuthStore.getState().kioskView) useConsoleStore.setState({ requested: true })
    return
  }
  try { sessionStorage.setItem(LAUNCHED_KEY, '1') } catch { /* storage blocked */ }
  const viewBefore = [useAuthStore.getState().kioskView, useConsoleStore.getState().page].join()
  const agents = await ownAgentCount()
  // They picked a view while it counted: their choice beats the landing.
  if ([useAuthStore.getState().kioskView, useConsoleStore.getState().page].join() !== viewBefore) return
  if (agents > 0) {
    useConsoleStore.setState({ requested: false })
    useAuthStore.getState().setKioskView(true)
    return
  }
  useAuthStore.getState().setKioskView(false)
  useConsoleStore.setState({ requested: true, page: consoleHome() })
}

/** Admin | User → User: the kiosk exactly as a locked user gets it. */
export function enterKioskView() {
  useConsoleStore.setState({ requested: false })
  if (pageFromPath(window.location.pathname)) window.history.pushState(null, '', '/')
  // A browser tab: the saved layout is what keeps them here (syncBrowserKioskView).
  const ui = useUIStore.getState()
  if (!isAppShell() && ui.layoutMode === 'console') ui.setLayoutMode('full')
  useAuthStore.getState().setKioskView(true)
}

/** Admin | User → Admin. */
export function leaveKioskView() {
  useAuthStore.getState().setKioskView(false)
  openConsole()
}

/** Back / Forward: into the console, to another of its pages, or out of it. */
export function syncConsoleFromUrl() {
  const page = pageFromPath(window.location.pathname)
  if (page) {
    remember(page)
    useConsoleStore.setState({ page, requested: true })
    return
  }
  const ui = useUIStore.getState()
  if (isAppShell()) return   // only the console or the users' kiosk: Back never means 'full'
  if (!useConsoleStore.getState().requested && ui.layoutMode !== 'console') return
  useConsoleStore.setState({ requested: false })
  // Out of the console: the full layout, or in a tab without ?app=classic the
  // users' kiosk (syncBrowserKioskView).
  ui.setLayoutMode('full')
}

// The cards the console reuses link to Flight Deck pages (setView): "Admin →
// Integrations", "Connections → MCP Servers", the Users page. While the console
// shows, such a link opens the console's own page for it, or leaves the
// console for any other page.
let restoringView = false
useUIStore.subscribe((s, prev) => {
  // Only links inside the console on screen — not a page the app opens itself
  // (a payment link) or one from the kiosk, whatever layout is saved.
  if (restoringView || s.view === prev.view || !useConsoleStore.getState().shown) return
  const { go } = useConsoleStore.getState()
  const take = (key: string) => {
    try { const v = sessionStorage.getItem(key); sessionStorage.removeItem(key); return v } catch { return null }
  }
  if (s.view === 'users') {
    const tab = take(USERS_TAB_KEY)
    go('users', tab === 'invitations' || tab === 'waitlist' ? { usersTab: tab } : {})
  } else if (s.view === 'admin') {
    // The one link to Admin → Integrations is Telegram's "add the team bot".
    if (take(ADMIN_TAB_KEY) === 'integrations') go('connections', { connection: 'telegram' })
    else go('settings')
  } else if (s.view === 'connections') {
    // ConnectionsPage's remembered tab, which these links set first.
    let tab = ''
    try { tab = localStorage.getItem('fd:connections-tab') || '' } catch { /* storage blocked */ }
    go('connections', tab ? { connection: tab } : {})
  } else if (s.view === 'library') {
    go('models')
  } else if (!isKioskOnly()) {
    leaveConsole(s.view)
    return
  }
  // (The apps, and a tab without ?app=classic, have no full layout to leave for: it stays here.)
  // Put the view back, so the same link works again next time.
  restoringView = true
  useUIStore.setState({ view: prev.view })
  restoringView = false
})

/** Someone who isn't an admin followed a console address: show the usual one. */
export function dropConsoleRequest() {
  if (!useConsoleStore.getState().requested) return
  useConsoleStore.setState({ requested: false })
  if (pageFromPath(window.location.pathname)) window.history.replaceState(null, '', '/')
}

// ── A browser tab without ?app=classic: the console or the users' kiosk too ──

// Like the apps, an admin there has the Admin console and the users' kiosk
// (kioskView), nothing else. Which one shows follows the saved layout — the
// console, or any other for the kiosk — so a switch is remembered like any
// layout choice, on every device; a console address, and a sign-in until it
// lands, are the console. (The apps decide on launch instead: startDesktop.)
function syncBrowserKioskView() {
  if (isAppShell() || !isKioskOnly()) return
  const auth = useAuthStore.getState()
  // A serving deck has no kiosk (selectKioskLocked).
  const kiosk = !auth.serving && selectConsoleAdmin(auth)
    // A deck without sign-in kept to the kiosk (--simple-chat) holds everyone
    // there, with no way to the console.
    && !(auth.authEnabled === false && auth.simpleChatOnly)
    && !auth.adminStartPending
    && useUIStore.getState().layoutMode !== 'console'
    && !useConsoleStore.getState().requested
  if (auth.kioskView !== kiosk) useAuthStore.setState({ kioskView: kiosk })
}
useUIStore.subscribe(syncBrowserKioskView)
useConsoleStore.subscribe(syncBrowserKioskView)
useAuthStore.subscribe(syncBrowserKioskView)
syncBrowserKioskView()
