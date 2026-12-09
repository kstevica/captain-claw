import { create } from 'zustand'
import { useNotificationStore } from './notificationStore'
import { isAppShell, isKioskOnly } from '../services/desktopShell'

export interface User {
  id: string
  email: string
  display_name: string
  role: string
  // Held to the kiosk (simple-chat) layout — resolved by the server from the
  // deck's kiosk mode and this user's flag (Admin page); never an admin.
  kiosk?: boolean
  // An admin approved them for Crew (coding agents run for them); admins always are.
  crew?: boolean
  // An admin set this password: the user chooses their own before the app
  // opens (cleared by the server once they change it).
  must_change_password?: boolean
  // A creator who isn't an admin works in Studio (creators.py); `full_captain`:
  // the deck lets them open the full Captain (the kiosk) from it.
  studio?: { on: boolean; full_captain: boolean }
}

// The deck's branding (Admin → Settings → Branding): the name in the panels'
// title and on the sign-in page, a short description shown there, and a logo
// ('' = none; a versioned /fd/branding/logo URL). `poweredBy`: the sign-in
// page's footer links to Captain (captain-claw.com · GitHub).
export interface Branding {
  name: string
  description: string
  logo: string
  poweredBy: boolean
}

export const DEFAULT_INSTANCE_NAME = 'Captain'
// The deck's mark when Branding has no logo: the Captain icon.
export const DEFAULT_LOGO = '/icon-96.png'

// What "No account?" on the sign-in page leads to: creating an account
// (registration open), applying on the waitlist for `cohort` (an admin
// approves), or nothing (closed — an admin creates accounts).
export interface SignUp {
  mode: 'register' | 'waitlist' | 'closed'
  cohort: string
  // No account on the deck yet: the first one becomes its admin.
  firstRun?: boolean
}

export interface AuthStore {
  user: User | null
  token: string
  isAuthenticated: boolean
  authEnabled: boolean | null  // null = not yet checked
  dockerSpawnEnabled: boolean
  internalFdUrl: string  // Internal URL for agent-to-FD calls (e.g. http://localhost:25080)
  // Deck-wide kiosk lock: every non-admin (Admin → Settings → Kiosk mode
  // "Everyone", or `--simple-chat` until one is picked). Per-user locks come
  // with the user (`user.kiosk`) — see selectKioskLocked.
  simpleChatOnly: boolean
  // A sign-out is in flight (logoutUser) — the sign-out buttons show it.
  signingOut: boolean
  signUp: SignUp
  branding: Branding
  // An admin just signed in (a form, not a reload): the app opens the Admin
  // console on its Overview (App).
  adminStartPending: boolean
  // The desktop app's admin switched to the users' kiosk (Admin | User): they
  // are held to it like a locked user — selectKioskLocked — until they switch
  // back. This window only: a reload keeps it, a new launch starts in the
  // Admin console.
  kioskView: boolean
  // The desktop app's own deck (/fd/auth/status desktop_deck): sign-in off, yet
  // Google and Microsoft connect — through the system browser. See
  // selectConnectionsAvailable.
  desktopDeck: boolean
  // A serving deck (/fd/auth/status serving): one closed agent per outside
  // user. Its wall refuses the kiosk's routes, so everyone signed in gets the
  // console's serving pages instead (selectConsoleOpen, selectKioskLocked).
  serving: boolean
  // A creator who may open the full Captain from Studio (user.studio.full_captain)
  // did: they're in the kiosk until they go back to Studio. This tab only — a
  // reload keeps it, a new sign-in starts in Studio. See selectStudio.
  captainView: boolean

  setAuth: (user: User, token: string) => void
  clearAuth: () => void
  setAuthEnabled: (enabled: boolean) => void
  setDockerSpawnEnabled: (enabled: boolean) => void
  setInternalFdUrl: (url: string) => void
  setSimpleChatOnly: (v: boolean) => void
  setSignUp: (v: SignUp) => void
  setBranding: (v: Partial<Branding>) => void
  setAdminStartPending: (v: boolean) => void
  setKioskView: (v: boolean) => void
  setDesktopDeck: (v: boolean) => void
  setCaptainView: (v: boolean) => void
  setToken: (token: string) => void
}

const KIOSK_VIEW_KEY = 'fd:kiosk-view'
const CAPTAIN_VIEW_KEY = 'fd:captain-view'

function readKioskView(): boolean {
  try { return isAppShell() && sessionStorage.getItem(KIOSK_VIEW_KEY) === '1' } catch { return false }
}

// Studio's own address always opens Studio, whatever this tab chose before.
function readCaptainView(): boolean {
  try {
    return window.location.pathname !== '/studio' && sessionStorage.getItem(CAPTAIN_VIEW_KEY) === '1'
  } catch { return false }
}

export const useAuthStore = create<AuthStore>((set) => ({
  user: null,
  token: '',
  isAuthenticated: false,
  authEnabled: null,
  dockerSpawnEnabled: true,
  internalFdUrl: '',
  simpleChatOnly: false,
  signingOut: false,
  signUp: { mode: 'register', cohort: '' },
  branding: { name: DEFAULT_INSTANCE_NAME, description: '', logo: '', poweredBy: true },
  adminStartPending: false,
  kioskView: readKioskView(),
  desktopDeck: false,
  serving: false,
  captainView: readCaptainView(),

  setAuth: (user, token) => set({ user, token, isAuthenticated: true }),
  clearAuth: () => set({ user: null, token: '', isAuthenticated: false }),
  setAuthEnabled: (enabled) => set({ authEnabled: enabled }),
  setDockerSpawnEnabled: (enabled) => set({ dockerSpawnEnabled: enabled }),
  setInternalFdUrl: (url) => set({ internalFdUrl: url }),
  setSimpleChatOnly: (v) => set({ simpleChatOnly: v }),
  setSignUp: (v) => set({ signUp: v }),
  setBranding: (v) => set((s) => ({ branding: { ...s.branding, ...v } })),
  setAdminStartPending: (adminStartPending) => set({ adminStartPending }),
  setKioskView: (kioskView) => {
    try {
      if (kioskView) sessionStorage.setItem(KIOSK_VIEW_KEY, '1')
      else sessionStorage.removeItem(KIOSK_VIEW_KEY)
    } catch { /* storage blocked: this page load only */ }
    set({ kioskView })
  },
  setDesktopDeck: (desktopDeck) => set({ desktopDeck }),
  setCaptainView: (captainView) => {
    try {
      if (captainView) sessionStorage.setItem(CAPTAIN_VIEW_KEY, '1')
      else sessionStorage.removeItem(CAPTAIN_VIEW_KEY)
    } catch { /* storage blocked: this page load only */ }
    set({ captainView })
  },
  setToken: (token) => set({ token }),
}))

/**
 * Whether this deck offers Google and Microsoft connections: one with sign-in
 * (each user connects their own), or the desktop app's deck (its one local
 * user). Any other deck with sign-in off has none. Not yet known (authEnabled
 * null) counts as offered, as before the status check lands.
 */
export const selectConnectionsAvailable = (s: AuthStore): boolean =>
  s.authEnabled !== false || s.desktopDeck

/**
 * Whether the kiosk lock is in effect for the CURRENT viewer. An admin picks
 * who it holds in Admin → Settings (off / everyone / selected users); the
 * server resolves it per user and sends it as `user.kiosk`. Admins are exempt
 * — they keep full access so they can spawn agents, open config and administer
 * users. A locked user stays in the chat-only Simple layout, keeping only
 * sign-out, the archetype picker, their own connections (Google, Microsoft,
 * MCP, Jev) and their owner profile. An auth-off deck has no users: there the
 * deck-wide flag (`--simple-chat`) decides. The desktop app's admin who
 * switched to the users' view (`kioskView`) is held to it too.
 *
 * Use this instead of reading `simpleChatOnly` / `user.kiosk` directly wherever
 * the lock is enforced. Reactive: it re-derives when the user signs in or their
 * session refreshes.
 */
export const selectKioskLocked = (s: AuthStore): boolean =>
  // A serving deck has no kiosk: its wall refuses the kiosk's routes.
  !s.serving && (
  // The desktop admin's own view — never whoever signs in after them.
  (s.kioskView && (s.authEnabled === false || s.user?.role === 'admin'))
  || (s.authEnabled === false
    // The apps (desktop, Android) keep their admin's way to the console (their kiosk is kioskView).
    ? s.simpleChatOnly && !isAppShell()
    // The apps, and a browser tab without ?app=classic, have no full Flight
    // Deck: anyone but an admin gets the kiosk.
    : s.user?.role !== 'admin' && (s.user?.kiosk === true || isKioskOnly())))

/**
 * Whether the CURRENT viewer works in Studio (creators mode, plan §5.4): a
 * creator who isn't an admin, on a deck with creators mode on — the server
 * decides (`user.studio.on`). It comes before the kiosk lock: a creator is
 * held to Studio, unless the deck lets them open the full Captain
 * (`full_captain`) and they did (`captainView`) — then they're in the kiosk
 * with a way back (selectStudioSwitch).
 */
export const selectStudio = (s: AuthStore): boolean =>
  !s.serving && s.authEnabled !== false && s.user?.role !== 'admin' && s.user?.studio?.on === true
  && !(s.user.studio.full_captain && s.captainView)

/** A creator in the full Captain, by Studio's "Open full Captain": the way back. */
export const selectStudioSwitch = (s: AuthStore): boolean =>
  !s.serving && s.authEnabled !== false && s.user?.role !== 'admin' && s.user?.studio?.on === true
  && s.user.studio.full_captain && s.captainView

// ── Auth API calls ──

const FD = '/fd'

// Throws when Flight Deck can't be reached or doesn't give a real answer
// (network error, a proxy's 5xx mid-restart, an HTML error page). That is NOT
// "auth is off": failing open to auth-disabled would render the full, unlocked
// UI — kiosk lock dropped — on a deck that enforces auth. Only an actual
// { auth_enabled: false } means auth is off; see awaitAuthStatus for the retry.
export async function checkAuthStatus(): Promise<boolean> {
  const res = await fetch(`${FD}/auth/status`)
  if (!res.ok) throw new Error(`auth status: HTTP ${res.status}`)
  const data = await res.json()
  if (!data || typeof data.auth_enabled !== 'boolean') throw new Error('auth status: unexpected response')
  const enabled = data.auth_enabled
  useAuthStore.getState().setAuthEnabled(enabled)
  useAuthStore.getState().setDockerSpawnEnabled(data.docker_spawn_enabled !== false)
  if (data.internal_fd_url) useAuthStore.getState().setInternalFdUrl(data.internal_fd_url)
  useAuthStore.getState().setSimpleChatOnly(data.simple_chat_only === true)
  useAuthStore.getState().setDesktopDeck(data.desktop_deck === true)
  useAuthStore.setState({ serving: data.serving === true })
  // A deck that predates the waitlist sends neither flag: keep "register".
  if (typeof data.registration_open === 'boolean') {
    useAuthStore.getState().setSignUp({
      mode: data.registration_open ? 'register' : data.waitlist_open ? 'waitlist' : 'closed',
      cohort: typeof data.waitlist_cohort === 'string' ? data.waitlist_cohort : '',
      firstRun: data.first_run === true,
    })
  }
  useAuthStore.getState().setBranding({
    name: typeof data.instance_name === 'string' && data.instance_name ? data.instance_name : DEFAULT_INSTANCE_NAME,
    description: typeof data.instance_description === 'string'
      ? data.instance_description
      // A deck that predates branding: the sign-in page's old tagline.
      : 'Agent Management Console',
    logo: typeof data.instance_logo === 'string' ? data.instance_logo : '',
    poweredBy: data.show_powered_by !== false,
  })
  return enabled
}

/**
 * checkAuthStatus() until Flight Deck answers, backing off 1s → 10s.
 * `onUnreachable` fires after each failed attempt (App shows "Can't reach
 * Flight Deck — retrying…"). Resolves with the deck's auth_enabled, or null if
 * `isCancelled()` turns true first. The store's authEnabled stays null (not
 * yet checked) the whole time — never a guessed `false`.
 */
export async function awaitAuthStatus(
  onUnreachable: () => void,
  isCancelled: () => boolean = () => false,
  baseDelayMs = 1_000,
): Promise<boolean | null> {
  for (let attempt = 0; ; attempt++) {
    if (isCancelled()) return null
    try {
      return await checkAuthStatus()
    } catch {
      if (isCancelled()) return null
      onUnreachable()
      await new Promise((resolve) => setTimeout(resolve, Math.min(baseDelayMs * 2 ** attempt, 10 * baseDelayMs)))
    }
  }
}

export async function loginUser(email: string, password: string): Promise<User> {
  const res = await fetch(`${FD}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    body: JSON.stringify({ email, password }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Login failed' }))
    throw new Error(body.detail || 'Login failed')
  }
  const data = await res.json()
  _signInPassword = data.user?.must_change_password ? password : ''
  _signedIn(data.user, data.access_token)
  return data.user
}

// Signed in from a form — sign in, sign up, an invitation — rather than a
// session refresh: an admin lands in the Admin console (App).
function _signedIn(user: User, token: string): void {
  // A new session picks its own view (startDesktop), not the last person's.
  useAuthStore.getState().setKioskView(false)
  // A creator starts in Studio.
  useAuthStore.getState().setCaptainView(false)
  if (user?.role === 'admin') useAuthStore.getState().setAdminStartPending(true)
  useAuthStore.getState().setAuth(user, token)
}

// The password a user whose password an admin set just signed in with — kept
// in memory (never stored) so choosing their own doesn't ask for it again.
// Gone after a reload (then they type it) and once the new one is set.
let _signInPassword = ''

export function signInPassword(): string {
  return _signInPassword
}

export function forgetSignInPassword(): void {
  _signInPassword = ''
}

/** What signing up did: made the account and signed in, or — where the deck
 * confirms emails first (signup.py) — sent a link to *email*. */
export type SignUpResult = { verify: false; user: User } | { verify: true; email: string }

export async function registerUser(email: string, password: string, displayName: string): Promise<SignUpResult> {
  const res = await fetch(`${FD}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    body: JSON.stringify({ email, password, display_name: displayName }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Registration failed' }))
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Registration failed')
  }
  const data = await res.json()
  if (res.status === 202 && data.verify) return { verify: true, email: String(data.email || email) }
  _signedIn(data.user, data.access_token)
  return { verify: false, user: data.user }
}

/** Open a sign-up's confirmation link (<deck>/verify#<token>): the account is
 * made and they're signed in. */
export async function verifySignUp(token: string): Promise<User> {
  const res = await fetch(`${FD}/auth/register/verify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    body: JSON.stringify({ token }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Could not confirm your email')
  }
  const data = await res.json()
  _signedIn(data.user, data.access_token)
  return data.user
}

export interface WaitlistApplication {
  email: string
  password: string
  display_name: string
  referrer_name: string
  referrer_email: string
}

/** Apply for an account while registration is closed. Resolves with the
 * cohort applied for; an admin approves before the applicant can sign in. */
export async function joinWaitlist(application: WaitlistApplication): Promise<string> {
  const res = await fetch(`${FD}/auth/waitlist`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    body: JSON.stringify(application),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Could not join the waitlist' }))
    throw new Error(body.detail || 'Could not join the waitlist')
  }
  const data = await res.json()
  return typeof data.cohort === 'string' ? data.cohort : ''
}

// ── Invitations (Users → Invitations → Invite by email) ──
// The link in the email is <deck>/invite#<token>; the invitee chooses their
// password and the account is created then (captain_claw/flight_deck/invite_routes.py).

export interface InviteDetails {
  email: string
  display_name: string
  inviter: string
  expires_at: string
}

async function _inviteCall<T>(path: string, body: unknown, fallback: string): Promise<T> {
  const res = await fetch(`${FD}/auth/invite/${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const data = await res.json().catch(() => ({ detail: fallback }))
    throw new Error(typeof data.detail === 'string' ? data.detail : fallback)
  }
  return res.json()
}

/** Who invited whom — or throws why the link can't be used. */
export function lookupInvite(token: string): Promise<InviteDetails> {
  return _inviteCall('lookup', { token }, 'Could not open this invitation')
}

/** Create the invited account with the chosen password and sign in. */
export async function acceptInvite(token: string, password: string, displayName: string): Promise<User> {
  const data = await _inviteCall<{ user: User; access_token: string }>(
    'accept', { token, password, display_name: displayName }, 'Could not accept the invitation')
  _signedIn(data.user, data.access_token)
  return data.user
}

// ── Session hand-off (sign-out / expiry) ──
//
// Signing out has to hand the whole TAB over, not just drop the token: agent
// chat sockets (authorized once, at handshake, as the outgoing user), queue
// autopilot timers and ~every zustand store would otherwise carry straight
// into the next person's session on a shared kiosk — their transcripts, and
// live sockets that drive their agents (and so their Google account). A page
// reload tears all of that down in one step, so a confirmed sign-out reloads
// (this tab and every other tab of the deck — _broadcastSignedOut), and so
// does a session that ends on its own (App's auth effect →
// reloadAfterSessionEnd).

// Every /auth/refresh rotates the refresh cookie, so concurrent refreshes race
// each other — and a sign-out: a logout POST carrying the pre-rotation cookie
// deletes nothing and the rotated one keeps the session alive. Single-flight.
let _refreshInFlight: Promise<boolean> | null = null
let _refreshAbort: AbortController | null = null
// Bumped on a confirmed sign-out: a refresh that started before it must not
// setAuth() the outgoing user back in.
let _authGeneration = 0
// Pending/finished sign-out; resolves true once the server confirmed it.
let _signOut: Promise<boolean> | null = null

// Debounced writers (settings sync, chat persistence) register a flush here so
// a sign-out can drain them while the outgoing user's token is still valid —
// after clearAuth() they'd 401, and the reload would drop them outright.
const _signOutFlushes: Array<() => Promise<void>> = []

export function registerSignOutFlush(fn: () => Promise<void>): void {
  _signOutFlushes.push(fn)
}

// Best effort, and bounded: a hung write must not keep a tab from being handed
// over (refreshes wait on the sign-out meanwhile).
async function _drainSignOutFlushes(maxMs: number): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined
  await Promise.race([
    Promise.allSettled(_signOutFlushes.map((flush) => flush())),
    new Promise((resolve) => { timer = setTimeout(resolve, maxMs) }),
  ])
  clearTimeout(timer)
}

// Synchronous teardown of things a reload doesn't reach — windows this tab
// opened (the Google OAuth popup) outlive it. Run once the session is over:
// a confirmed sign-out here or in another tab, or a session that ended on
// its own.
const _signOutTeardowns: Array<() => void> = []

export function registerSignOutTeardown(fn: () => void): void {
  _signOutTeardowns.push(fn)
}

function _runSignOutTeardowns(): void {
  for (const teardown of _signOutTeardowns) {
    try { teardown() } catch { /* one failure must not block the rest */ }
  }
}

export function refreshAccessToken(): Promise<boolean> {
  // A refresh now would rotate the cookie out from under the logout POST, so
  // wait for the sign-out's outcome: done → the session is over; failed →
  // still signed in, refresh as usual.
  if (_signOut) return _signOut.then((signedOut) => (signedOut ? false : refreshAccessToken()))
  if (_refreshInFlight) return _refreshInFlight
  const generation = _authGeneration
  const abort = new AbortController()
  _refreshAbort = abort
  _refreshInFlight = (async () => {
    try {
      const res = await fetch(`${FD}/auth/refresh`, {
        method: 'POST',
        credentials: 'include',
        signal: abort.signal,
      })
      if (!res.ok) return false
      const data = await res.json()
      if (generation !== _authGeneration) return false  // signed out meanwhile
      useAuthStore.getState().setAuth(data.user, data.access_token)
      return true
    } catch {
      return false
    } finally {
      _refreshInFlight = null
      _refreshAbort = null
    }
  })()
  return _refreshInFlight
}

// Browser-local (not per-user) chat state: the queue / plan slices chatStore
// mirrors to localStorage by container id. On a kiosk deck (simpleChatOnly) or
// for a kiosk user, a shared account / machine is the norm, so they'd reload
// for the next person who opens
// the same agent — and a queue with auto-mode on would auto-dispatch the
// previous person's items as theirs — so a kiosk sign-out drops them.
// Anywhere else they're the user's own work in progress (the queue is meant
// to survive a reload) on agents only they own, and are kept.
// `fd.queue.plan.*` shares the prefix but is QueuePlannerModal's own
// "continue from row N" record, not a queue slice — kept.
const _BROWSER_LOCAL_PREFIXES = ['fd.queue.', 'fd.plan.']
const _BROWSER_LOCAL_KEEP_PREFIXES = ['fd.queue.plan.']

function _purgeBrowserLocalState(): void {
  try {
    const doomed: string[] = []
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i)
      if (!key || _BROWSER_LOCAL_KEEP_PREFIXES.some((p) => key.startsWith(p))) continue
      if (_BROWSER_LOCAL_PREFIXES.some((p) => key.startsWith(p))) doomed.push(key)
    }
    for (const key of doomed) localStorage.removeItem(key)
  } catch { /* storage blocked — nothing persisted to purge */ }
}

// Whether the last signed-in user here was kiosk-locked — read at hand-over,
// when a session that ended on its own has already cleared the user.
let _sessionWasKiosk = false
useAuthStore.subscribe((s) => {
  if (s.user) _sessionWasKiosk = selectKioskLocked(s)
})

// The session is over (confirmed here or in another tab): hand this tab over.
function _handOverTab(): void {
  _authGeneration++
  _runSignOutTeardowns()
  if (useAuthStore.getState().simpleChatOnly || _sessionWasKiosk) {
    _purgeBrowserLocalState()
    // Chat sockets can still deliver a message (and re-save a queue slice)
    // between here and the unload — purge once more on the way out.
    window.addEventListener('pagehide', _purgeBrowserLocalState, { once: true })
  }
  // The desktop admin's kiosk view ends with their session (it outlives a reload).
  useAuthStore.getState().setKioskView(false)
  useAuthStore.getState().setCaptainView(false)
  useAuthStore.getState().clearAuth()
  window.location.reload()
}

// Other tabs of this deck hold the outgoing user's access JWT (valid for up
// to 15 min) and agent sockets authorized as them, so a sign-out tells them
// to hand over too. BroadcastChannel where there is one, else a localStorage
// 'storage' event — both are per origin, so other decks on the host (other
// ports) never hear it. One channel object sends and listens: a channel
// doesn't hear its own messages, nor a tab its own storage writes.
const _SIGNED_OUT_CHANNEL = 'fd-auth'
const _SIGNED_OUT_MESSAGE = 'signed-out'
const _SIGNED_OUT_KEY = 'fd.auth.signedOutAt'

const _authChannel: BroadcastChannel | null = (() => {
  try {
    return typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel(_SIGNED_OUT_CHANNEL)
  } catch {
    return null
  }
})()

function _broadcastSignedOut(): void {
  try {
    if (_authChannel) _authChannel.postMessage(_SIGNED_OUT_MESSAGE)
    else localStorage.setItem(_SIGNED_OUT_KEY, String(Date.now()))
  } catch { /* can't reach the other tabs — their next refresh fails instead */ }
}

// Short: the session is already over — only this tab's last debounced writes
// (chat messages still streaming in, a settings change) are worth the wait.
const _ELSEWHERE_FLUSH_MS = 1_500

function _onSignedOutElsewhere(): void {
  const s = useAuthStore.getState()
  if (!s.authEnabled || !s.isAuthenticated) return  // nothing of the session here
  if (_signOut) return  // this tab is already signing out
  // Settled sign-out: refreshes here now fail fast (the cookie is gone) and
  // App's session-end reload stands down — _handOverTab reloads.
  _signOut = Promise.resolve(true)
  useAuthStore.setState({ signingOut: true })
  // This tab's access JWT is still valid (stateless, up to 15 min), so drain
  // its pending writes first, as the signing-out tab did — the reload would
  // drop them.
  void _drainSignOutFlushes(_ELSEWHERE_FLUSH_MS).then(_handOverTab)
}

if (_authChannel) {
  _authChannel.onmessage = (event) => {
    if (event.data === _SIGNED_OUT_MESSAGE) _onSignedOutElsewhere()
  }
} else if (typeof window !== 'undefined') {
  window.addEventListener('storage', (event) => {
    if (event.key === _SIGNED_OUT_KEY && event.newValue) _onSignedOutElsewhere()
  })
}

export function logoutUser(): Promise<boolean> {
  if (_signOut) return _signOut  // double-click
  useAuthStore.setState({ signingOut: true })
  _signOut = (async () => {
    await _drainSignOutFlushes(3_000)
    // Let a refresh that's already in flight land first, so the logout POST
    // carries the current refresh cookie (see _refreshInFlight). Bounded too:
    // one that's still stalled after 5s is aborted, so a late answer can't
    // rotate the cookie under the POST and resurrect the session.
    if (_refreshInFlight) {
      let timer: ReturnType<typeof setTimeout> | undefined
      const landed = await Promise.race([
        _refreshInFlight.then(() => true),
        new Promise<boolean>((resolve) => { timer = setTimeout(() => resolve(false), 5_000) }),
      ])
      clearTimeout(timer)
      if (!landed) _refreshAbort?.abort()
    }

    let ok = false
    const abort = new AbortController()
    const timer = setTimeout(() => abort.abort(), 10_000)
    try {
      const res = await fetch(`${FD}/auth/logout`, {
        method: 'POST',
        credentials: 'include',
        signal: abort.signal,
      })
      ok = res.ok
    } catch {
      /* network error / timeout — handled below */
    } finally {
      clearTimeout(timer)
    }

    if (!ok && !useAuthStore.getState().isAuthenticated) {
      // This tab's session already ended while the sign-out was pending: a
      // refresh that failed (or that the wait above aborted) → clearAuth(),
      // and App's session-end reload stood down for this sign-out. "Still
      // signed in" would be false here, and the login page would sit on top
      // of the old session's agent sockets and stores — hand the tab over.
      // No broadcast: the server may still hold the session, and other tabs
      // keep theirs. Refreshes until the reload fail fast.
      _signOut = Promise.resolve(true)
      _handOverTab()
      return false
    }

    if (!ok) {
      // The refresh cookie may still be valid server-side: "signing out" the
      // UI now would only look signed out — the next reload or background
      // refresh would log this user straight back in. Stay signed in and say so.
      _signOut = null
      useAuthStore.setState({ signingOut: false })
      useNotificationStore.getState().add(
        'error', 'Sign out failed',
        'Could not reach Flight Deck to end your session — you are still signed in. Try again.',
      )
      return false
    }

    _broadcastSignedOut()
    _handOverTab()
    return true
  })()
  return _signOut
}

// A session that ended on its own (a 401 whose refresh failed → clearAuth())
// lands on the login page with the same residue as a sign-out, so App reloads
// on every signed-in → signed-out transition. Startup never goes true → false,
// and clearAuth() only follows a FAILED refresh (the fdFetch helpers), so the
// reload lands on the login page — unless the refresh flaps (two tabs racing
// to rotate the same cookie, a proxy 5xx mid-restart) and the reloaded tab
// signs straight back in. Hence at most one such reload per 30s window; past
// that, fall back to the plain login page instead of risking a loop.
const _SESSION_END_RELOAD_KEY = 'fd.auth.sessionEndReloadAt'
const _SESSION_END_RELOAD_WINDOW_MS = 30_000

export function reloadAfterSessionEnd(): void {
  if (!useAuthStore.getState().authEnabled) return
  if (_signOut) return  // logoutUser() reloads (or stays signed in) itself
  // The desktop admin's kiosk view ends with their session (it outlives a reload).
  useAuthStore.getState().setKioskView(false)
  // Whether or not the loop guard lets this reload through, the session is
  // over — don't leave e.g. its Google OAuth popup for the next person.
  _runSignOutTeardowns()
  try {
    const last = Number(sessionStorage.getItem(_SESSION_END_RELOAD_KEY)) || 0
    if (Date.now() - last < _SESSION_END_RELOAD_WINDOW_MS) return
    sessionStorage.setItem(_SESSION_END_RELOAD_KEY, String(Date.now()))
  } catch {
    return  // can't record the loop guard — don't risk a reload loop
  }
  window.location.reload()
}

export async function updateProfile(data: { display_name?: string; password?: string; current_password?: string }): Promise<User> {
  const { token } = useAuthStore.getState()
  const res = await fetch(`${FD}/auth/me`, {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${token}`,
    },
    body: JSON.stringify(data),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Update failed' }))
    throw new Error(body.detail || 'Update failed')
  }
  const user = await res.json()
  useAuthStore.getState().setAuth(user, token)
  return user
}
