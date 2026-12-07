import { create } from 'zustand'
import { registerSignOutTeardown, useAuthStore } from './authStore'

// 'api': an HTTP API Flight Deck serves as MCP tools (mcp_api.py).
export type MCPTransport = 'http' | 'stdio' | 'api'
// How an API signs in; the secret is client_secret (basic: client_id is the
// user name; client_credentials: client_id + client_secret + token_endpoint).
export type APIAuth = '' | 'bearer' | 'header' | 'query' | 'basic' | 'client_credentials'

/** One API operation, served as one tool. */
export interface APIOperation {
  name: string
  description: string
  method: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'
  path: string
  input_schema: Record<string, unknown>
  query?: string[]
  body?: string
}

/** Whose account a public page's visitors use on this server (visitor_accounts.py):
 * '' the owner's connection; 'key' each visitor's own key; 'oauth' each visitor signs in. */
export type VisitorMode = '' | 'key' | 'oauth'
export type VisitorKeyKind = 'bearer' | 'header' | 'query' | 'basic'

export interface VisitorAuth {
  mode: VisitorMode
  title?: string
  // key
  kind?: VisitorKeyKind
  name?: string
  label?: string
  help?: string
  // oauth (an API names its endpoints; an MCP server's are discovered)
  authorize_url?: string
  token_url?: string
  client_id?: string
  client_secret?: string
  client_secret_set?: boolean
  scope?: string
}

export interface OpenAPIImport {
  operations: APIOperation[]
  base_url: string
  skipped: number
}
// '' = none, or client_credentials when client_id + token_endpoint are set;
// 'oauth' = interactive sign-in (discovery + Dynamic Client Registration).
export type MCPAuthMode = '' | 'oauth'

export interface MCPOAuthStatus {
  connected: boolean
  connected_by?: string
  connected_at?: number
  expires_at?: number
  issuer?: string
  scope?: string
  registered?: boolean
}

export interface MCPServer {
  name: string
  // Common
  transport?: MCPTransport
  enabled: boolean
  allowed_agents?: string[]
  // Private to the user who added it unless an admin made it deck-wide.
  owner_id?: string
  deck_wide?: boolean
  can_use?: boolean     // this user may call its tools
  can_manage?: boolean  // this user may edit / sign in / remove it
  headers: Record<string, string>
  added_at?: number
  initialized?: boolean
  tools_count?: number
  last_error?: string | null
  // HTTP-only
  url: string
  auth?: MCPAuthMode
  scope?: string
  oauth?: MCPOAuthStatus
  client_id: string
  client_secret: string
  client_secret_set?: boolean
  token_endpoint: string
  // stdio-only
  command?: string
  args?: string[]
  env?: Record<string, string>
  // api-only
  api_auth?: APIAuth
  api_key_name?: string
  operations?: APIOperation[]
  // http / api: public pages' visitors on their own accounts
  visitor_auth?: VisitorAuth
}

export interface MCPProbeResult {
  ok: boolean
  tools_count?: number
  tool_names?: string[]
  error?: string
  status_code?: number | null
  // OAuth server nobody has signed in to yet: discovery result instead of tools.
  needs_sign_in?: boolean
  issuer?: string
  registration_supported?: boolean
}

export interface MCPServerInput {
  name: string
  transport?: MCPTransport
  enabled?: boolean
  allowed_agents?: string[]
  deck_wide?: boolean  // admin only; omit to keep the server's current setting
  headers?: Record<string, string>
  // HTTP
  url?: string
  auth?: MCPAuthMode
  scope?: string
  client_id?: string
  client_secret?: string
  token_endpoint?: string
  // stdio
  command?: string
  args?: string[]
  env?: Record<string, string>
  // api
  api_auth?: APIAuth
  api_key_name?: string
  operations?: APIOperation[]
  visitor_auth?: VisitorAuth
}

interface MCPStore {
  servers: MCPServer[]
  // The redirect address an owner registers for visitors' own sign-ins.
  visitorCallback: string
  loading: boolean
  saving: boolean
  testing: Record<string, boolean>
  error: string | null
  notice: string | null
  lastTestResult: Record<string, MCPProbeResult>

  refresh: () => Promise<void>
  // ``popup`` is a window opened synchronously in the click handler (popup
  // blockers allow only that); without one, signIn opens it itself.
  signIn: (name: string, popup?: Window | null) => Promise<void>
  signOut: (name: string) => Promise<void>
  // Admin → Integrations: share with everyone on the deck, or take it back.
  setSharing: (name: string, deckWide: boolean) => Promise<boolean>
  startMessageListener: () => () => void
  saveServer: (input: MCPServerInput) => Promise<MCPServer | null>
  removeServer: (name: string) => Promise<boolean>
  testServer: (name: string) => Promise<MCPProbeResult>
  probeTransient: (input: MCPServerInput) => Promise<MCPProbeResult>
  // A pasted OpenAPI document (JSON) as operations to pick from; throws its refusal.
  importOpenAPI: (spec: string) => Promise<OpenAPIImport>
}

function authHeaders(): Record<string, string> {
  const { token } = useAuthStore.getState()
  return {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  }
}

async function fetchJson(url: string, init?: RequestInit): Promise<any> {
  const resp = await fetch(url, {
    credentials: 'include',
    ...init,
    headers: {
      ...authHeaders(),
      ...(init?.headers || {}),
    },
  })
  if (!resp.ok) {
    const text = await resp.text().catch(() => '')
    throw new Error(`${resp.status} ${resp.statusText}: ${text}`)
  }
  return resp.json()
}

const _OAUTH_MESSAGE_TYPE = 'captain-claw-mcp-oauth'

// The Electron shell (desktop/preload.js) hands every http(s) window.open to
// the system browser, where the sign-in ticket cookie isn't — same as Google.
function _isDesktopShell(): boolean {
  return !!(window as Window & { captainClawDesktop?: { isDesktop?: boolean } }).captainClawDesktop?.isDesktop
}

/** Open the sign-in popup — call synchronously from a click handler. */
export function openSignInPopup(): Window | null {
  if (_isDesktopShell()) return null
  const w = 520
  const h = 680
  const left = window.screenX + (window.outerWidth - w) / 2
  const top = window.screenY + (window.outerHeight - h) / 2
  return window.open('about:blank', 'captain-claw-mcp-oauth', `width=${w},height=${h},left=${left},top=${top}`)
}

let _popup: Window | null = null
let _popupWatch: ReturnType<typeof setInterval> | null = null

function _watchPopup(popup: Window, onClosed: () => void): void {
  if (_popupWatch) clearInterval(_popupWatch)
  _popup = popup
  const started = Date.now()
  _popupWatch = setInterval(() => {
    if (popup.closed || Date.now() - started > 10 * 60_000) {
      if (_popupWatch) clearInterval(_popupWatch)
      _popupWatch = null
      _popup = null
      if (popup.closed) onClosed()
    }
  }, 500)
}

// A Flight Deck sign-out closes a pending sign-in, so the next person at the
// screen can't finish it under the outgoing user's name.
registerSignOutTeardown(() => {
  if (_popupWatch) clearInterval(_popupWatch)
  _popupWatch = null
  if (_popup && !_popup.closed) {
    try { _popup.close() } catch { /* already gone */ }
  }
  _popup = null
})

export const useMCPStore = create<MCPStore>((set, get) => ({
  servers: [],
  visitorCallback: '',
  loading: false,
  saving: false,
  testing: {},
  error: null,
  notice: null,
  lastTestResult: {},

  refresh: async () => {
    set({ loading: true, error: null })
    try {
      const data = await fetchJson('/fd/mcp/servers')
      set({
        servers: (data?.servers as MCPServer[]) || [],
        visitorCallback: String(data?.visitor_callback || ''),
        loading: false,
      })
    } catch (exc) {
      set({
        loading: false,
        error: exc instanceof Error ? exc.message : String(exc),
      })
    }
  },

  saveServer: async (input) => {
    set({ saving: true, error: null })
    try {
      const data = await fetchJson('/fd/mcp/servers', {
        method: 'POST',
        body: JSON.stringify(input),
      })
      await get().refresh()
      set({ saving: false })
      return (data?.server as MCPServer) || null
    } catch (exc) {
      set({
        saving: false,
        error: exc instanceof Error ? exc.message : String(exc),
      })
      return null
    }
  },

  removeServer: async (name) => {
    set({ error: null })
    try {
      await fetchJson(`/fd/mcp/servers/${encodeURIComponent(name)}`, {
        method: 'DELETE',
      })
      await get().refresh()
      return true
    } catch (exc) {
      set({ error: exc instanceof Error ? exc.message : String(exc) })
      return false
    }
  },

  testServer: async (name) => {
    set((state) => ({
      testing: { ...state.testing, [name]: true },
      error: null,
    }))
    try {
      const result = (await fetchJson(
        `/fd/mcp/servers/${encodeURIComponent(name)}/test`,
        { method: 'POST' },
      )) as MCPProbeResult
      set((state) => ({
        testing: { ...state.testing, [name]: false },
        lastTestResult: { ...state.lastTestResult, [name]: result },
      }))
      // Refresh status fields (initialized / tools_count) after a successful probe.
      get().refresh()
      return result
    } catch (exc) {
      const result: MCPProbeResult = {
        ok: false,
        error: exc instanceof Error ? exc.message : String(exc),
      }
      set((state) => ({
        testing: { ...state.testing, [name]: false },
        lastTestResult: { ...state.lastTestResult, [name]: result },
      }))
      return result
    }
  },

  signIn: async (name, preopened) => {
    set({ error: null, notice: null })
    if (_isDesktopShell()) {
      preopened?.close()
      set({ error: "The desktop app can't run the sign-in — open Flight Deck in a web browser to sign in to this MCP server." })
      return
    }
    const popup = preopened ?? openSignInPopup()
    if (!popup) {
      set({ error: 'The browser blocked the sign-in popup — allow popups for this site and try again.' })
      return
    }
    let ticket = ''
    try {
      const data = await fetchJson('/fd/mcp/oauth/connect-ticket', {
        method: 'POST',
        body: JSON.stringify({ server: name }),
      })
      ticket = typeof data?.ticket === 'string' ? data.ticket : ''
      if (!ticket) throw new Error('Flight Deck returned no sign-in ticket.')
    } catch (exc) {
      popup.close()
      set({ error: `Couldn't start sign-in: ${exc instanceof Error ? exc.message : String(exc)}` })
      return
    }
    if (popup.closed) return
    popup.location.href = `${window.location.origin}/fd/mcp/oauth/login?ticket=${encodeURIComponent(ticket)}`
    _watchPopup(popup, () => { get().refresh() })
  },

  signOut: async (name) => {
    set({ error: null, notice: null })
    try {
      await fetchJson('/fd/mcp/oauth/disconnect', {
        method: 'POST',
        body: JSON.stringify({ server: name }),
      })
      set((state) => {
        const lastTestResult = { ...state.lastTestResult }
        delete lastTestResult[name]
        return { lastTestResult, notice: `Signed out of ${name}.` }
      })
      await get().refresh()
    } catch (exc) {
      set({ error: exc instanceof Error ? exc.message : String(exc) })
    }
  },

  setSharing: async (name, deckWide) => {
    set({ error: null, notice: null })
    try {
      await fetchJson(`/fd/mcp/servers/${encodeURIComponent(name)}/sharing`, {
        method: 'POST',
        body: JSON.stringify({ deck_wide: deckWide }),
      })
      await get().refresh()
      return true
    } catch (exc) {
      set({ error: exc instanceof Error ? exc.message : String(exc) })
      return false
    }
  },

  startMessageListener: () => {
    const handler = (event: MessageEvent) => {
      if (event.origin !== window.location.origin) return
      const data = event.data
      if (!data || typeof data !== 'object' || data.type !== _OAUTH_MESSAGE_TYPE) return
      if (data.status === 'success') {
        set({ notice: data.detail || 'Signed in.', error: null })
      } else {
        set({ error: `${data.title || 'Sign-in failed'}${data.detail ? ` — ${data.detail}` : ''}` })
      }
      setTimeout(() => { get().refresh() }, 300)
    }
    window.addEventListener('message', handler)
    return () => window.removeEventListener('message', handler)
  },

  importOpenAPI: async (spec) => {
    try {
      return (await fetchJson('/fd/mcp/api/openapi', {
        method: 'POST',
        body: JSON.stringify({ spec }),
      })) as OpenAPIImport
    } catch (exc) {
      const raw = exc instanceof Error ? exc.message : String(exc)
      const m = raw.match(/"detail"\s*:\s*"([^"]+)"/)
      throw new Error(m ? m[1] : raw)
    }
  },

  probeTransient: async (input) => {
    try {
      const result = (await fetchJson('/fd/mcp/probe', {
        method: 'POST',
        body: JSON.stringify(input),
      })) as MCPProbeResult
      return result
    } catch (exc) {
      return {
        ok: false,
        error: exc instanceof Error ? exc.message : String(exc),
      }
    }
  },
}))
