// Whose account a public page's visitors use on an MCP server or API
// (visitor_accounts.py, public agents plan §5.15): helpers for the form.

import type { MCPTransport, VisitorAuth, VisitorKeyKind } from '../../stores/mcpStore'

export const SECRET_PLACEHOLDER = '••••••••'

export const KEY_KINDS: Record<'http' | 'api', VisitorKeyKind[]> = {
  http: ['bearer', 'header', 'basic'],
  api: ['bearer', 'header', 'query', 'basic'],
}

export const KEY_KIND_LABEL: Record<VisitorKeyKind, string> = {
  bearer: 'Bearer token',
  header: 'In a header',
  query: 'In the query',
  basic: 'User + password',
}

const NAME_RE = /^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,100}$/
const RESERVED = new Set(['host', 'content-length', 'content-type', 'transfer-encoding', 'connection',
  'mcp-session-id', 'accept', 'authorization'])

function plainHttps(url: string): boolean {
  try {
    const u = new URL(url)
    const local = ['localhost', '127.0.0.1', '[::1]'].includes(u.hostname)
      || u.hostname.endsWith('.localhost') || u.hostname.endsWith('.test')
    return (u.protocol === 'https:' || (u.protocol === 'http:' && local)) && !u.username && !u.hash
  } catch {
    return false
  }
}

/** Why the visitors' setting can't be saved yet ('' when it can). */
export function visitorAuthProblem(transport: MCPTransport, v: VisitorAuth | undefined): string {
  if (!v || !v.mode || transport === 'stdio') return ''
  if (v.mode === 'key') {
    const kind = v.kind || 'bearer'
    if (!KEY_KINDS[transport].includes(kind)) return 'Pick where the visitor’s key goes'
    if (kind === 'header' || kind === 'query') {
      const name = (v.name || '').trim()
      if (!NAME_RE.test(name)) return `Name the ${kind} that carries the visitor’s key`
      if (kind === 'header' && RESERVED.has(name.toLowerCase())) return `The key can’t go in the ${name} header`
    }
    return ''
  }
  if (transport === 'api') {
    if (!plainHttps((v.authorize_url || '').trim())) return 'The authorization address must start with https://'
    if (!plainHttps((v.token_url || '').trim())) return 'The token address must start with https://'
    if (!(v.client_id || '').trim()) return 'Fill in the client ID you registered with the API'
  }
  return ''
}

/** The setting as the form starts it from a saved server. */
export function visitorAuthOf(saved: VisitorAuth | undefined): VisitorAuth {
  if (!saved || !saved.mode) return { mode: '' }
  return { ...saved, client_secret: saved.client_secret_set ? SECRET_PLACEHOLDER : '' }
}

/** The setting as it's sent (only what its mode uses; a kept secret blank). */
export function visitorAuthPayload(transport: MCPTransport, v: VisitorAuth): VisitorAuth {
  if (!v.mode || transport === 'stdio') return { mode: '' }
  const title = (v.title || '').trim()
  if (v.mode === 'key') {
    const kind = v.kind || 'bearer'
    return { mode: 'key', title, kind, name: kind === 'header' || kind === 'query' ? (v.name || '').trim() : '',
      label: (v.label || '').trim(), help: (v.help || '').trim() }
  }
  const out: VisitorAuth = { mode: 'oauth', title, client_id: (v.client_id || '').trim(),
    client_secret: v.client_secret === SECRET_PLACEHOLDER ? '' : v.client_secret || '', scope: (v.scope || '').trim() }
  if (transport === 'api') {
    out.authorize_url = (v.authorize_url || '').trim()
    out.token_url = (v.token_url || '').trim()
  }
  return out
}
