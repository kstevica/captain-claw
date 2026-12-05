// The visitor's side of Flight Deck's public-agent API (public_agent_routes.py):
// the page, the code, the session cookie, the visitor's name and allowance,
// and their own files on the agent. Every route is under /fd/public/a/<slug>.
//
// The guest token (15 minutes) travels as a Bearer header: a file is fetched
// as a blob, so no token lands in history or a Referer. Only the socket takes
// it in its URL (a browser WebSocket can't send a header); a renewed token
// then goes over the open socket (fd_auth).

export type Theme = 'auto' | 'light' | 'dark'
export type PageStatus = 'open' | 'asleep' | 'stopped' | 'paused' | 'gone'

export interface PageView {
  slug: string
  title: string
  tagline: string
  welcome: string
  starters: string[]
  accent: string
  theme: Theme
  disclaimer: string
  status: PageStatus
  files: boolean
}

export interface Allowance { used: number; limit: number; remaining: number | null }

export interface Quota {
  resets_at: string
  messages: Allowance
  tokens: Allowance
  blocked: string | null
  warning: string | null
}

/** Another agent the visitor's code opens (or this page's: ``current``). */
export interface AgentChoice {
  slug: string
  title: string
  tagline: string
  accent: string
  status: PageStatus
  current: boolean
}

export interface Me { name: string; quota: Quota | null; agents?: AgentChoice[] }

export interface Session { token: string; expires_in: number; me: Me }

export interface VisitorFile {
  id: string
  path: string
  filename: string | null
  extension: string | null
  size: number | null
  modified: string | number | null
  mime_type: string | null
  is_text: boolean | null
  can_delete: boolean
}

export interface FileList {
  files: VisitorFile[]
  truncated: boolean
  upload: { max_bytes: number; extensions: string[] }
}

export class ApiError extends Error {
  status: number
  code: string
  constructor(status: number, code: string, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

/** The page's address: /a/<slug>. */
export const SLUG = (() => {
  const seg = window.location.pathname.split('/')[2] || ''
  try { return decodeURIComponent(seg) } catch { return seg }
})()

const BASE = `/fd/public/a/${encodeURIComponent(SLUG)}`

/** The owner's live preview: this page in an iframe of the deck's Share
 *  dialog, at /a/_preview (no real page has a "_" in its address). It never
 *  reaches Flight Deck — the dialog posts the look (preview.ts). */
export const PREVIEW_SLUG = '_preview'
export const PREVIEW = SLUG === PREVIEW_SLUG && window.parent !== window
export const PREVIEW_MESSAGE = 'This is a preview. Visitors can do this on the live page.'

const NETWORK_MESSAGE = "Can't reach this page right now. Check your connection and try again."
const TOO_MANY = 'Too many tries. Wait a minute, then try again.'

function errorFrom(status: number, body: unknown): ApiError {
  const detail = body && typeof body === 'object' ? (body as { detail?: unknown }).detail : null
  if (detail && typeof detail === 'object') {
    const d = detail as { code?: unknown; message?: unknown }
    return new ApiError(status, String(d.code || 'error'), String(d.message || 'Something went wrong.'))
  }
  if (status === 429) return new ApiError(status, 'rate_limited', TOO_MANY)
  if (status === 413) return new ApiError(status, 'too_large', typeof detail === 'string' ? detail : 'That file is too large.')
  return new ApiError(status, 'error', typeof detail === 'string' && detail ? detail : 'Something went wrong.')
}

async function call<T>(path: string, init: RequestInit = {}, token = ''): Promise<T> {
  if (PREVIEW) throw new ApiError(0, 'preview', PREVIEW_MESSAGE)
  const headers = new Headers(init.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (typeof init.body === 'string') headers.set('Content-Type', 'application/json')
  let r: Response
  try {
    r = await fetch(BASE + path, { ...init, headers, credentials: 'same-origin', cache: 'no-store' })
  } catch {
    throw new ApiError(0, 'network', NETWORK_MESSAGE)
  }
  let body: unknown = null
  try { body = await r.json() } catch { /* not JSON */ }
  if (!r.ok) throw errorFrom(r.status, body)
  return body as T
}

export const getPage = () => call<PageView>('')

export const redeem = (code: string, remember: boolean) =>
  call<Session>('/redeem', { method: 'POST', body: JSON.stringify({ code, remember }) })

/** A fresh token from this page's session cookie (401 when there is none). */
export const refreshSession = () => call<Session>('/refresh', { method: 'POST' })

export const signOut = () => call<{ ok: boolean }>('/signout', { method: 'POST' })

/** Go to another agent the code opens: Flight Deck sets that page's session
 *  cookie, then the visitor opens its path. */
export const switchAgent = (token: string, to: string) =>
  call<{ slug: string; path: string }>('/switch', { method: 'POST', body: JSON.stringify({ to }) }, token)

export const getMe = (token: string) => call<Me>('/me', {}, token)

export const setName = (token: string, name: string) =>
  call<Me>('/me', { method: 'PUT', body: JSON.stringify({ name }) }, token)

export const listFiles = (token: string) => call<FileList>('/files', {}, token)

export const deleteFile = (token: string, id: string) =>
  call<{ ok: boolean }>('/files/delete', { method: 'POST', body: JSON.stringify({ id }) }, token)

/** A file of the visitor's, as a blob (view: as the browser shows it). */
export async function fetchFile(token: string, id: string, mode: 'view' | 'download'): Promise<Blob> {
  if (PREVIEW) throw new ApiError(0, 'preview', PREVIEW_MESSAGE)
  let r: Response
  try {
    r = await fetch(`${BASE}/files/${mode}?id=${encodeURIComponent(id)}`, {
      headers: { Authorization: `Bearer ${token}` }, credentials: 'same-origin', cache: 'no-store',
    })
  } catch {
    throw new ApiError(0, 'network', NETWORK_MESSAGE)
  }
  if (!r.ok) {
    let body: unknown = null
    try { body = await r.json() } catch { /* not JSON */ }
    throw errorFrom(r.status, body)
  }
  return r.blob()
}

/** Upload into the visitor's own folder on the agent, with progress (0–1).
 *  A FormData body, so the browser sends a Content-Length (Flight Deck
 *  refuses a streamed or too-large upload before reading it). */
export function uploadFile(token: string, file: File, lane: string,
  onProgress?: (fraction: number) => void): { done: Promise<VisitorFile>; abort: () => void } {
  if (PREVIEW) return { done: Promise.reject(new ApiError(0, 'preview', PREVIEW_MESSAGE)), abort: () => {} }
  const xhr = new XMLHttpRequest()
  const done = new Promise<VisitorFile>((resolve, reject) => {
    xhr.open('POST', `${BASE}/files/upload?lane=${encodeURIComponent(lane)}`)
    xhr.setRequestHeader('Authorization', `Bearer ${token}`)
    xhr.responseType = 'json'
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total) }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response) resolve(xhr.response as VisitorFile)
      else reject(errorFrom(xhr.status, xhr.response))
    }
    xhr.onerror = () => reject(new ApiError(0, 'network', NETWORK_MESSAGE))
    xhr.onabort = () => reject(new ApiError(0, 'aborted', 'Upload cancelled'))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
  return { done, abort: () => xhr.abort() }
}

export function socketUrl(token: string, lane: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}${BASE}/ws?lane=${encodeURIComponent(lane)}&token=${encodeURIComponent(token)}`
}

export const manifestUrl = () => `${BASE}/manifest.webmanifest`

/** The guest token's claims (sub: the visitor, cid: their code) — read for
 *  browser-local keys only; Flight Deck checks the token itself. */
export function tokenClaims(token: string): { sub: string; cid: string } {
  try {
    const part = token.split('.')[1] || ''
    const json = atob(part.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (part.length % 4)) % 4))
    const c = JSON.parse(json) as { sub?: unknown; cid?: unknown }
    return { sub: String(c.sub || ''), cid: String(c.cid || '') }
  } catch {
    return { sub: '', cid: '' }
  }
}
