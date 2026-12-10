// REST client for A2A agents — other people's agents a person's agents may
// call over the A2A protocol (captain_claw/flight_deck/a2a_remotes.py). The
// owner adds one by its Agent Card's address and, when it wants one, a key;
// Flight Deck fetches the card, keeps it with where to call, and makes every
// call for the agents (the `a2a` tool). The key is kept sealed and never
// comes back (the list shows its last 4 characters).

import { useAuthStore, refreshAccessToken } from '../stores/authStore'

function _authHeaders(): Record<string, string> {
  const { token, authEnabled } = useAuthStore.getState()
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (authEnabled && token) headers['Authorization'] = `Bearer ${token}`
  return headers
}

async function fdFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const _state = useAuthStore.getState()
  if (_state.authEnabled === true && !_state.token) {
    const refreshed = await refreshAccessToken()
    if (!refreshed) throw new Error('Not authenticated')
  }
  const build = (): RequestInit => ({ headers: _authHeaders(), credentials: 'include', ...init })
  let res = await fetch(path, build())
  if (res.status === 401 && useAuthStore.getState().authEnabled) {
    if (!(await refreshAccessToken())) {
      useAuthStore.getState().clearAuth()
      throw new Error('Session expired')
    }
    res = await fetch(path, build())
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }))
    const msg = body.detail
    throw new Error(typeof msg === 'string' && msg ? msg : `HTTP ${res.status}`)
  }
  return res.json()
}

export interface CardSkill {
  name: string
  description: string
  examples?: string[]
}

// What an Agent Card says, as Flight Deck read it.
export interface CardSummary {
  name: string
  description: string
  skills: CardSkill[]
  input_modes: string[]
  output_modes: string[]
  streaming: boolean
  sign_in: string[]
  provider: string
  documentation_url: string
  icon_url: string
  version: string
}

export interface A2ARemote {
  id: string
  name: string
  card_url: string
  endpoint: string
  version: string // the A2A version Flight Deck calls it in: "1.0" or "0.3"
  has_key: boolean
  key_hint: string
  key_header: string // "" = Authorization: Bearer
  agents: string[] // the person's agents that may call it; [] = all of them
  card: CardSummary
  created_at: string
  card_fetched_at: string | null
  last_used_at: string | null
}

export interface CardPreview {
  card_url: string
  endpoint: string
  version: string
  key_header: string
  card: CardSummary
}

export interface RemoteChange {
  card_url?: string
  name?: string
  key?: string // "" clears it
  key_header?: string
  agents?: string[]
}

export async function listRemotes(): Promise<A2ARemote[]> {
  const data = await fdFetch<{ remotes: A2ARemote[] }>('/fd/a2a-remotes')
  return Array.isArray(data.remotes) ? data.remotes : []
}

export async function previewCard(card_url: string, key = '', key_header?: string): Promise<CardPreview> {
  return fdFetch('/fd/a2a-remotes/preview', { method: 'POST', body: JSON.stringify({ card_url, key, key_header }) })
}

export async function addRemote(body: RemoteChange): Promise<A2ARemote> {
  return fdFetch('/fd/a2a-remotes', { method: 'POST', body: JSON.stringify(body) })
}

export async function changeRemote(id: string, body: RemoteChange): Promise<A2ARemote> {
  return fdFetch(`/fd/a2a-remotes/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(body) })
}

export async function refreshRemote(id: string): Promise<A2ARemote> {
  return fdFetch(`/fd/a2a-remotes/${encodeURIComponent(id)}/refresh`, { method: 'POST' })
}

export async function deleteRemote(id: string): Promise<void> {
  await fdFetch(`/fd/a2a-remotes/${encodeURIComponent(id)}`, { method: 'DELETE' })
}
