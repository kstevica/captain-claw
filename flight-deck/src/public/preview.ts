// The owner's live preview: this page in an iframe of the deck's Share dialog
// (Public → Page), at /a/_preview. The dialog posts the look as the owner
// edits it, and which screen to show; nothing here reaches Flight Deck (api.ts
// refuses every call while PREVIEW). Only the deck's own window, same origin,
// is listened to.

import type { AgentPicture, MadeBy, PageStatus, PageView, Theme } from './api'
import { previewTheme } from './look'
import { useStore } from './store'

export const PREVIEW_MESSAGE_TYPE = 'fd-public-preview'
export const PREVIEW_READY_TYPE = 'fd-public-preview-ready'

type Screen = 'gate' | 'chat'

const STATUSES: PageStatus[] = ['open', 'asleep', 'stopped', 'paused', 'gone']

function text(v: unknown, max: number): string {
  return typeof v === 'string' ? v.slice(0, max) : ''
}

/** The agent's picture: an emoji, or an image the deck's window made (a blob: of this origin). */
function pictureFrom(raw: unknown): AgentPicture | null {
  if (!raw || typeof raw !== 'object') return null
  const p = raw as { emoji?: unknown; image?: unknown }
  const emoji = text(p.emoji, 16).trim()
  if (emoji) return { emoji }
  const image = text(p.image, 200)
  return image.startsWith(`blob:${window.location.origin}/`) ? { image } : null
}

/** What the dialog sent, as a page: every field checked, nothing trusted. */
function pageFrom(raw: Record<string, unknown>): PageView {
  const theme = raw.theme === 'light' || raw.theme === 'dark' ? raw.theme : 'auto'
  const status = STATUSES.includes(raw.status as PageStatus) ? (raw.status as PageStatus) : 'open'
  return {
    slug: '_preview',
    title: text(raw.title, 80) || 'Agent',
    tagline: text(raw.tagline, 160),
    welcome: text(raw.welcome, 2000),
    starters: Array.isArray(raw.starters) ? raw.starters.map((s) => text(s, 160)).filter(Boolean).slice(0, 4) : [],
    accent: text(raw.accent, 7),
    theme,
    disclaimer: text(raw.disclaimer, 600),
    // A paused or stopped agent still previews as it looks when it's up.
    status: status === 'paused' || status === 'gone' ? 'open' : status,
    files: raw.files === true,
    auto: raw.auto === true,
    picture: pictureFrom(raw.picture),
    made_by: madeByFrom(raw.made_by),
    trusted: raw.trusted !== false,
    share: raw.share !== false,
  }
}

function madeByFrom(raw: unknown): MadeBy | null {
  if (!raw || typeof raw !== 'object') return null
  const m = raw as { name?: unknown; deck?: unknown }
  const name = text(m.name, 80).trim()
  return name ? { name, deck: text(m.deck, 80).trim() } : null
}

function show(page: PageView, screen: Screen, theme: Theme | null): void {
  previewTheme(theme)
  useStore.setState({
    page,
    phase: screen,
    conn: screen === 'chat' ? 'open' : 'idle',
    me: { name: 'Alex', quota: null },
    messages: [],
    draft: '',
    busy: false,
    waking: false,
    replaying: false,
    nextSteps: [],
    blocked: null,
    gateNotice: '',
  })
}

export function startPreview(): void {
  window.addEventListener('message', (e: MessageEvent) => {
    if (e.origin !== window.location.origin || e.source !== window.parent) return
    const d = e.data as { type?: unknown; page?: unknown; screen?: unknown; theme?: unknown } | null
    if (!d || d.type !== PREVIEW_MESSAGE_TYPE || !d.page || typeof d.page !== 'object') return
    const theme = d.theme === 'light' || d.theme === 'dark' ? d.theme : null
    show(pageFrom(d.page as Record<string, unknown>), d.screen === 'chat' ? 'chat' : 'gate', theme)
  })
  window.parent.postMessage({ type: PREVIEW_READY_TYPE }, window.location.origin)
}
