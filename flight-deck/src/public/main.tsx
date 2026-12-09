// The public page's entry (public.html, served at /a/<slug>, and at
// /u/<handle> for a creator's page). A bundle of its own: nothing from the
// dashboard but a few pure helpers.

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './public.css'
import { CREATOR_HANDLE, EMBED, PREVIEW, tellHost } from './api'
import { CreatorPage } from './creator'
import { listenForInstall } from './install'
import { applyPage, initLook } from './look'
import { startPreview } from './preview'
import { PublicApp } from './PublicApp'
import { boot, onVisible, openLane, presenceChanged, useStore } from './store'

initLook()

if (CREATOR_HANDLE) {
  // A creator's page: their agents, each opening its own page.
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <CreatorPage handle={CREATOR_HANDLE} />
    </StrictMode>,
  )
} else {
  useStore.subscribe((s, prev) => { if (s.page !== prev.page) applyPage(s.page) })
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <PublicApp />
    </StrictMode>,
  )
  startPage()
}

function startPage(): void {
  if (PREVIEW) {
    startPreview()
  } else {
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible') onVisible()
      presenceChanged()
    })
    window.addEventListener('online', onVisible)
    // The browser's offer to add the page to the Home Screen (install.ts).
    if (!EMBED) listenForInstall()
    // In a bubble: a reply that arrives while the website's visitor has the
    // chat closed puts a dot on the bubble (embed.js).
    if (EMBED) {
      useStore.subscribe((s, prev) => {
        // A turn just ended, or a message came in on its own (a scheduled
        // task, a note from the owner); not the history loading ('r…').
        const last = s.messages[s.messages.length - 1]
        const ended = prev.busy && !s.busy && s.phase === 'chat'
        const arrived = s.messages.length > prev.messages.length && last?.role === 'assistant' && !last.id.startsWith('r')
        if (ended || arrived) tellHost('captain:reply')
      })
    }
    // In front and focused, or not: the deck's notifications follow (notify.ts).
    window.addEventListener('focus', presenceChanged)
    window.addEventListener('blur', presenceChanged)
    navigator.serviceWorker?.addEventListener('message', (e: MessageEvent) => {
      const d = e.data as { type?: unknown; lane?: unknown } | null
      if (d?.type === 'fd-open-lane' && typeof d.lane === 'string') openLane(d.lane)
    })
    void boot()
  }
}
