// The public page's entry (public.html, served at /a/<slug>). A bundle of its
// own: nothing from the dashboard but a few pure helpers.

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './public.css'
import { PREVIEW } from './api'
import { listenForInstall } from './install'
import { applyPage, initLook } from './look'
import { startPreview } from './preview'
import { PublicApp } from './PublicApp'
import { boot, onVisible, openLane, presenceChanged, useStore } from './store'

initLook()
useStore.subscribe((s, prev) => { if (s.page !== prev.page) applyPage(s.page) })

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <PublicApp />
  </StrictMode>,
)

if (PREVIEW) {
  startPreview()
} else {
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') onVisible()
    presenceChanged()
  })
  window.addEventListener('online', onVisible)
  // The browser's offer to add the page to the Home Screen (install.ts).
  listenForInstall()
  // In front and focused, or not: the deck's notifications follow (notify.ts).
  window.addEventListener('focus', presenceChanged)
  window.addEventListener('blur', presenceChanged)
  navigator.serviceWorker?.addEventListener('message', (e: MessageEvent) => {
    const d = e.data as { type?: unknown; lane?: unknown } | null
    if (d?.type === 'fd-open-lane' && typeof d.lane === 'string') openLane(d.lane)
  })
  void boot()
}
