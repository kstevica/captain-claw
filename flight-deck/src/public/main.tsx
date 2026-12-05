// The public page's entry (public.html, served at /a/<slug>). A bundle of its
// own: nothing from the dashboard but a few pure helpers.

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './public.css'
import { PREVIEW } from './api'
import { applyPage, initLook } from './look'
import { startPreview } from './preview'
import { PublicApp } from './PublicApp'
import { boot, onVisible, useStore } from './store'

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
  })
  window.addEventListener('online', onVisible)
  void boot()
}
