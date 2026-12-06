// Adding the page to the Home Screen: it then opens like an app, straight
// into the chat, and on iPhone and iPad it can show notifications (notify.ts).
// The chat asks once there's been a reply (InstallCard.tsx), on a phone or
// tablet that opened the page in its browser; "Not now" asks again in a week.
//
// Android's browsers offer the install themselves (beforeinstallprompt): the
// card's button opens that. Safari has no such event: the card says where
// the menu item is.

import { create } from 'zustand'
import { PREVIEW, SLUG } from './api'

interface InstallPrompt extends Event {
  prompt(): Promise<void>
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed' }>
}

/** Opened from the Home Screen (or installed), not in a browser tab. */
export function installed(): boolean {
  return (navigator as Navigator & { standalone?: boolean }).standalone === true
    || window.matchMedia?.('(display-mode: standalone)').matches === true
}

/** iPhone and iPad (an iPad says it's a Mac, with a touch screen). */
export const appleDevice = (): boolean =>
  typeof navigator !== 'undefined'
  && (/iP(hone|ad|od)/.test(navigator.userAgent) || (/Mac/.test(navigator.userAgent) && navigator.maxTouchPoints > 1))

export const androidDevice = (): boolean => typeof navigator !== 'undefined' && /Android/i.test(navigator.userAgent)

const SNOOZE_KEY = `pub.${SLUG}.install-later`
const SNOOZE_MS = 7 * 86_400_000

function snoozed(): boolean {
  try { return Number(localStorage.getItem(SNOOZE_KEY) || 0) > Date.now() } catch { return false }
}

function wanted(): boolean {
  return !PREVIEW && (appleDevice() || androidDevice()) && !installed() && !snoozed()
}

export const useInstall = create<{ wanted: boolean; prompt: InstallPrompt | null }>(() => ({
  wanted: wanted(),
  prompt: null,
}))

/** At the page's start: the browser's own install offer, kept for the card
 *  (its banner would otherwise pop up over the chat at once). */
export function listenForInstall(): void {
  if (!useInstall.getState().wanted) return
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault()
    useInstall.setState({ prompt: e as InstallPrompt })
  })
  window.addEventListener('appinstalled', () => useInstall.setState({ wanted: false, prompt: null }))
}

export function installLater(): void {
  try { localStorage.setItem(SNOOZE_KEY, String(Date.now() + SNOOZE_MS)) } catch { /* private mode */ }
  useInstall.setState({ wanted: false })
}

/** The browser's install dialog (good once). Turned down: asked again in a week. */
export async function installNow(): Promise<void> {
  const p = useInstall.getState().prompt
  if (!p) return
  useInstall.setState({ prompt: null })
  try {
    await p.prompt()
    const { outcome } = await p.userChoice
    if (outcome === 'accepted') useInstall.setState({ wanted: false })
    else installLater()
  } catch {
    installLater()
  }
}
