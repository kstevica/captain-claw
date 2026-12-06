// Notifications on this device (Flight Deck's visitor_push): a reply, or a
// scheduled task's, that comes in while no page of the visitor's shows that
// chat. The deck decides when; this turns them on and off for this page.
//
// iPhone and iPad have them only for a page added to the Home Screen and
// opened from there (iOS 16.4 on): in Safari itself there's nothing to ask.

import { PREVIEW, SLUG } from './api'

export type NotifyState = 'unsupported' | 'install' | 'blocked' | 'off' | 'on'

const SCOPE = `/a/${encodeURIComponent(SLUG)}`
const WORKER = `${SCOPE}/sw.js`

function apple(): boolean {
  const ua = navigator.userAgent
  return /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1)
}

function installed(): boolean {
  return (navigator as Navigator & { standalone?: boolean }).standalone === true
    || window.matchMedia?.('(display-mode: standalone)').matches === true
}

function supported(): boolean {
  return window.isSecureContext && 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window
}

async function registration(): Promise<ServiceWorkerRegistration | undefined> {
  try { return await navigator.serviceWorker.getRegistration(SCOPE) } catch { return undefined }
}

/** This device's subscription for this page, if it has one. */
export async function subscription(): Promise<PushSubscription | null> {
  if (!supported()) return null
  const reg = await registration()
  try { return reg ? await reg.pushManager.getSubscription() : null } catch { return null }
}

export async function notifyState(): Promise<NotifyState> {
  if (PREVIEW) return 'unsupported'
  if (!supported()) return apple() && !installed() ? 'install' : 'unsupported'
  if (Notification.permission === 'denied') return 'blocked'
  return Notification.permission === 'granted' && await subscription() ? 'on' : 'off'
}

function keyBytes(key: string): Uint8Array<ArrayBuffer> {
  const b64 = (key + '='.repeat((4 - (key.length % 4)) % 4)).replace(/-/g, '+').replace(/_/g, '/')
  return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
}

function sameKey(sub: PushSubscription, key: Uint8Array): boolean {
  const have = sub.options?.applicationServerKey
  if (!have) return true // the browser doesn't say: keep it
  const a = new Uint8Array(have)
  return a.length === key.length && a.every((v, i) => v === key[i])
}

async function activated(reg: ServiceWorkerRegistration): Promise<void> {
  if (reg.active) return
  const sw = reg.installing || reg.waiting
  if (!sw) return
  await new Promise<void>((resolve) => {
    const t = setTimeout(resolve, 10_000)
    sw.addEventListener('statechange', () => {
      if (sw.state === 'activated') { clearTimeout(t); resolve() }
    })
  })
}

/** From the visitor's tap: asks the browser first (Safari wants that straight
 *  from the tap), then subscribes with the deck's key. Returns the
 *  subscription to give the deck, or the state to show. */
export async function subscribe(deckKey: () => Promise<string>): Promise<PushSubscription | NotifyState> {
  const perm = await Notification.requestPermission()
  if (perm !== 'granted') return perm === 'denied' ? 'blocked' : 'off'
  const reg = await navigator.serviceWorker.register(WORKER, { scope: SCOPE })
  await activated(reg)
  const key = keyBytes(await deckKey())
  let sub = await reg.pushManager.getSubscription()
  if (sub && !sameKey(sub, key)) {
    await sub.unsubscribe()
    sub = null
  }
  return sub || reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key })
}

/** This device stops: returns the address the deck should forget, or "". */
export async function unsubscribe(): Promise<string> {
  const sub = await subscription()
  if (!sub) return ''
  try { await sub.unsubscribe() } catch { /* gone already */ }
  return sub.endpoint
}
