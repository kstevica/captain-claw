// The page's look: light, dark or the device's own, and the owner's accent.
//
// The owner picks a default (page.theme); a visitor may choose otherwise,
// kept on this device for this page. The resolved theme is written to
// <html data-theme>, the accent to --pub-accent (with a readable ink for
// text on it), and the browser's bar colour follows the background.

import { create } from 'zustand'
import { EMBED, PREVIEW, SLUG, manifestUrl, type PageView, type Theme } from './api'

const KEY = `pub.${SLUG}.theme`
const HEX = /^#[0-9a-f]{6}$/i
const DEFAULT_ACCENT = '#8b5cf6'
const BAR = { light: '#fafaf9', dark: '#0b0b0c' }

function readChoice(): Theme | null {
  try {
    const v = localStorage.getItem(KEY)
    return v === 'auto' || v === 'light' || v === 'dark' ? v : null
  } catch {
    return null
  }
}

interface Look {
  /** The visitor's own choice on this device, or null (the owner's default). */
  choice: Theme | null
  /** The owner's default. */
  owner: Theme
  resolved: 'light' | 'dark'
}

const darkQuery = typeof window !== 'undefined' && window.matchMedia
  ? window.matchMedia('(prefers-color-scheme: dark)')
  : null

export const useLook = create<Look>(() => ({ choice: readChoice(), owner: 'auto', resolved: 'light' }))

function resolve(theme: Theme): 'light' | 'dark' {
  if (theme === 'auto') return darkQuery?.matches ? 'dark' : 'light'
  return theme
}

function apply(): void {
  const { choice, owner } = useLook.getState()
  const resolved = resolve(choice ?? owner)
  document.documentElement.dataset.theme = resolved
  setMeta('theme-color', BAR[resolved])
  if (useLook.getState().resolved !== resolved) useLook.setState({ resolved })
}

export function setThemeChoice(choice: Theme): void {
  try { localStorage.setItem(KEY, choice) } catch { /* private mode */ }
  useLook.setState({ choice })
  apply()
}

/** The effective choice shown in the switcher. */
export function themeChoice(): Theme {
  const { choice, owner } = useLook.getState()
  return choice ?? owner
}

// ── Accent ──

function channel(v: number): number {
  const c = v / 255
  return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
}

function luminance(hex: string): number {
  const n = parseInt(hex.slice(1), 16)
  return 0.2126 * channel((n >> 16) & 255) + 0.7152 * channel((n >> 8) & 255) + 0.0722 * channel(n & 255)
}

function mixBlack(hex: string, amount: number): string {
  const n = parseInt(hex.slice(1), 16)
  const f = (v: number) => Math.round(v * (1 - amount)).toString(16).padStart(2, '0')
  return `#${f((n >> 16) & 255)}${f((n >> 8) & 255)}${f(n & 255)}`
}

/** The accent as buttons wear it, and the ink on it: white text wherever a
 *  slightly deeper shade of the owner's colour reads well (4.5:1), else
 *  near-black on the colour as chosen (a yellow, a light green). */
export function accentFill(hex: string): { fill: string; ink: string } {
  for (let amount = 0; amount <= 0.3001; amount += 0.03) {
    const fill = amount ? mixBlack(hex, amount) : hex
    if (1.05 / (luminance(fill) + 0.05) >= 4.5) return { fill, ink: '#ffffff' }
  }
  return { fill: hex, ink: '#111114' }
}

export function accentOf(page: { accent?: string } | null): string {
  const a = page?.accent || ''
  return HEX.test(a) ? a.toLowerCase() : DEFAULT_ACCENT
}

/** Another agent's colours, for its avatar on this page. */
export function accentStyle(accent: string): Record<string, string> {
  const { fill, ink } = accentFill(accentOf({ accent }))
  return { '--pub-accent': fill, '--pub-accent-ink': ink }
}

function setMeta(name: string, content: string): void {
  let el = document.querySelector<HTMLMetaElement>(`meta[name="${name}"]`)
  if (!el) {
    el = document.createElement('meta')
    el.name = name
    document.head.appendChild(el)
  }
  el.content = content
}

/** The tab's icon: the agent's picture (an emoji drawn as SVG), else the deck's
 *  (the page's HTML may already wear the agent's: data-deck names the deck's). */
function setIcon(page: PageView | null): void {
  const pic = page?.picture
  let href = ''
  if (pic && 'image' in pic) href = pic.image
  else if (pic && 'emoji' in pic) {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text x="50" y="54" font-size="84" text-anchor="middle" dominant-baseline="middle">${pic.emoji.replace(/[&<>]/g, (c) => `&#${c.charCodeAt(0)};`)}</text></svg>`
    href = `data:image/svg+xml,${encodeURIComponent(svg)}`
  }
  const el = document.querySelector<HTMLLinkElement>('link[rel="icon"]')
  if (!el) return
  if (!el.dataset.deck) el.dataset.deck = el.getAttribute('href') || ''
  if (href) {
    el.removeAttribute('type')
    el.removeAttribute('sizes')
    el.href = href
  } else if (el.getAttribute('href') !== el.dataset.deck) {
    el.setAttribute('type', 'image/png')
    el.href = el.dataset.deck
  }
}

function mixWhite(hex: string, amount: number): string {
  const n = parseInt(hex.slice(1), 16)
  const f = (v: number) => Math.round(v + (255 - v) * amount).toString(16).padStart(2, '0')
  return `#${f((n >> 16) & 255)}${f((n >> 8) & 255)}${f(n & 255)}`
}

/** The deck's own home-screen icon: the page's HTML names it when the deck
 *  couldn't draw the agent's (public_agent_icons.py). */
const DECK_TOUCH = '/apple-touch-icon.png'

/** The home-screen icon of an agent wearing an emoji, where the deck has no
 *  emoji font to draw it with (a phone reads it from the page when it's
 *  saved): the emoji on the agent's colour, as the deck draws it. */
function setTouchIcon(page: PageView | null): void {
  const pic = page?.picture
  const el = document.querySelector<HTMLLinkElement>('link[rel="apple-touch-icon"]')
  if (PREVIEW || !el || !pic || !('emoji' in pic) || el.getAttribute('href') !== DECK_TOUCH) return
  const side = 180
  const canvas = document.createElement('canvas')
  canvas.width = side
  canvas.height = side
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const accent = accentOf(page)
  const ground = ctx.createLinearGradient(0, 0, side, side)
  ground.addColorStop(0, mixWhite(accent, 0.1))
  ground.addColorStop(1, mixBlack(accent, 0.2))
  ctx.fillStyle = ground
  ctx.fillRect(0, 0, side, side)
  ctx.font = `${Math.round(side * 0.5)}px "Apple Color Emoji","Segoe UI Emoji","Noto Color Emoji",sans-serif`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(pic.emoji, side / 2, side * 0.53)
  try {
    el.href = canvas.toDataURL('image/png')
  } catch { /* the deck's icon stays */ }
}

let manifestAdded = false

/** The page's accent, theme default, title and install manifest. */
export function applyPage(page: PageView | null): void {
  const root = document.documentElement
  const { fill, ink } = accentFill(accentOf(page))
  root.style.setProperty('--pub-accent', fill)
  root.style.setProperty('--pub-accent-ink', ink)
  useLook.setState({ owner: page?.theme === 'light' || page?.theme === 'dark' ? page.theme : 'auto' })
  apply()
  if (page?.title) {
    document.title = page.title
    setMeta('apple-mobile-web-app-title', page.title)
  }
  setIcon(page)
  setTouchIcon(page)
  if (page && page.status !== 'gone' && !manifestAdded && !PREVIEW && !EMBED) {
    manifestAdded = true
    const link = document.createElement('link')
    link.rel = 'manifest'
    link.href = manifestUrl()
    document.head.appendChild(link)
    setMeta('mobile-web-app-capable', 'yes')
  }
}

/** The preview's theme, as the owner flips it (never kept). */
export function previewTheme(choice: Theme | null): void {
  useLook.setState({ choice })
  apply()
}

export function initLook(): void {
  apply()
  darkQuery?.addEventListener?.('change', apply)
}
