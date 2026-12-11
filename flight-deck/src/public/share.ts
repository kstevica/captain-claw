// The phone's own share sheet, on phones and tablets: a reply's words, a
// file itself (not a link to it: the visitor's files open only with their code),
// or the page's own link (the Share button, which a computer copies instead).
//
// Only on a phone or tablet whose browser has a share sheet; a computer
// keeps Copy and Download. The sheet opens only straight from a tap
// (iOS refuses it after a network wait), so a file not fetched yet is fetched
// on the first tap and shared at once where the browser still allows it.
// Where it doesn't, the file is kept ready and the next tap shares it.

import { useEffect, useState } from 'react'
import { create } from 'zustand'
import { mimeFor } from '../utils/fileMime'
import { EMBED, PREVIEW, PREVIEW_MESSAGE, fetchFile } from './api'
import { fileError } from './fileActions'
import { androidDevice, appleDevice } from './install'
import { flash, freshToken, useStore } from './store'

const touchFirst = (): boolean =>
  typeof window !== 'undefined' && typeof window.matchMedia === 'function'
  && window.matchMedia('(hover: none) and (pointer: coarse)').matches

/** A phone or tablet, by what it says it is: also an iPad with a keyboard or
 *  trackpad, a phone with a stylus, or one asking for desktop sites, where
 *  the screen alone (touchFirst) looks like a computer's. */
export const mobileDevice = (): boolean => {
  if (typeof navigator === 'undefined') return false
  const hints = (navigator as Navigator & { userAgentData?: { mobile?: boolean } }).userAgentData
  return !!hints?.mobile || appleDevice() || androidDevice() || /Mobi|Tablet|Silk|Kindle/i.test(navigator.userAgent)
}

/** A phone or tablet with a share sheet. */
export const canShare = (): boolean =>
  typeof navigator !== 'undefined' && typeof navigator.share === 'function' && (touchFirst() || mobileDevice())

/** Decided once, when the page loads. */
export const SHARE = canShare()

/** iPhone and iPad: their own share icon. */
export { appleDevice } from './install'

/** A reply as text that reads well in a message or a note: the Markdown
 *  marks dropped, a link as its words and address, a link to one of the
 *  visitor's files as its name (it opens only on this page). */
export function plainText(md: string): string {
  return md
    .replace(/```[^\n]*\n([\s\S]*?)```/g, '$1')
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, (_m, words: string, url: string) => (words === url ? url : `${words} (${url})`))
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/^#{1,6}[ \t]+/gm, '')
    .replace(/^>[ \t]?/gm, '')
    .replace(/(\*\*|__)(.+?)\1/g, '$2')
    .replace(/(^|[\s(])[*_]([^*_\n]+)[*_](?=[\s).,!?:;]|$)/g, '$1$2')
    .replace(/`([^`\n]+)`/g, '$1')
    .replace(/^([ \t]*)[-*+][ \t]+/gm, '$1• ')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

function failed(e: unknown): 'closed' | 'late' | 'failed' {
  const name = e instanceof DOMException ? e.name : ''
  if (name === 'AbortError') return 'closed' // the visitor closed the sheet
  if (name === 'NotAllowedError') return 'late' // not straight from a tap
  return 'failed'
}

export function shareText(md: string, title = ''): void {
  const text = plainText(md)
  if (!text) return
  navigator.share(title ? { title, text } : { text }).catch((e: unknown) => {
    if (failed(e) !== 'closed') flash('Couldn’t open sharing. Copy it instead.')
  })
}

/** The page's own address, to pass on: built from its slug, never from the
 *  address bar (which may still hold a code or another visitor's link). */
export function pageLink(slug: string): string {
  return `${window.location.origin}/a/${encodeURIComponent(slug)}`
}

/** The Share button: the phone's share sheet with the page's link, name and
 *  line; on a computer, the link copied. True once it's copied (a computer). */
export async function sharePage(slug: string, title: string, tagline = ''): Promise<boolean> {
  if (PREVIEW) {
    flash(PREVIEW_MESSAGE)
    return false
  }
  const url = pageLink(slug)
  if (SHARE) {
    navigator.share(tagline ? { title, text: tagline, url } : { title, url }).catch((e: unknown) => {
      if (failed(e) !== 'closed') flash('Couldn’t open sharing. Copy the address instead.')
    })
    return false
  }
  try {
    await navigator.clipboard.writeText(url)
    flash('Link copied: send it to anyone you like.')
    return true
  } catch {
    flash(url) // the browser didn't let us copy: the link to copy by hand
    return false
  }
}

/** The Share button's state: hidden when the owner turned it off, and in a
 *  bubble on another website (that website is where people come from).
 *  ``copied``: for two seconds after a computer copied the link. */
export function useSharePage(): { show: boolean; copied: boolean; label: string; share: () => void } {
  const page = useStore((s) => s.page)
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const t = setTimeout(() => setCopied(false), 2000)
    return () => clearTimeout(t)
  }, [copied])
  const title = page?.title || 'this agent'
  return {
    show: !!page && page.share !== false && !EMBED,
    copied,
    label: SHARE ? `Share ${title}` : `Copy the link to ${title}`,
    share: () => { if (page) void sharePage(page.slug, page.title, page.tagline).then(setCopied) },
  }
}

// Files: per rel, fetching or fetched. The last few fetched ones are kept (up
// to READY_MAX_BYTES together), so sharing one again is instant. ``armed``:
// the browser refused the share as not straight from a tap, so the button
// shows that the next tap shares it.
type FileShare = { state: 'loading' } | { state: 'ready'; file: File; armed: boolean }
export const useFileShares = create<Record<string, FileShare>>(() => ({}))
const READY_MAX_BYTES = 60 * 1024 * 1024

function put(rel: string, v: FileShare | null): void {
  const all = { ...useFileShares.getState() }
  delete all[rel]
  if (v) all[rel] = v // newest last
  let total = 0
  for (const k of Object.keys(all).reverse()) {
    const f = all[k]
    if (f.state !== 'ready') continue
    total += f.file.size
    if (total > READY_MAX_BYTES && k !== rel) delete all[k]
  }
  useFileShares.setState(all, true)
}

function arm(rel: string, armed: boolean): void {
  const now = useFileShares.getState()[rel]
  if (now?.state === 'ready' && now.armed !== armed) put(rel, { ...now, armed })
}

function open(rel: string, file: File, fromTap: boolean): void {
  arm(rel, false)
  navigator.share({ files: [file], title: file.name }).catch((e: unknown) => {
    const why = failed(e)
    if (why === 'closed') return
    if (why === 'late' && !fromTap) {
      arm(rel, true)
      flash('It’s ready: tap share again.')
    } else {
      flash('Couldn’t open sharing. Download it instead.')
    }
  })
}

export function shareFile(rel: string, name: string): void {
  const now = useFileShares.getState()[rel]
  if (now?.state === 'loading') return
  if (now?.state === 'ready') return open(rel, now.file, true) // straight from the tap
  put(rel, { state: 'loading' })
  void (async () => {
    try {
      const blob = await fetchFile(await freshToken(), rel, 'download')
      const file = new File([blob], name, { type: mimeFor(name, blob.type) })
      if (typeof navigator.canShare === 'function' && !navigator.canShare({ files: [file] })) {
        put(rel, null)
        flash('This browser can’t share this kind of file. Download it instead.')
        return
      }
      put(rel, { state: 'ready', file, armed: false })
      open(rel, file, false)
    } catch (e) {
      put(rel, null)
      flash(fileError(e))
    }
  })()
}
