// The phone's own share sheet, on phones and tablets: a reply's words, or a
// file itself (not a link to it: the visitor's files open only with their code).
//
// Only where the main input is touch and the browser has a share sheet; a
// computer keeps Copy and Download. The sheet opens only straight from a tap
// (iOS refuses it after a network wait), so a file not fetched yet is fetched
// on the first tap and shared at once where the browser still allows it.
// Where it doesn't, the file is kept ready and the next tap shares it.

import { create } from 'zustand'
import { mimeFor } from '../utils/fileMime'
import { fetchFile } from './api'
import { fileError } from './fileActions'
import { flash, freshToken } from './store'

const touchFirst = (): boolean =>
  typeof window !== 'undefined' && typeof window.matchMedia === 'function'
  && window.matchMedia('(hover: none) and (pointer: coarse)').matches

/** A phone or tablet with a share sheet. */
export const canShare = (): boolean =>
  typeof navigator !== 'undefined' && typeof navigator.share === 'function' && touchFirst()

/** Decided once, when the page loads. */
export const SHARE = canShare()

/** iPhone and iPad (an iPad says it's a Mac): their own share icon. */
export const appleDevice = (): boolean =>
  typeof navigator !== 'undefined'
  && (/iP(hone|ad|od)/.test(navigator.userAgent) || (/Mac/.test(navigator.userAgent) && navigator.maxTouchPoints > 1))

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
