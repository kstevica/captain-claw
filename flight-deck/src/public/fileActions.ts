// Opening the visitor's files: in the viewer (files.tsx), in the browser's
// PDF viewer, or as a download.
//
// A file is fetched as a blob with the guest token in a header. What may
// show on this page is decided here, never by navigating to the blob (a
// blob: URL runs in this page's origin): pictures, audio and video play in
// the viewer, text is read into a <pre>, a PDF opens in the browser's own
// viewer, and everything else downloads.

import { create } from 'zustand'
import { fetchFile, type ApiError } from './api'
import { flash, freshToken } from './store'
import { baseName, uploadName } from './text'

const IMAGE_EXT = new Set(['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'svg'])
const VIDEO_EXT = new Set(['mp4', 'mov', 'webm', 'm4v'])
const AUDIO_EXT = new Set(['mp3', 'wav', 'ogg', 'm4a', 'aac', 'flac', 'opus'])
const TEXT_EXT = new Set(['txt', 'md', 'csv', 'tsv', 'json', 'log', 'yaml', 'yml', 'xml', 'ics', 'py', 'js', 'ts', 'html', 'htm', 'css'])
const TEXT_MAX = 400_000

export type Kind = 'image' | 'video' | 'audio' | 'text' | 'pdf' | 'other'

export function fileKind(name: string): Kind {
  const ext = (name.split('.').pop() || '').toLowerCase()
  if (IMAGE_EXT.has(ext)) return 'image'
  if (VIDEO_EXT.has(ext)) return 'video'
  if (AUDIO_EXT.has(ext)) return 'audio'
  if (TEXT_EXT.has(ext)) return 'text'
  if (ext === 'pdf') return 'pdf'
  return 'other'
}

export interface Viewer {
  rel: string
  name: string
  kind: Kind
  url: string
  text: string
  loading: boolean
}

export const useViewer = create<{ viewer: Viewer | null }>(() => ({ viewer: null }))

function revoke(v: Viewer | null): void {
  if (v?.url) URL.revokeObjectURL(v.url)
}

export function closeViewer(): void {
  revoke(useViewer.getState().viewer)
  useViewer.setState({ viewer: null })
}

export function fileError(e: unknown): string {
  const err = e as ApiError
  return err?.status === 404 ? 'That file isn’t there any more.' : err?.message || 'Couldn’t open that file.'
}

export async function downloadFile(rel: string, name = uploadName(rel)): Promise<void> {
  try {
    const blob = await fetchFile(await freshToken(), rel, 'download')
    const url = URL.createObjectURL(new Blob([blob], { type: 'application/octet-stream' }))
    const a = document.createElement('a')
    a.href = url
    a.download = name
    a.rel = 'noopener'
    document.body.appendChild(a)
    a.click()
    a.remove()
    setTimeout(() => URL.revokeObjectURL(url), 30_000)
  } catch (e) {
    flash(fileError(e))
  }
}

export async function openFile(rel: string, label = ''): Promise<void> {
  const name = label || uploadName(rel)
  const kind = fileKind(baseName(rel))
  if (kind === 'other') return downloadFile(rel, name)
  // A PDF: the browser's viewer, in a tab opened now (inside the click, so
  // no popup blocker) and pointed at the file once it's here.
  const tab = kind === 'pdf' ? window.open('', '_blank') : null
  if (kind !== 'pdf') {
    closeViewer()
    useViewer.setState({ viewer: { rel, name, kind, url: '', text: '', loading: true } })
  }
  try {
    const blob = await fetchFile(await freshToken(), rel, 'view')
    if (kind === 'pdf') {
      const url = URL.createObjectURL(new Blob([blob], { type: 'application/pdf' }))
      if (tab) tab.location.href = url
      else window.location.assign(url)
      setTimeout(() => URL.revokeObjectURL(url), 120_000)
      return
    }
    if (useViewer.getState().viewer?.rel !== rel) return
    if (kind === 'text') {
      const all = await blob.text()
      const text = all.length > TEXT_MAX ? all.slice(0, TEXT_MAX) + '\n\n…' : all
      useViewer.setState({ viewer: { rel, name, kind, url: '', text, loading: false } })
      return
    }
    // Pictures (svg too: an <img> never runs a script), audio and video.
    const url = URL.createObjectURL(blob)
    useViewer.setState({ viewer: { rel, name, kind, url, text: '', loading: false } })
  } catch (e) {
    tab?.close()
    closeViewer()
    flash(fileError(e))
  }
}

