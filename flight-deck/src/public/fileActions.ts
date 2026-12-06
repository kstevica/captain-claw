// Opening the visitor's files: in the viewer (files.tsx, fileViews.tsx), in
// the browser's PDF viewer, or as a download.
//
// A file is fetched as a blob with the guest token in a header. What may
// show on this page is decided here, never by navigating to the blob (a
// blob: URL runs in this page's origin): pictures, audio and video play in
// the viewer; Markdown, CSV and HTML are read as text and shown formatted
// (HTML in a sandboxed frame: fileFormats.ts), with their source a tap
// away; other text shows as it is; a PDF opens in the browser's own viewer;
// everything else downloads.

import { create } from 'zustand'
import { fetchFile, type ApiError } from './api'
import { flash, freshToken } from './store'
import { baseName, uploadName } from './text'

const IMAGE_EXT = new Set(['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'svg'])
const VIDEO_EXT = new Set(['mp4', 'mov', 'webm', 'm4v'])
const AUDIO_EXT = new Set(['mp3', 'wav', 'ogg', 'm4a', 'aac', 'flac', 'opus'])
const MARKDOWN_EXT = new Set(['md', 'markdown', 'mdown', 'mkd'])
const HTML_EXT = new Set(['html', 'htm'])
const CSV_EXT = new Set(['csv', 'tsv'])
const TEXT_EXT = new Set([
  'txt', 'text', 'log', 'json', 'jsonl', 'ndjson', 'yaml', 'yml', 'xml', 'ics', 'toml', 'ini', 'cfg', 'conf',
  'properties', 'env', 'gitignore', 'tex', 'rst', 'srt', 'vtt', 'diff', 'patch',
  'py', 'js', 'mjs', 'cjs', 'ts', 'tsx', 'jsx', 'css', 'scss', 'less', 'sh', 'bash', 'zsh', 'ps1', 'bat', 'sql',
  'rs', 'go', 'java', 'kt', 'swift', 'c', 'h', 'cpp', 'hpp', 'cc', 'cs', 'rb', 'php', 'r', 'lua', 'pl', 'dart',
  'scala', 'vue', 'svelte', 'graphql', 'proto',
])
// Files people name without an extension.
const TEXT_NAMES = new Set(['dockerfile', 'makefile', 'readme', 'license', 'procfile', 'gemfile', 'changelog'])
const TEXT_MAX = 400_000

export type Kind = 'image' | 'video' | 'audio' | 'text' | 'markdown' | 'html' | 'csv' | 'pdf' | 'other'

export function fileKind(name: string): Kind {
  const lower = name.toLowerCase()
  const dot = lower.lastIndexOf('.')
  if (dot <= 0) return TEXT_NAMES.has(lower) ? 'text' : 'other'
  const ext = lower.slice(dot + 1)
  if (IMAGE_EXT.has(ext)) return 'image'
  if (VIDEO_EXT.has(ext)) return 'video'
  if (AUDIO_EXT.has(ext)) return 'audio'
  if (MARKDOWN_EXT.has(ext)) return 'markdown'
  if (HTML_EXT.has(ext)) return 'html'
  if (CSV_EXT.has(ext)) return 'csv'
  if (TEXT_EXT.has(ext)) return 'text'
  if (ext === 'pdf') return 'pdf'
  return 'other'
}

/** Read as text: shown as it is, or formatted with the source a tap away. */
export const textKind = (k: Kind) => k === 'text' || k === 'markdown' || k === 'html' || k === 'csv'
export const formattedKind = (k: Kind) => k === 'markdown' || k === 'html' || k === 'csv'

export interface Viewer {
  rel: string
  name: string
  kind: Kind
  url: string
  text: string
  loading: boolean
  cut: boolean // the text stops at TEXT_MAX: the start of a longer file
  raw: boolean // a formatted kind shown as its source
}

export const useViewer = create<{ viewer: Viewer | null }>(() => ({ viewer: null }))

function revoke(v: Viewer | null): void {
  if (v?.url) URL.revokeObjectURL(v.url)
}

/** Markdown, CSV or HTML: its source, or formatted again. */
export function toggleSource(): void {
  const v = useViewer.getState().viewer
  if (v && formattedKind(v.kind)) useViewer.setState({ viewer: { ...v, raw: !v.raw } })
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
    useViewer.setState({ viewer: { rel, name, kind, url: '', text: '', loading: true, cut: false, raw: false } })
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
    if (textKind(kind)) {
      const all = await blob.text()
      const cut = all.length > TEXT_MAX
      const text = cut ? all.slice(0, TEXT_MAX) : all
      useViewer.setState({ viewer: { rel, name, kind, url: '', text, loading: false, cut, raw: false } })
      return
    }
    // Pictures (svg too: an <img> never runs a script), audio and video.
    const url = URL.createObjectURL(blob)
    useViewer.setState({ viewer: { rel, name, kind, url, text: '', loading: false, cut: false, raw: false } })
  } catch (e) {
    tab?.close()
    closeViewer()
    flash(fileError(e))
  }
}

