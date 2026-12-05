// Files the visitor is about to send: picked, pasted or dropped anywhere on
// the page, each uploaded to their folder on the agent at once, then sent
// with the message as attachment lines (text.ts attachmentLines).

import { create } from 'zustand'
import { uploadFile, type ApiError } from './api'
import { flash, freshToken, useStore } from './store'
import { formatBytes } from './text'

/** What Flight Deck takes (shared_workspace upload rules). */
const DEFAULT_EXTENSIONS = ['.csv', '.xlsx', '.xls', '.pdf', '.docx', '.doc', '.pptx', '.ppt', '.md', '.txt',
  '.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.mp4', '.mov', '.webm', '.mkv', '.avi', '.m4v']
const DEFAULT_MAX = 25 * 1024 * 1024
const MAX_FILES = 6

export interface Pending {
  key: string
  name: string
  size: number
  progress: number
  rel: string
  error: string
  abort: () => void
}

export const usePending = create<{ items: Pending[] }>(() => ({ items: [] }))
let seq = 0

function update(key: string, patch: Partial<Pending>): void {
  usePending.setState((s) => ({ items: s.items.map((p) => (p.key === key ? { ...p, ...patch } : p)) }))
}

export function removePending(key: string): void {
  const item = usePending.getState().items.find((p) => p.key === key)
  if (item && !item.rel && !item.error) item.abort()
  usePending.setState((s) => ({ items: s.items.filter((p) => p.key !== key) }))
}

export function uploadRules(): { extensions: string[]; max: number } {
  const up = useStore.getState().files?.upload
  return {
    extensions: up?.extensions?.length ? up.extensions : DEFAULT_EXTENSIONS,
    max: up?.max_bytes || DEFAULT_MAX,
  }
}

/** Files picked or dropped: each uploads to the visitor's folder at once. */
export function addFiles(list: FileList | File[]): void {
  const { page, lane } = useStore.getState()
  if (!page?.files) return
  const { extensions, max } = uploadRules()
  const room = MAX_FILES - usePending.getState().items.length
  const files = Array.from(list)
  if (files.length > room) flash(`Up to ${MAX_FILES} files at a time.`)
  for (const file of files.slice(0, Math.max(0, room))) {
    const ext = '.' + (file.name.split('.').pop() || '').toLowerCase()
    if (!extensions.includes(ext)) { flash(`${ext.toUpperCase().slice(1)} files can’t be sent here.`); continue }
    if (file.size > max) { flash(`${file.name} is larger than ${formatBytes(max)}.`); continue }
    if (!file.size) { flash(`${file.name} is empty.`); continue }
    seq += 1
    const key = `f${seq}`
    let abort = () => {}
    usePending.setState((s) => ({ items: [...s.items, { key, name: file.name, size: file.size, progress: 0, rel: '', error: '', abort: () => abort() }] }))
    void freshToken().then((token) => {
      if (!usePending.getState().items.some((p) => p.key === key)) return
      const up = uploadFile(token, file, lane, (f) => update(key, { progress: f }))
      abort = up.abort
      up.done
        .then((saved) => update(key, { rel: saved.id, progress: 1 }))
        .catch((e: ApiError) => {
          if (e.code === 'aborted') return
          update(key, { error: e.message || 'Upload failed' })
        })
    })
  }
}
