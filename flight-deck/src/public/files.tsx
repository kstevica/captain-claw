// The visitor's files on the page: a chip in a reply or a message, and the
// viewer it opens (pictures, audio, video; text files in fileViews.tsx). See
// fileActions.ts for what may show here and why. On a phone or tablet each
// also shares the file itself (share.ts).

import { useEffect } from 'react'
import { Code2, Download, FileText, Loader2, Share, Share2, X } from 'lucide-react'
import { closeViewer, downloadFile, formattedKind, openFile, textKind, toggleSource, useViewer } from './fileActions'
import { TextFile } from './fileViews'
import { SHARE, appleDevice, shareFile, useFileShares } from './share'
import { uploadName } from './text'

const APPLE = appleDevice()

/** The share icon this device's people know. */
export function ShareIcon({ size }: { size: number }) {
  return APPLE ? <Share size={size} aria-hidden="true" /> : <Share2 size={size} aria-hidden="true" />
}

/** Shares the file itself. Ready (highlighted): fetched, and the next tap shares it. */
export function FileShareButton({ rel, name, className }: { rel: string; name: string; className: string }) {
  const s = useFileShares((all) => all[rel])
  const armed = s?.state === 'ready' && s.armed
  return (
    <button type="button" className={className} data-ready={armed || undefined}
      onClick={(e) => { e.stopPropagation(); shareFile(rel, name) }}
      aria-label={`Share ${name}`} title="Share" aria-busy={s?.state === 'loading' || undefined}>
      {s?.state === 'loading' ? <Loader2 size={15} className="animate-spin" aria-hidden="true" /> : <ShareIcon size={15} />}
    </button>
  )
}

export function FileChip({ rel, label }: { rel: string; label?: string }) {
  const name = label?.trim() || uploadName(rel)
  const chip = (
    <button type="button" className="pub-chip" onClick={() => void openFile(rel, name)} title={name}>
      <FileText size={14} aria-hidden="true" />
      <span className="truncate">{name}</span>
    </button>
  )
  if (!SHARE) return chip
  return (
    <span className="pub-chip-split">
      {chip}
      <FileShareButton rel={rel} name={name} className="pub-chip-share" />
    </span>
  )
}

export function FileViewer() {
  const viewer = useViewer((s) => s.viewer)
  const open = !!viewer
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); closeViewer() } }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
  if (!viewer) return null
  return (
    <div
      className="pub-fade fixed inset-0 z-50 flex flex-col bg-black/80 backdrop-blur-sm"
      role="dialog" aria-modal="true" aria-label={viewer.name}
      onClick={(e) => { if (e.target === e.currentTarget) closeViewer() }}
    >
      <div className="flex items-center gap-3 px-4 py-3 text-white/90">
        <span className="min-w-0 flex-1 truncate text-sm font-medium">{viewer.name}</span>
        {!viewer.loading && formattedKind(viewer.kind) && (
          <button type="button" onClick={toggleSource} aria-pressed={viewer.raw}
            className="inline-flex h-9 items-center gap-1.5 rounded-full px-3 text-[13px] font-medium text-white/80 hover:bg-white/10 aria-pressed:bg-white/15 aria-pressed:text-white"
            title={viewer.raw ? 'Show it formatted' : 'Show the source'}>
            <Code2 size={16} aria-hidden="true" /> Source
          </button>
        )}
        {SHARE && (
          <FileShareButton rel={viewer.rel} name={viewer.name}
            className="pub-icon-btn text-white/80 hover:bg-white/10 data-[ready]:bg-white/15 data-[ready]:text-white" />
        )}
        <button type="button" className="pub-icon-btn text-white/80 hover:bg-white/10"
          onClick={() => void downloadFile(viewer.rel, viewer.name)} aria-label="Download">
          <Download size={18} />
        </button>
        <button type="button" className="pub-icon-btn text-white/80 hover:bg-white/10" onClick={closeViewer} aria-label="Close">
          <X size={20} />
        </button>
      </div>
      <div className="flex min-h-0 flex-1 items-center justify-center p-4 pt-0"
        onClick={(e) => { if (e.target === e.currentTarget) closeViewer() }}>
        {viewer.loading && <Loader2 className="animate-spin text-white/70" size={28} />}
        {!viewer.loading && viewer.kind === 'image' && (
          <img src={viewer.url} alt={viewer.name} className="max-h-full max-w-full rounded-xl object-contain shadow-2xl" />
        )}
        {!viewer.loading && viewer.kind === 'video' && (
          <video src={viewer.url} controls autoPlay className="max-h-full max-w-full rounded-xl shadow-2xl" />
        )}
        {!viewer.loading && viewer.kind === 'audio' && (
          <audio src={viewer.url} controls autoPlay className="w-full max-w-md" />
        )}
        {!viewer.loading && textKind(viewer.kind) && <TextFile viewer={viewer} />}
      </div>
    </div>
  )
}
