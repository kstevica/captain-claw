// The visitor's files on the page: a chip in a reply or a message, and the
// viewer it opens (pictures, audio, video, text). See fileActions.ts for
// what may show here and why.

import { useEffect } from 'react'
import { Download, FileText, Loader2, X } from 'lucide-react'
import { closeViewer, downloadFile, openFile, useViewer } from './fileActions'
import { uploadName } from './text'

export function FileChip({ rel, label }: { rel: string; label?: string }) {
  const name = label?.trim() || uploadName(rel)
  return (
    <button type="button" className="pub-chip" onClick={() => void openFile(rel, name)} title={name}>
      <FileText size={14} aria-hidden="true" />
      <span className="truncate">{name}</span>
    </button>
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
        {!viewer.loading && viewer.kind === 'text' && (
          <pre className="pub-scroll h-full w-full max-w-4xl overflow-auto whitespace-pre-wrap break-words rounded-2xl bg-white p-5 font-mono text-[13px] leading-relaxed text-stone-800 shadow-2xl">
            {viewer.text}
          </pre>
        )}
      </div>
    </div>
  )
}
