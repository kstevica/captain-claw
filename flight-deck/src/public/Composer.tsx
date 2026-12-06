// Where the visitor writes: a growing text box, files to send along (picked
// or dropped anywhere on the page), Send, and Stop while the agent answers.
//
// Enter sends on a computer (Shift-Enter for a new line); on a phone Enter is
// a new line and the button sends. ⌘/Ctrl-Enter always sends; Esc stops.

import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { ArrowUp, Clock, FileText, Paperclip, Square, X } from 'lucide-react'
import { clearAsk, peekAsk, send, stop, takePendingDraft, useStore } from './store'
import { formatBytes } from './text'
import { spentLine } from './quota'
import { addFiles, removePending, uploadRules, usePending, type Pending } from './uploads'

function Ring({ value }: { value: number }) {
  const r = 9
  const c = 2 * Math.PI * r
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true" className="-rotate-90">
      <circle cx="11" cy="11" r={r} fill="none" stroke="var(--pub-line)" strokeWidth="2.5" />
      <circle cx="11" cy="11" r={r} fill="none" stroke="var(--pub-accent)" strokeWidth="2.5" strokeLinecap="round"
        strokeDasharray={c} strokeDashoffset={c * (1 - Math.max(0.04, value))} className="transition-[stroke-dashoffset] duration-200" />
    </svg>
  )
}

function Attachment({ p }: { p: Pending }) {
  return (
    <div className={`pub-rise flex max-w-[15rem] items-center gap-2 rounded-2xl py-1.5 pr-1.5 pl-2.5 ring-1 ${p.error ? 'bg-pub-warn-soft ring-pub-warn/30' : 'bg-pub-raised ring-pub-line'}`}>
      {p.rel || p.error ? <FileText size={16} className={p.error ? 'text-pub-warn' : 'text-pub-accent-text'} aria-hidden="true" /> : <Ring value={p.progress} />}
      <div className="min-w-0 flex-1 leading-tight">
        <div className="truncate text-[13px] font-medium text-pub-ink">{p.name}</div>
        <div className={`truncate text-[11px] ${p.error ? 'text-pub-warn' : 'text-pub-faint'}`}>
          {p.error || (p.rel ? formatBytes(p.size) : `Uploading… ${Math.round(p.progress * 100)}%`)}
        </div>
      </div>
      <button type="button" onClick={() => removePending(p.key)} className="pub-icon-btn h-7 w-7 text-pub-faint hover:bg-pub-hover hover:text-pub-ink" aria-label={`Remove ${p.name}`}>
        <X size={14} />
      </button>
    </div>
  )
}

const finePointer = typeof window !== 'undefined' && window.matchMedia?.('(pointer: fine)').matches

export function Composer() {
  const title = useStore((s) => s.page?.title || 'the agent')
  const filesOn = useStore((s) => !!s.page?.files)
  const busy = useStore((s) => s.busy)
  const quota = useStore((s) => s.quota)
  const items = usePending((s) => s.items)
  // A question the link brought (#ask=…) waits in the box for the visitor to send.
  const [text, setText] = useState(peekAsk)
  useEffect(() => { clearAsk() }, [])
  const box = useRef<HTMLTextAreaElement | null>(null)
  const picker = useRef<HTMLInputElement | null>(null)
  const uploading = items.some((p) => !p.rel && !p.error)
  const ready = items.filter((p) => p.rel)
  const spent = spentLine(quota)
  const canSend = !busy && !uploading && !spent && (!!text.trim() || ready.length > 0)

  // Grow with the text, up to a third of the screen.
  useEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, Math.max(160, window.innerHeight * 0.36))}px`
  }, [text])

  // A message refused for the allowance comes back here.
  useEffect(() => useStore.subscribe((s, prev) => {
    if (s.messages === prev.messages || s.messages[s.messages.length - 1]?.kind !== 'quota') return
    const back = takePendingDraft()
    if (back) setText((t) => t || back)
  }), [])
  // So does one that never left the line (Stop, a full line, away too long).
  useEffect(() => useStore.subscribe((s, prev) => {
    if (s.returned && s.returned !== prev.returned) {
      const back = s.returned.text
      setText((t) => t || back)
    }
  }), [])
  const inLine = useStore((s) => !!s.line)

  useEffect(() => {
    if (finePointer) box.current?.focus()
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape' && useStore.getState().busy && !document.querySelector('[role=dialog]')) {
        e.preventDefault()
        stop()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const submit = () => {
    if (!canSend) return
    const files = ready.map((p) => ({ name: p.name, rel: p.rel }))
    if (send(text, files)) {
      setText('')
      usePending.setState({ items: items.filter((p) => !p.rel) })
      if (finePointer) box.current?.focus()
    }
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== 'Enter' || e.nativeEvent.isComposing) return
    if (e.metaKey || e.ctrlKey || (finePointer && !e.shiftKey)) {
      e.preventDefault()
      submit()
    }
  }

  if (spent) {
    return (
      <div className="pub-rise flex items-start gap-3 rounded-[26px] bg-pub-warn-soft px-5 py-4 ring-1 ring-pub-warn/25" role="status">
        <Clock size={18} className="mt-0.5 shrink-0 text-pub-warn" aria-hidden="true" />
        <div className="text-[15px] leading-relaxed text-pub-ink">
          <div className="font-semibold">That’s all for today</div>
          <div className="text-pub-soft">{spent}</div>
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-[26px] bg-pub-surface shadow-[var(--pub-shadow)] ring-1 ring-pub-line transition focus-within:ring-pub-accent/50">
      {items.length > 0 && (
        <div className="flex flex-wrap gap-2 px-3 pt-3">
          {items.map((p) => <Attachment key={p.key} p={p} />)}
        </div>
      )}
      <div className="flex items-end gap-1.5 p-2">
        {filesOn && (
          <>
            <button type="button" onClick={() => picker.current?.click()}
              className="pub-icon-btn h-10 w-10 shrink-0 text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="Attach files" title="Attach files">
              <Paperclip size={19} />
            </button>
            <input ref={picker} type="file" multiple hidden accept={uploadRules().extensions.join(',')}
              onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = '' }} />
          </>
        )}
        <textarea
          ref={box}
          rows={1}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          onPaste={(e) => { if (filesOn && e.clipboardData.files.length) { e.preventDefault(); addFiles(e.clipboardData.files) } }}
          placeholder={`Message ${title}…`}
          aria-label={`Message ${title}`}
          enterKeyHint={finePointer ? 'send' : 'enter'}
          className={`pub-scroll max-h-[36vh] min-h-10 flex-1 resize-none bg-transparent py-2 text-[16px] leading-6 text-pub-ink outline-none placeholder:text-pub-faint ${filesOn ? '' : 'pl-3'}`}
        />
        {busy ? (
          <button type="button" onClick={stop}
            className="pub-icon-btn h-10 w-10 shrink-0 bg-pub-ink text-pub-bg hover:opacity-85"
            aria-label={inLine ? 'Leave the line (Esc)' : 'Stop (Esc)'} title={inLine ? 'Leave the line (Esc)' : 'Stop (Esc)'}>
            <Square size={14} fill="currentColor" />
          </button>
        ) : (
          <button type="button" onClick={submit} disabled={!canSend}
            className="pub-icon-btn h-10 w-10 shrink-0 bg-pub-accent text-pub-accent-ink shadow-[0_6px_16px_-8px_var(--pub-accent)] hover:brightness-110 disabled:bg-pub-raised disabled:text-pub-faint disabled:shadow-none"
            aria-label="Send" title={finePointer ? 'Send (Enter)' : 'Send'}>
            <ArrowUp size={19} strokeWidth={2.4} />
          </button>
        )}
      </div>
    </div>
  )
}
