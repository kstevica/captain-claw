// Where the visitor writes: a growing text box, files to send along (picked
// or dropped anywhere on the page), Send, and Stop while the agent answers.
// With voice on (public_voice): a mic where Send is while the box is empty
// (a voice message, sent as its text), and a switch to hear answers read aloud.
//
// Enter sends on a computer (Shift-Enter for a new line); on a phone Enter is
// a new line and the button sends. ⌘/Ctrl-Enter always sends; Esc stops.

import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { ArrowUp, Clock, FileText, Loader2, Mic, Paperclip, Square, Volume2, VolumeX, X } from 'lucide-react'
import { clearAsk, flash, peekAsk, send, sendVoice, setReadAloud, stop, takePendingDraft, useStore } from './store'
import { formatBytes } from './text'
import { spentLine } from './quota'
import { addFiles, removePending, uploadRules, usePending, type Pending } from './uploads'
import { RECORD_MAX_S, cancelRecording, canRecord, startRecording, stopRecording, unlock, useVoice } from './voice'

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
const recordable = canRecord()

const clock = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`

/** Hear answers read aloud: on and off, lit while it speaks. */
function ReadAloud() {
  const reading = useVoice((s) => s.reading)
  const speaking = useVoice((s) => s.speaking)
  const label = reading ? 'Stop reading answers aloud' : 'Read answers aloud'
  return (
    <button type="button" onClick={() => setReadAloud(!reading)} aria-pressed={reading} data-testid="read-aloud"
      className={`pub-icon-btn h-10 w-10 shrink-0 hover:bg-pub-hover ${reading ? 'text-pub-accent-text' : 'text-pub-faint hover:text-pub-ink'}`}
      aria-label={label} title={label}>
      {reading ? <Volume2 size={19} className={speaking ? 'animate-pulse' : ''} /> : <VolumeX size={19} />}
    </button>
  )
}

/** A voice message being recorded, or turned into text. */
function Recording({ onCancel, onSend }: { onCancel: () => void; onSend: () => void }) {
  const since = useVoice((s) => s.recordingSince)
  const transcribing = useVoice((s) => s.transcribing)
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!since) return
    const t = setInterval(() => setNow(Date.now()), 250)
    return () => clearInterval(t)
  }, [since])
  const secs = since ? Math.max(0, Math.floor((now - since) / 1000)) : 0
  const sendNow = useRef(onSend)
  useEffect(() => { sendNow.current = onSend })
  useEffect(() => { if (since && secs >= RECORD_MAX_S) sendNow.current() }, [since, secs])
  if (transcribing) {
    return (
      <div className="flex min-h-14 items-center gap-2.5 px-4 text-[15px] text-pub-soft" role="status" data-testid="voice-transcribing">
        <Loader2 size={18} className="animate-spin text-pub-accent-text" aria-hidden="true" />
        Turning your voice into text…
      </div>
    )
  }
  return (
    <div className="flex items-center gap-1.5 p-2" data-testid="voice-recording">
      <button type="button" onClick={onCancel}
        className="pub-icon-btn h-10 w-10 shrink-0 text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="Cancel the voice message" title="Cancel">
        <X size={19} />
      </button>
      <div className="flex min-w-0 flex-1 items-center gap-2.5 px-1 text-[15px]" role="status">
        <span className="h-2.5 w-2.5 shrink-0 animate-pulse rounded-full bg-red-500" aria-hidden="true" />
        <span className="font-medium tabular-nums text-pub-ink">{clock(secs)}</span>
        <span className="truncate text-pub-faint">Recording… {RECORD_MAX_S - secs < 15 ? `${RECORD_MAX_S - secs} s left` : ''}</span>
      </div>
      <button type="button" onClick={onSend}
        className="pub-icon-btn h-10 w-10 shrink-0 bg-pub-accent text-pub-accent-ink shadow-[0_6px_16px_-8px_var(--pub-accent)] hover:brightness-110"
        aria-label="Send the voice message" title="Send">
        <ArrowUp size={19} strokeWidth={2.4} />
      </button>
    </div>
  )
}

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
  const voiceOn = useStore((s) => !!s.page?.voice?.on)
  const recording = useVoice((s) => s.recordingSince > 0 || s.transcribing)
  // An empty box: the mic where Send is.
  const micHere = voiceOn && recordable && !busy && !text.trim() && !items.length

  const record = async () => {
    if (useVoice.getState().reading) unlock()  // a tap: the answer's sound may start
    const why = await startRecording()
    if (why) flash(why)
  }
  const sendRecording = async () => {
    const audio = await stopRecording()
    if (audio) await sendVoice(audio)
  }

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
      if (e.key === 'Escape' && useVoice.getState().recordingSince) {
        e.preventDefault()
        cancelRecording()
        return
      }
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

  if (recording) {
    return (
      <div className="rounded-[26px] bg-pub-surface shadow-[var(--pub-shadow)] ring-1 ring-pub-accent/40">
        <Recording onCancel={cancelRecording} onSend={() => void sendRecording()} />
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
        {voiceOn && <ReadAloud />}
        {busy ? (
          <button type="button" onClick={stop}
            className="pub-icon-btn h-10 w-10 shrink-0 bg-pub-ink text-pub-bg hover:opacity-85"
            aria-label={inLine ? 'Leave the line (Esc)' : 'Stop (Esc)'} title={inLine ? 'Leave the line (Esc)' : 'Stop (Esc)'}>
            <Square size={14} fill="currentColor" />
          </button>
        ) : micHere ? (
          <button type="button" onClick={() => void record()} data-testid="voice-record"
            className="pub-icon-btn h-10 w-10 shrink-0 bg-pub-accent text-pub-accent-ink shadow-[0_6px_16px_-8px_var(--pub-accent)] hover:brightness-110"
            aria-label="Record a voice message" title="Record a voice message">
            <Mic size={19} strokeWidth={2.2} />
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
