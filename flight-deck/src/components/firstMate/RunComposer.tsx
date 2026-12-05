import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { Database, FileText, Loader2, MessageSquareText, Paperclip, SendHorizontal, Upload } from 'lucide-react'
import { sendRunMessage, type RunMessage } from '../../services/firstMate'
import { contextApi } from '../../services/contextApi'
import { AddDataPanel } from '../context/AddData'
import { AttachmentList, useAttachments, type Stager } from '../crew/CrewAttachments'
import { errText } from './ui'

// Telling a run something while it goes: words, files, or both, at the bottom of its
// card. The step working now gets it at once; every step after it reads it, and so do
// the planner, a fix round and the reviewers. The files go into its extra/ folder.
// What was sent shows above the box (and in Activity), newest last.

const CONTEXT_STAGER: Stager = { upload: contextApi.upload, drop: contextApi.drop }
const SHOWN = 2

/** "step-8" → "Step 8"; anything else as it is. */
function stepName(key: string): string {
  const m = /^step-(\d+)$/.exec(key)
  return m ? `Step ${m[1]}` : key
}

function listText(keys: string[]): string {
  const names = keys.map(stepName)
  return names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`
}

function clock(ts: number): string {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

/** What happened to a message, in words. */
function toldText(m: Pick<RunMessage, 'told'>, going: boolean): string {
  if (m.told.length) return `${listText(m.told)} got it while working; the steps after read it too`
  return going ? 'The next step to start reads it' : 'It reads this when it goes on'
}

function Sent({ m, going }: { m: RunMessage; going: boolean }) {
  return (
    <li className="ml-auto w-fit max-w-[min(100%,40rem)] rounded-2xl rounded-br-md border border-violet-500/25 bg-violet-500/[0.07] px-3 py-2">
      {m.text && <p className="whitespace-pre-wrap break-words text-[13px] leading-relaxed text-zinc-200">{m.text}</p>}
      {m.files.length > 0 && (
        <ul className={`flex flex-wrap gap-1.5 ${m.text ? 'mt-1.5' : ''}`} aria-label="Files sent with it">
          {m.files.map((name) => (
            <li key={name} className="inline-flex max-w-full items-center gap-1 rounded-lg bg-[var(--fd-hover)] px-1.5 py-0.5 text-[11px] text-zinc-400">
              <FileText className="h-3 w-3 shrink-0" /><span className="truncate">{name}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-1 text-[11px] text-zinc-500">
        <span className="tabular-nums">{clock(m.ts)}</span> · {toldText(m, going)}
      </p>
    </li>
  )
}

export function RunComposer({ runId, going, messages, onSent }: {
  runId: string
  /** False for a stopped run that can go on: it reads these when it does. */
  going: boolean
  messages: RunMessage[]
  onSent: (m: RunMessage) => void
}) {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [all, setAll] = useState(false)
  const [menu, setMenu] = useState(false)
  const [panel, setPanel] = useState(false)
  const box = useRef<HTMLTextAreaElement>(null)
  const picker = useRef<HTMLInputElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const attachments = useAttachments(false, CONTEXT_STAGER)

  // What wasn't sent is let go of with the card.
  const unsent = useRef<string[]>([])
  useEffect(() => { unsent.current = attachments.ids })
  useEffect(() => () => { for (const id of unsent.current) contextApi.drop(id).catch(() => {}) }, [])

  // The box grows with what's written, up to a point.
  useEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 192)}px`
  }, [text])

  useEffect(() => {
    if (!menu) return
    const away = (ev: MouseEvent) => { if (!menuRef.current?.contains(ev.target as Node)) setMenu(false) }
    const esc = (ev: globalThis.KeyboardEvent) => { if (ev.key === 'Escape') { ev.stopPropagation(); setMenu(false) } }
    document.addEventListener('mousedown', away)
    window.addEventListener('keydown', esc, true)
    return () => { document.removeEventListener('mousedown', away); window.removeEventListener('keydown', esc, true) }
  }, [menu])

  const uploading = attachments.files.some((f) => !f.id && !f.error)
  const canSend = !busy && attachments.ready && (!!text.trim() || attachments.files.length > 0)

  const send = async (ev?: FormEvent) => {
    ev?.preventDefault()
    if (!canSend) return
    setBusy(true)
    setError('')
    try {
      const m = await sendRunMessage(runId, text.trim(), attachments.ids)
      attachments.clear()  // the run has them now
      setText('')
      onSent(m)
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
      box.current?.focus()
    }
  }

  const onKey = (ev: KeyboardEvent<HTMLTextAreaElement>) => {
    if (ev.key === 'Enter' && !ev.shiftKey && !ev.nativeEvent.isComposing) {
      ev.preventDefault()
      void send()
    }
  }

  const shown = all ? messages : messages.slice(-SHOWN)
  const item = 'flex w-full items-start gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm text-zinc-200 transition-colors hover:bg-[var(--fd-hover)]'

  return (
    <section aria-label="Message this run" className="border-t border-[var(--fd-line)] bg-[var(--fd-surface-raised)] px-3 pb-3 pt-2.5 @2xl:px-4">
      {messages.length > 0 && (
        <div className="mb-2.5">
          {messages.length > SHOWN && (
            <button type="button" onClick={() => setAll((a) => !a)}
              className="mb-1.5 text-[11px] font-medium text-zinc-500 transition-colors hover:text-zinc-200">
              {all ? 'Show only the latest' : `Show all ${messages.length} messages you sent`}
            </button>
          )}
          <ul className="space-y-1.5" aria-label="What you sent this run">
            {shown.map((m) => <Sent key={m.id} m={m} going={going} />)}
          </ul>
        </div>
      )}

      <form onSubmit={send} onDragOver={attachments.onDragOver} onDrop={attachments.onDrop}>
        <input ref={picker} type="file" multiple onChange={attachments.onPick} className="hidden" aria-hidden="true" tabIndex={-1} />
        <div className="flex items-end gap-1.5 rounded-2xl border border-[var(--fd-line)] bg-[var(--fd-surface)] p-1.5 transition-colors focus-within:border-violet-500/50">
          <div ref={menuRef} className="relative shrink-0">
            <button type="button" onClick={() => setMenu((m) => !m)} title="Attach files" aria-label="Attach files"
              aria-haspopup="menu" aria-expanded={menu}
              className="flex h-8 w-8 items-center justify-center rounded-xl text-zinc-500 transition-colors hover:bg-[var(--fd-hover)] hover:text-zinc-200">
              <Paperclip className="h-4 w-4" />
            </button>
            {menu && (
              <div role="menu" className="absolute bottom-full left-0 z-20 mb-2 w-72 rounded-xl border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] p-1 shadow-xl">
                <button type="button" role="menuitem" className={item} onClick={() => { setMenu(false); picker.current?.click() }}>
                  <Upload className="mt-0.5 h-4 w-4 shrink-0 text-zinc-500" />Files from this computer
                </button>
                <button type="button" role="menuitem" className={item} onClick={() => { setMenu(false); setPanel(true) }}>
                  <Database className="mt-0.5 h-4 w-4 shrink-0 text-violet-600 dark:text-violet-300" />
                  <span>Add data…<span className="block text-[11px] text-zinc-500">Paste, links, agents' files, Flight Deck, a conversation</span></span>
                </button>
              </div>
            )}
          </div>
          <textarea ref={box} value={text} rows={1} maxLength={4000}
            onChange={(e) => setText(e.target.value)} onKeyDown={onKey} onPaste={attachments.onPaste}
            aria-label="Message to this run"
            placeholder={going ? 'Tell this run something: the step working now gets it…' : 'Tell this run something: it reads it when it goes on…'}
            className="max-h-48 min-h-8 flex-1 resize-none bg-transparent px-1 py-1.5 text-[13px] leading-relaxed text-zinc-100 outline-none placeholder:text-zinc-500" />
          <button type="submit" disabled={!canSend} aria-label="Send to the run" title={uploading ? 'Waiting for the files to go up' : 'Send (Enter)'}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-600 text-white shadow-sm transition-colors hover:bg-violet-500 disabled:bg-zinc-500/25 disabled:text-zinc-500 disabled:shadow-none">
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <SendHorizontal className="h-4 w-4" />}
          </button>
        </div>
        {attachments.files.length > 0 && (
          <div className="mt-2"><AttachmentList files={attachments.files} onRemove={attachments.remove} /></div>
        )}
        {error
          ? <p role="alert" className="mt-1.5 text-xs text-red-700 dark:text-red-300">{error}</p>
          : (
            <p className="mt-1.5 flex items-center gap-1.5 text-[11px] text-zinc-500">
              <MessageSquareText className="h-3 w-3 shrink-0" />
              {going
                ? 'Goes to the step working now and every step after it. Files go into its extra/ folder.'
                : 'It’s stopped: it reads this when you press Continue. Files go into its extra/ folder.'}
            </p>
          )}
      </form>

      {panel && (
        <AddDataPanel title="Attach to your message" start="paste"
          subtitle="They go into the run's extra/ folder with your message, as information for its steps."
          action={(n) => (n ? `Attach ${n}` : 'Attach')}
          onDone={(staged) => { attachments.addStaged(staged) }}
          onClose={() => setPanel(false)} />
      )}
    </section>
  )
}
