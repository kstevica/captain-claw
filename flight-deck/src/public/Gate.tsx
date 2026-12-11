// Arrival: the agent's card and the access code — or, on a page that makes
// codes for new visitors, a Start button (the code field one tap away); then
// the visitor's name (and a new visitor's code, to keep); then a short
// welcome before the chat.

import { useEffect, useRef, useState, type ClipboardEvent, type FormEvent, type KeyboardEvent } from 'react'
import { ArrowRight, Check, Copy, Info, KeyRound } from 'lucide-react'
import type { ApiError, PageStatus } from './api'
import { ShareIcon } from './files'
import { useSharePage } from './share'
import { enterCode, saveName, startNew, useStore } from './store'
import { Avatar, PrimaryButton, PrivacyLine, Stage } from './ui'

const GROUPS = 3
const GROUP_LEN = 4

/** Upper case, the alphabet's lookalikes mapped (I and L are 1, O is 0, U is
 *  V), anything else dropped — as Flight Deck reads a code. */
function normalize(text: string): string {
  return text.toUpperCase()
    .replace(/[IL]/g, '1').replace(/O/g, '0').replace(/U/g, 'V')
    .replace(/[^0-9A-HJKMNP-TV-Z]/g, '')
}

function split(raw: string): string[] {
  return Array.from({ length: GROUPS }, (_, i) => raw.slice(i * GROUP_LEN, (i + 1) * GROUP_LEN))
}

function CodeField({ value, onChange, onSubmit, invalid, shake, disabled }: {
  value: string
  onChange: (raw: string) => void
  /** Enter, or a whole code pasted (submitted at once). */
  onSubmit: (code?: string) => void
  invalid: boolean
  /** Bumped on each refusal: the field shakes again. */
  shake: number
  disabled: boolean
}) {
  const refs = useRef<(HTMLInputElement | null)[]>([])
  const wrap = useRef<HTMLDivElement | null>(null)
  const blocks = split(value)

  useEffect(() => {
    const el = wrap.current
    if (!el || !shake) return
    el.classList.remove('pub-shake')
    void el.offsetWidth // restart the animation
    el.classList.add('pub-shake')
  }, [shake])

  const focusAt = (pos: number) => {
    const i = Math.min(GROUPS - 1, Math.floor(Math.min(pos, GROUPS * GROUP_LEN - 1) / GROUP_LEN))
    const el = refs.current[i]
    if (!el) return
    el.focus()
    const at = Math.min(GROUP_LEN, pos - i * GROUP_LEN)
    requestAnimationFrame(() => el.setSelectionRange(at, at))
  }

  /** Text typed or pasted into block i at the caret: the code re-flows across
   *  the blocks and the caret follows. */
  const insert = (i: number, text: string, start: number, end: number) => {
    const before = value.slice(0, i * GROUP_LEN + start)
    const after = value.slice(i * GROUP_LEN + end)
    const next = normalize(before + text + after).slice(0, GROUPS * GROUP_LEN)
    onChange(next)
    focusAt(normalize(before + text).length)
  }

  const onInput = (i: number, el: HTMLInputElement) => {
    const old = blocks[i]
    const typed = el.value
    const caret = el.selectionStart ?? typed.length
    // What was added: the new text around the caret, minus the old block.
    const added = typed.length - old.length
    if (added > 0) {
      const start = caret - added
      insert(i, typed.slice(start, caret), start, start)
    } else {
      const next = normalize(value.slice(0, i * GROUP_LEN) + typed + value.slice((i + 1) * GROUP_LEN))
      onChange(next.slice(0, GROUPS * GROUP_LEN))
      focusAt(i * GROUP_LEN + caret)
    }
  }

  const onPaste = (i: number, e: ClipboardEvent<HTMLInputElement>) => {
    const text = e.clipboardData.getData('text')
    if (!text) return
    e.preventDefault()
    const clean = normalize(text)
    // A whole code replaces what's there, wherever it's pasted.
    if (clean.length >= GROUPS * GROUP_LEN) {
      const whole = clean.slice(0, GROUPS * GROUP_LEN)
      onChange(whole)
      focusAt(GROUPS * GROUP_LEN)
      onSubmit(whole)
      return
    }
    const el = e.currentTarget
    insert(i, clean, el.selectionStart ?? 0, el.selectionEnd ?? 0)
  }

  const onKeyDown = (i: number, e: KeyboardEvent<HTMLInputElement>) => {
    const el = e.currentTarget
    const atStart = el.selectionStart === 0 && el.selectionEnd === 0
    const atEnd = el.selectionStart === el.value.length
    if (e.key === 'Enter') { e.preventDefault(); onSubmit(); return }
    if (e.key === 'Backspace' && atStart && i > 0) {
      e.preventDefault()
      const pos = i * GROUP_LEN
      onChange(value.slice(0, pos - 1) + value.slice(pos))
      focusAt(pos - 1)
    } else if (e.key === 'ArrowLeft' && atStart && i > 0) {
      e.preventDefault()
      focusAt(i * GROUP_LEN - 1)
    } else if (e.key === 'ArrowRight' && atEnd && i < GROUPS - 1) {
      e.preventDefault()
      focusAt((i + 1) * GROUP_LEN)
    }
  }

  return (
    <div ref={wrap} className="mt-2.5 flex items-center gap-2" role="group" aria-label="Access code">
      {blocks.map((block, i) => (
        <div key={i} className="contents">
          {i > 0 && <span className="text-lg text-pub-faint" aria-hidden="true">–</span>}
          <input
            ref={(el) => { refs.current[i] = el }}
            id={`code-${i}`}
            value={block}
            disabled={disabled}
            onChange={(e) => onInput(i, e.currentTarget)}
            onPaste={(e) => onPaste(i, e)}
            onKeyDown={(e) => onKeyDown(i, e)}
            onFocus={() => {
              // An empty block hands focus to the first unfilled one.
              const first = Math.min(value.length, GROUPS * GROUP_LEN - 1)
              if (!block && Math.floor(first / GROUP_LEN) < i) focusAt(first)
            }}
            aria-label={`Code, part ${i + 1} of ${GROUPS}`}
            aria-invalid={invalid || undefined}
            autoComplete="off"
            autoCorrect="off"
            autoCapitalize="characters"
            spellCheck={false}
            inputMode="text"
            enterKeyHint={i === GROUPS - 1 ? 'go' : 'next'}
            placeholder="····"
            className={`h-14 w-0 min-w-0 flex-1 rounded-2xl bg-pub-raised text-center font-mono text-[22px] font-semibold uppercase tracking-[0.18em] text-pub-ink outline-none ring-1 transition placeholder:tracking-[0.3em] placeholder:text-pub-faint/60 focus:bg-pub-surface focus:ring-2 focus:ring-pub-accent ${invalid ? 'ring-pub-danger/70' : 'ring-pub-line'}`}
          />
        </div>
      ))}
    </div>
  )
}

function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <label className="flex cursor-pointer select-none items-center justify-between gap-3 text-sm text-pub-soft">
      <span>{label}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative h-6 w-10 shrink-0 rounded-full transition-colors ${checked ? 'bg-pub-accent' : 'bg-pub-line'}`}
      >
        <span className={`absolute top-0.5 left-0.5 h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${checked ? 'translate-x-4' : ''}`} />
      </button>
    </label>
  )
}

const STATUS: Record<PageStatus, { dot: string; text: string } | null> = {
  open: { dot: 'bg-pub-ok', text: 'Online' },
  asleep: { dot: 'bg-pub-faint', text: 'Resting — wakes up when you start' },
  stopped: { dot: 'bg-pub-warn', text: 'Offline right now' },
  paused: null,
  gone: null,
}

function StatusPill({ status }: { status: PageStatus }) {
  const s = STATUS[status]
  if (!s) return null
  return (
    <span className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-pub-surface/70 px-2.5 py-1 text-xs font-medium text-pub-soft ring-1 ring-pub-line">
      <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} aria-hidden="true" />
      {s.text}
    </span>
  )
}

/** A text link inside the arrival card (Start ↔ the code field). */
/** Under the card: the page's own link, to pass on (share.ts). */
function ShareLink() {
  const s = useSharePage()
  if (!s.show) return null
  return (
    <button type="button" onClick={s.share} data-testid="share-page" aria-label={s.copied ? 'Link copied' : s.label}
      className="pub-fade mt-5 inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-sm font-medium text-pub-soft transition hover:bg-pub-hover hover:text-pub-ink">
      {s.copied ? <Check size={15} aria-hidden="true" /> : <ShareIcon size={15} />}
      {s.copied ? 'Link copied' : 'Share'}
    </button>
  )
}

function SwapLink({ onClick, disabled, children }: { onClick: () => void; disabled?: boolean; children: string }) {
  return (
    <button type="button" onClick={onClick} disabled={disabled}
      className="mx-auto mt-4 block rounded-lg px-2 py-1 text-sm font-medium text-pub-accent-text underline-offset-4 transition hover:underline disabled:opacity-50">
      {children}
    </button>
  )
}

export function Arrival() {
  const page = useStore((s) => s.page)
  const notice = useStore((s) => s.gateNotice)
  const auto = !!page?.auto
  // A page that makes codes opens on Start; a notice (a link's code that
  // didn't work, signed out) is about a code: the field.
  const [chosen, setMode] = useState<'new' | 'code'>(auto && !notice ? 'new' : 'code')
  // A page that stopped making codes meanwhile: the field.
  const mode = auto ? chosen : 'code'
  const [code, setCode] = useState('')
  const [remember, setRemember] = useState(true)
  const [error, setError] = useState('')
  const [shake, setShake] = useState(0)
  const [busy, setBusy] = useState(false)
  const complete = code.length === GROUPS * GROUP_LEN

  useEffect(() => {
    // The first block, ready to type into (not on a phone: the keyboard
    // would cover the card before the visitor has read it).
    if (mode === 'code' && window.matchMedia('(pointer: fine)').matches) document.getElementById('code-0')?.focus()
  }, [mode])

  const swap = (next: 'new' | 'code') => {
    setMode(next)
    setError('')
  }

  const begin = async () => {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      await startNew(remember)
    } catch (err) {
      setError((err as ApiError).message || 'Something went wrong. Try again.')
      setBusy(false)
    }
  }

  const submit = async (whole = code) => {
    const ready = whole.length === GROUPS * GROUP_LEN
    if (!ready || busy) {
      if (!ready && whole) { setError('A code has 12 characters.'); setShake((n) => n + 1) }
      return
    }
    setBusy(true)
    setError('')
    try {
      await enterCode(whole, remember)
    } catch (err) {
      const ex = err as ApiError
      setError(ex.code === 'bad_code' || ex.status === 404 && ex.code !== 'gone'
        ? 'That code doesn’t work here. Check it and try again.'
        : ex.message || 'Something went wrong. Try again.')
      setShake((n) => n + 1)
      setBusy(false)
    }
  }

  const title = page?.title || 'Agent'
  return (
    <Stage>
      <div className="pub-rise flex flex-col items-center text-center">
        <Avatar name={title} size={76} className="pub-pop" />
        <h1 className="mt-5 text-[26px] font-semibold leading-tight tracking-tight text-balance">{title}</h1>
        {page?.tagline && <p className="mt-2 max-w-sm text-[15px] leading-relaxed text-pub-soft text-balance">{page.tagline}</p>}
        {page && <StatusPill status={page.status} />}
      </div>

      <form
        onSubmit={(e) => { e.preventDefault(); void submit() }}
        className="pub-rise mt-8 w-full rounded-[28px] bg-pub-surface/85 p-5 shadow-[var(--pub-shadow)] ring-1 ring-pub-line backdrop-blur-xl sm:p-6"
        style={{ animationDelay: '80ms' }}
        noValidate
      >
        {notice && (
          <p className="mb-4 flex items-start gap-2 rounded-2xl bg-pub-accent-soft px-3.5 py-2.5 text-sm text-pub-ink">
            <Info size={16} className="mt-0.5 shrink-0 text-pub-accent-text" aria-hidden="true" />
            <span>{notice}</span>
          </p>
        )}
        {mode === 'new' ? (
          <>
            <p className="text-[15px] font-medium text-pub-ink">New here?</p>
            <p className="mt-1 text-sm leading-relaxed text-pub-soft">
              Start right away — no sign-up. You’ll get an access code of your own, to come back to your conversations later.
            </p>
            <p className="mt-2 min-h-5 text-sm text-pub-danger" role={error ? 'alert' : undefined}>{error}</p>
            <div className="mt-1 border-t border-pub-line pt-4">
              <Switch checked={remember} onChange={setRemember} label="Remember me on this device" />
            </div>
            <PrimaryButton type="button" className="mt-5 w-full" busy={busy} onClick={() => void begin()} autoFocus>
              Start chatting <ArrowRight size={18} aria-hidden="true" />
            </PrimaryButton>
            <SwapLink onClick={() => swap('code')} disabled={busy}>I have an access code</SwapLink>
          </>
        ) : (
          <>
            <label htmlFor="code-0" className="text-sm font-medium text-pub-ink">Your access code</label>
            <CodeField
              value={code}
              onChange={(v) => { setCode(v); if (error) setError('') }}
              onSubmit={(whole) => void submit(whole)}
              invalid={!!error}
              shake={shake}
              disabled={busy}
            />
            <p className={`mt-2 min-h-5 text-sm ${error ? 'text-pub-danger' : 'text-pub-faint'}`} role={error ? 'alert' : undefined}>
              {error || (auto ? 'The code you got here before, or from the agent’s owner.' : 'You’ll find it in the message that brought you here.')}
            </p>
            <div className="mt-3 border-t border-pub-line pt-4">
              <Switch checked={remember} onChange={setRemember} label="Remember me on this device" />
            </div>
            <PrimaryButton type="submit" className="mt-5 w-full" busy={busy} disabled={!complete}>
              Continue <ArrowRight size={18} aria-hidden="true" />
            </PrimaryButton>
            {auto && <SwapLink onClick={() => swap('new')} disabled={busy}>New here? Start without a code</SwapLink>}
          </>
        )}
      </form>

      <ShareLink />
      <PrivacyLine className="pub-fade mt-6 max-w-xs" />
    </Stage>
  )
}

/** A new visitor's code, just made: shown once, to keep. */
function NewCode({ code }: { code: string }) {
  const [copied, setCopied] = useState(false)
  const copy = () => {
    void navigator.clipboard?.writeText(code).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    })
  }
  return (
    <div className="pub-rise mt-7 w-full rounded-2xl bg-pub-surface/85 p-4 text-left shadow-[var(--pub-shadow)] ring-1 ring-pub-line" style={{ animationDelay: '40ms' }}>
      <p className="flex items-center gap-1.5 text-xs font-medium text-pub-soft">
        <KeyRound size={13} className="text-pub-accent-text" aria-hidden="true" /> Your access code
      </p>
      <div className="mt-1.5 flex items-center justify-between gap-3">
        <span className="select-all font-mono text-[20px] font-semibold tracking-[0.12em] text-pub-ink">{code}</span>
        <button type="button" onClick={copy}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-xl px-3 py-1.5 text-sm font-medium text-pub-ink ring-1 ring-pub-line transition hover:bg-pub-hover">
          {copied ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
          <span aria-live="polite">{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <p className="mt-2 text-xs leading-relaxed text-pub-faint">
        Keep it: it brings you back to your conversations on another device, or after you sign out.
      </p>
    </div>
  )
}

export function NameStep() {
  const title = useStore((s) => s.page?.title || 'the agent')
  const newCode = useStore((s) => s.newCode)
  const [name, setName] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const clean = name.trim()

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if (!clean || busy) return
    setBusy(true)
    setError('')
    try {
      await saveName(clean)
    } catch (err) {
      setError((err as ApiError).message || 'Couldn’t save that. Try again.')
      setBusy(false)
    }
  }

  return (
    <Stage>
      <div className="pub-rise flex flex-col items-center text-center">
        <Avatar name={title} size={64} />
        <h1 className="mt-5 text-[26px] font-semibold leading-tight tracking-tight">What should we call you?</h1>
        <p className="mt-2 max-w-sm text-[15px] leading-relaxed text-pub-soft text-balance">
          {title} will use this name when it talks with you.
        </p>
      </div>
      {newCode && <NewCode code={newCode} />}
      <form onSubmit={submit} className={`pub-rise w-full ${newCode ? 'mt-5' : 'mt-8'}`} style={{ animationDelay: '80ms' }}>
        <input
          autoFocus
          value={name}
          onChange={(e) => { setName(e.target.value); if (error) setError('') }}
          maxLength={60}
          autoComplete="given-name"
          enterKeyHint="go"
          placeholder="Your name"
          aria-label="Your name"
          aria-invalid={!!error || undefined}
          className="h-14 w-full rounded-2xl bg-pub-surface px-5 text-center text-lg text-pub-ink shadow-[var(--pub-shadow)] outline-none ring-1 ring-pub-line transition placeholder:text-pub-faint focus:ring-2 focus:ring-pub-accent"
        />
        <p className="mt-2 min-h-5 text-center text-sm text-pub-danger" role={error ? 'alert' : undefined}>{error}</p>
        <PrimaryButton type="submit" className="mt-2 w-full" busy={busy} disabled={!clean}>
          Start chatting <ArrowRight size={18} aria-hidden="true" />
        </PrimaryButton>
      </form>
      <PrivacyLine className="pub-fade mt-6 max-w-xs" />
    </Stage>
  )
}

export function Welcome() {
  const title = useStore((s) => s.page?.title || 'Agent')
  const name = useStore((s) => s.me?.name || '')
  return (
    <Stage>
      <div className="flex flex-col items-center text-center" aria-live="polite">
        <Avatar name={title} size={88} className="pub-pop" />
        <h1 className="pub-rise mt-7 text-3xl font-semibold tracking-tight" style={{ animationDelay: '180ms' }}>
          Welcome{name ? `, ${name}` : ''}
        </h1>
        <p className="pub-rise mt-2 text-pub-soft" style={{ animationDelay: '320ms' }}>{title} is ready for you.</p>
      </div>
    </Stage>
  )
}

export function BootScreen() {
  return (
    <div className="flex h-full items-center justify-center" aria-label="Loading">
      <span className="h-11 w-11 animate-pulse rounded-[14px] bg-pub-ink/10" />
    </div>
  )
}
