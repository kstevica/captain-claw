// Small shared pieces of the public page.

import { useEffect, useState, type ButtonHTMLAttributes, type CSSProperties, type ReactNode } from 'react'
import { EMBED, type AgentPicture } from './api'
import { accentStyle } from './look'
import { Loader2, ShieldCheck } from 'lucide-react'
import { useStore } from './store'
import { initials, watcher } from './text'

export function Avatar({ name, size = 40, className = '', accent, picture }: {
  name: string
  size?: number
  className?: string
  /** Another agent's colour (default: this page's). */
  accent?: string
  /** Another agent's picture (default: this page's; null: its initials). */
  picture?: AgentPicture | null
}) {
  const own = useStore((s) => s.page?.picture ?? null)
  const shown = picture === undefined ? own : picture
  const image = shown && 'image' in shown ? shown.image : ''
  const [broken, setBroken] = useState('')
  const letters = initials(name)
  const style: CSSProperties = {
    width: size, height: size, borderRadius: size * 0.32, fontSize: size * (letters.length > 1 ? 0.36 : 0.42),
    ...(accent ? (accentStyle(accent) as CSSProperties) : {}),
  }
  let face: ReactNode = letters
  if (image && broken !== image) {
    face = (
      <img
        src={image}
        alt=""
        draggable={false}
        onError={() => setBroken(image)}
        className="absolute inset-0 h-full w-full object-cover"
        style={{ borderRadius: 'inherit' }}
      />
    )
  } else if (shown && 'emoji' in shown) {
    face = <span className="leading-none" style={{ fontSize: size * 0.55 }}>{shown.emoji}</span>
  }
  return (
    <span
      aria-hidden="true"
      className={`pub-avatar relative inline-flex shrink-0 select-none items-center justify-center overflow-hidden font-semibold tracking-tight ${className}`}
      style={style}
    >
      {face}
    </span>
  )
}

export function Spinner({ size = 16, className = '' }: { size?: number; className?: string }) {
  return <Loader2 size={size} className={`animate-spin ${className}`} aria-hidden="true" />
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { busy?: boolean; children: ReactNode }

export function PrimaryButton({ busy, children, className = '', disabled, ...rest }: ButtonProps) {
  return (
    <button
      {...rest}
      disabled={disabled || busy}
      className={`relative inline-flex h-12 items-center justify-center gap-2 rounded-2xl bg-pub-accent px-6 text-[15px] font-semibold text-pub-accent-ink shadow-[0_8px_24px_-12px_var(--pub-accent)] transition hover:brightness-110 active:scale-[.98] disabled:opacity-45 disabled:shadow-none disabled:hover:brightness-100 ${className}`}
    >
      {busy ? <Spinner size={18} /> : children}
    </button>
  )
}

export function GhostButton({ children, className = '', ...rest }: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      {...rest}
      className={`inline-flex h-11 items-center justify-center gap-2 rounded-2xl px-5 text-[15px] font-medium text-pub-ink ring-1 ring-pub-line transition hover:bg-pub-hover active:scale-[.98] ${className}`}
    >
      {children}
    </button>
  )
}

const CAPTAIN_SITE_URL = 'https://captain-claw.com'

/** "Powered by Captain", as on the deck's sign-in page; Captain's site opens in a new tab. */
export function PoweredBy() {
  return (
    <span data-testid="powered-by">
      Powered by{' '}
      <a href={CAPTAIN_SITE_URL} target="_blank" rel="noopener noreferrer"
        className="underline decoration-pub-line underline-offset-2 hover:text-pub-ink">Captain</a>
    </span>
  )
}

/** The page's promise to its visitor, shown wherever they sign in or type. With
 *  `hideAfter` (ms) it folds away once that time has passed: under the chat it
 *  takes room on a phone, and the menu keeps the same promise. */
export function PrivacyLine({ className = '', hideAfter }: { className?: string; hideAfter?: number }) {
  const disclaimer = useStore((s) => s.page?.disclaimer || '')
  const madeBy = useStore((s) => s.page?.made_by)
  const poweredBy = useStore((s) => !!s.page && s.page.powered_by !== false)
  const [hidden, setHidden] = useState(false)
  useEffect(() => {
    if (!hideAfter) return
    const timer = window.setTimeout(() => setHidden(true), hideAfter)
    return () => window.clearTimeout(timer)
  }, [hideAfter])
  const line = (
    <p className={`flex items-start justify-center gap-1.5 text-center text-xs leading-relaxed text-pub-faint ${className}`}>
      <ShieldCheck size={13} className="mt-[2px] shrink-0" aria-hidden="true" />
      <span>
        {madeBy && (
          <span data-testid="made-by">
            Made by {madeBy.path && /^\/u\/[a-z0-9-]+$/.test(madeBy.path)
              ? <a href={madeBy.path} target={EMBED ? '_blank' : undefined} rel={EMBED ? 'noopener' : undefined}
                  className="underline decoration-pub-line underline-offset-2 hover:text-pub-ink">{madeBy.name}</a>
              : madeBy.name}
            {madeBy.deck ? ` on ${madeBy.deck}` : ''}.{' '}
          </span>
        )}
        <span data-testid="who-sees">{watcher(madeBy)} can see your conversations.</span>
        {disclaimer && <> {disclaimer}</>}
        {poweredBy && <> <span aria-hidden="true">·</span> <PoweredBy /></>}
      </span>
    </p>
  )
  if (!hideAfter) return line
  return (
    <div data-testid="privacy-line" data-hidden={hidden || undefined} inert={hidden} aria-hidden={hidden || undefined}
      className={`grid transition-[grid-template-rows,opacity] duration-500 ease-out motion-reduce:transition-none ${hidden ? 'grid-rows-[0fr] opacity-0' : 'grid-rows-[1fr] opacity-100'}`}>
      <div className="min-h-0 overflow-hidden">{line}</div>
    </div>
  )
}

export function Toast() {
  const toast = useStore((s) => s.toast)
  if (!toast) return null
  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-28 z-40 flex justify-center px-4" role="status" aria-live="polite">
      <div key={toast} className="pub-rise max-w-md rounded-2xl bg-pub-ink px-4 py-2.5 text-sm font-medium text-pub-bg shadow-lg">
        {toast}
      </div>
    </div>
  )
}

/** A centred page with the accent's light behind it. */
export function Stage({ children, className = '', wide = false }: { children: ReactNode; className?: string; wide?: boolean }) {
  return (
    <div className="pub-aura flex min-h-full flex-col overflow-y-auto">
      <main className={`mx-auto flex w-full flex-1 flex-col items-center justify-center px-6 py-[max(2.5rem,env(safe-area-inset-top))] ${wide ? 'max-w-lg' : 'max-w-md'} ${className}`}>
        {children}
      </main>
    </div>
  )
}
