// A screen for each way the chat can't go on: the page is gone or paused, the
// code was revoked or ran out, the agent is off or full, or the connection
// is lost. Where waiting helps, it tries again on its own.

import { useEffect, useRef, useState } from 'react'
import {
  CircleSlash, Clock, KeyRound, MoonStar, PauseCircle, PlugZap, RefreshCw, Users, WifiOff, type LucideIcon,
} from 'lucide-react'
import { retry, startOver, useStore, type BlockedKind } from './store'
import { Avatar, GhostButton, PrimaryButton, Stage } from './ui'

interface Screen {
  icon: LucideIcon
  title: string
  body: string
  /** Try again on its own after this many seconds. */
  auto?: number
  /** "Enter another code" (the code is the problem). */
  newCode?: boolean
  /** "Try again" (waiting may help). */
  again?: boolean
}

const SCREENS: Record<BlockedKind, Screen> = {
  gone: {
    icon: CircleSlash,
    title: 'This page isn’t available',
    body: 'The link may be mistyped, or the agent is no longer shared here.',
  },
  off: {
    icon: CircleSlash,
    title: 'This page isn’t available',
    body: 'Public pages are turned off on this server right now.',
    again: true,
  },
  paused: {
    icon: PauseCircle,
    title: 'Taking a short break',
    body: 'The owner has paused this agent for now. Please come back a little later.',
    again: true,
    auto: 120,
  },
  revoked: {
    icon: KeyRound,
    title: 'This code no longer works',
    body: 'Ask the person who gave it to you for a new one.',
    newCode: true,
  },
  expired: {
    icon: Clock,
    title: 'This code has expired',
    body: 'Ask the person who gave it to you for a new one.',
    newCode: true,
  },
  stopped: {
    icon: MoonStar,
    title: 'The agent is offline',
    body: 'It isn’t running right now. It may be back in a little while.',
    again: true,
    auto: 60,
  },
  restart: {
    icon: PlugZap,
    title: 'The agent needs a restart',
    body: 'Its owner has to restart it before it can chat here. Please try again later.',
    again: true,
  },
  capacity: {
    icon: Users,
    title: 'It’s busy right now',
    body: 'A lot of people are chatting at the moment. You’ll be let in as soon as there’s room.',
    again: true,
    auto: 20,
  },
  unreachable: {
    icon: WifiOff,
    title: 'Connection lost',
    body: 'We can’t reach the agent. Check your connection — we’ll keep trying.',
    again: true,
    auto: 15,
  },
}

function useCountdown(seconds: number | undefined, onDone: () => void): number {
  const [left, setLeft] = useState(seconds ?? 0)
  const done = useRef(onDone)
  useEffect(() => { done.current = onDone })
  useEffect(() => {
    if (!seconds) return
    const started = Date.now()
    const t = setInterval(() => {
      const rest = Math.max(0, seconds - Math.floor((Date.now() - started) / 1000))
      setLeft(rest)
      if (!rest) { clearInterval(t); done.current() }
    }, 250)
    return () => clearInterval(t)
  }, [seconds])
  return left
}

export function StateScreen() {
  const blocked = useStore((s) => s.blocked)
  const page = useStore((s) => s.page)
  const kind: BlockedKind = blocked?.kind ?? 'gone'
  const screen = SCREENS[kind]
  const [trying, setTrying] = useState(false)
  const again = () => { setTrying(true); void retry() }
  const left = useCountdown(screen.auto, again)

  // The browser came back online: try at once.
  useEffect(() => {
    if (!screen.again) return
    const on = () => { void retry() }
    window.addEventListener('online', on)
    return () => window.removeEventListener('online', on)
  }, [screen.again])

  const Icon = screen.icon
  // Paused: its owner's own words, when they wrote some, say it all.
  const owners = kind === 'paused' ? (page?.paused_message || '').trim() : ''
  const body = owners || screen.body
  // Flight Deck's own words (from the visitor API) when it has something
  // more specific to say: a sentence, not a code.
  const said = owners ? '' : (blocked?.message || '').trim()
  const detail = said.split(/\s+/).length >= 3 && said.length < 200 ? said : ''
  return (
    <Stage>
      <div className="pub-rise flex flex-col items-center text-center" role="alert">
        {page?.title ? (
          <div className="relative">
            <Avatar name={page.title} size={72} className={kind === 'paused' || kind === 'stopped' ? 'opacity-60 grayscale-[.4]' : ''} />
            <span className="absolute -right-2 -bottom-2 flex h-9 w-9 items-center justify-center rounded-full bg-pub-surface text-pub-soft shadow-[var(--pub-shadow)] ring-1 ring-pub-line">
              <Icon size={18} aria-hidden="true" />
            </span>
          </div>
        ) : (
          <span className="flex h-16 w-16 items-center justify-center rounded-3xl bg-pub-raised text-pub-soft">
            <Icon size={28} aria-hidden="true" />
          </span>
        )}
        <h1 className="mt-7 text-2xl font-semibold tracking-tight text-balance">{screen.title}</h1>
        <p data-testid="state-body" className={`mt-2 max-w-sm text-[15px] leading-relaxed text-pub-soft ${owners ? 'whitespace-pre-line break-words' : 'text-balance'}`}>{body}</p>
        {detail && detail !== body && <p className="mt-2 max-w-sm text-sm text-pub-faint">{detail}</p>}

        <div className="mt-8 flex w-full max-w-xs flex-col gap-2.5">
          {screen.again && (
            <PrimaryButton onClick={again} busy={trying}>
              <RefreshCw size={17} aria-hidden="true" /> Try again{screen.auto && left ? ` · ${left}s` : ''}
            </PrimaryButton>
          )}
          {screen.newCode && (
            <PrimaryButton onClick={() => void startOver()}><KeyRound size={17} aria-hidden="true" /> Enter another code</PrimaryButton>
          )}
          {screen.again && kind !== 'off' && kind !== 'restart' && (
            <GhostButton onClick={() => void startOver()}>Use a different code</GhostButton>
          )}
        </div>
      </div>
    </Stage>
  )
}
