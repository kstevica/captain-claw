// A creator's page (/u/<handle>; creators mode C5): who they are, then their
// public agents open now. Each card opens that agent's page. A visitor
// already signed in on one of this creator's agents moves to another with
// the same code (Flight Deck allows it only between one owner's agents), so
// they stay one visitor, with one name and one memory.

import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { ArrowRight, ArrowUpRight, CircleSlash, KeyRound, RefreshCw, WifiOff } from 'lucide-react'
import {
  ApiError, getCreator, goFrom, refreshAt, type CreatorAgent, type CreatorView, type Session,
} from './api'
import { accentStyle } from './look'
import { Avatar, GhostButton, PoweredBy, Spinner } from './ui'
import { forgetVisit, recentVisits } from './visits'

/** Signed in on one of the creator's agents already. */
interface Known {
  /** The page whose cookie signed them in. */
  from: string
  token: string
  at: number
  name: string
  /** Pages their code opens, and more of the creator's it may add. */
  opens: Set<string>
  more: Set<string>
}

const FRESH_MS = 10 * 60_000   // the token lasts 15 minutes
const TRIES = 3                // pages tried for a session

function knownFrom(slug: string, s: Session): Known {
  return {
    from: slug, token: s.token, at: Date.now(), name: s.me.name || '',
    opens: new Set((s.me.agents || []).map((a) => a.slug)),
    more: new Set((s.me.more || []).map((a) => a.slug)),
  }
}

type Load = { state: 'loading' } | { state: 'gone' } | { state: 'offline' } | { state: 'ready'; view: CreatorView }

function Presence({ status }: { status: CreatorAgent['status'] }) {
  if (status === 'open') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-pub-faint">
        <span className="h-1.5 w-1.5 rounded-full bg-pub-ok" aria-hidden="true" />
        Online
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-pub-faint">
      <span className="h-1.5 w-1.5 rounded-full bg-pub-faint" aria-hidden="true" />
      Wakes up when you write
    </span>
  )
}

function Card({ a, index, known, busy, onGo }: {
  a: CreatorAgent
  index: number
  /** The visitor's code already opens it, or may add it. */
  known: boolean
  busy: boolean
  onGo: (e: MouseEvent<HTMLAnchorElement>, a: CreatorAgent, href: string) => void
}) {
  const about = a.tagline || a.greeting
  const label = known ? 'Continue' : a.auto ? 'Start a conversation' : 'Enter your code'
  return (
    <li style={{ ...accentStyle(a.accent), animationDelay: `${80 + index * 50}ms` }}
      className="pub-rise group relative flex min-w-0 flex-col rounded-[22px] bg-pub-surface p-5 shadow-sm ring-1 ring-pub-line transition hover:-translate-y-0.5 hover:shadow-[var(--pub-shadow)]"
      data-testid="creator-agent">
      <div className="flex items-center gap-3">
        <Avatar name={a.title} size={46} accent={a.accent} picture={a.picture ?? null} />
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-[16px] font-semibold text-pub-ink">
            <a href={a.path} onClick={(e) => onGo(e, a, a.path)}
              className="rounded-md after:absolute after:inset-0 after:rounded-[22px] focus-visible:outline-none focus-visible:after:ring-2 focus-visible:after:ring-[var(--pub-accent)]">
              {a.title}
            </a>
          </h2>
          <Presence status={a.status} />
        </div>
      </div>
      {about && <p className="mt-3 line-clamp-2 text-sm leading-relaxed text-pub-soft">{about}</p>}
      {a.starters.length > 0 && (
        <ul className="relative z-10 mt-4 flex flex-wrap gap-2">
          {a.starters.slice(0, 2).map((s) => {
            const href = `${a.path}#ask=${encodeURIComponent(s)}`
            return (
              <li key={s} className="min-w-0 max-w-full">
                <a href={href} onClick={(e) => onGo(e, a, href)} title={`Ask ${a.title}: ${s}`}
                  className="flex min-w-0 items-center gap-1.5 rounded-full bg-pub-raised px-3 py-1.5 text-[12.5px] text-pub-soft ring-1 ring-pub-line transition hover:text-pub-ink">
                  <span className="truncate">{s}</span>
                  <ArrowUpRight size={13} className="shrink-0 text-pub-faint" aria-hidden="true" />
                </a>
              </li>
            )
          })}
        </ul>
      )}
      <div className="mt-auto flex items-center justify-between pt-5 text-sm font-medium text-pub-ink">
        <span className="inline-flex items-center gap-1.5">
          {!known && !a.auto && <KeyRound size={14} aria-hidden="true" className="text-pub-faint" />}
          {label}
          {busy
            ? <Spinner size={15} />
            : <ArrowRight size={16} aria-hidden="true" style={{ color: 'var(--pub-accent)' }} className="transition-transform group-hover:translate-x-0.5" />}
        </span>
        {!known && !a.auto && <span className="text-xs text-pub-faint">Code from its owner</span>}
      </div>
    </li>
  )
}

function Screen({ icon: Icon, title, body, onRetry }: {
  icon: typeof CircleSlash; title: string; body: string; onRetry?: () => void
}) {
  return (
    <div className="pub-aura flex min-h-full flex-col items-center justify-center px-6 py-16 text-center">
      <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-pub-raised text-pub-faint">
        <Icon size={26} aria-hidden="true" />
      </span>
      <h1 className="mt-5 text-xl font-semibold text-pub-ink">{title}</h1>
      <p className="mt-2 max-w-sm text-[15px] leading-relaxed text-pub-soft">{body}</p>
      {onRetry && (
        <GhostButton onClick={onRetry} className="mt-6"><RefreshCw size={16} aria-hidden="true" /> Try again</GhostButton>
      )}
    </div>
  )
}

export function CreatorPage({ handle: first }: { handle: string }) {
  const [load, setLoad] = useState<Load>({ state: 'loading' })
  const [tick, setTick] = useState(0)
  const [known, setKnown] = useState<Known | null>(null)
  const [busy, setBusy] = useState('')
  const handle = useRef(first)

  // The page; an address the creator let go leads to their new one.
  useEffect(() => {
    let stop = false
    const read = async () => {
      for (let hop = 0; hop < 2; hop++) {
        const r = await getCreator(handle.current)
        if (!('moved' in r)) return r
        handle.current = r.moved
        window.history.replaceState(null, '', `/u/${encodeURIComponent(r.moved)}${window.location.hash}`)
      }
      throw new ApiError(404, 'gone', '')
    }
    read().then(
      (view) => { if (!stop) setLoad({ state: 'ready', view }) },
      (e: unknown) => {
        if (stop) return
        setLoad({ state: (e as ApiError).status === 0 ? 'offline' : 'gone' })
      },
    )
    return () => { stop = true }
  }, [tick])

  const view = load.state === 'ready' ? load.view : null

  useEffect(() => {
    if (view) document.title = `${view.name} · ${view.deck}`
  }, [view])

  // Signed in on one of these agents already: the most recent one's session.
  useEffect(() => {
    if (!view) return
    let stop = false
    const find = async () => {
      for (const slug of recentVisits(view.agents.map((a) => a.slug)).slice(0, TRIES)) {
        try {
          const s = await refreshAt(slug)
          return knownFrom(slug, s)
        } catch (e) {
          if ((e as ApiError).status === 401) forgetVisit(slug)
        }
      }
      return null
    }
    find().then((k) => { if (!stop && k) setKnown(k) }, () => { /* the cards open as for anyone */ })
    return () => { stop = true }
  }, [view])

  const go = async (e: MouseEvent<HTMLAnchorElement>, a: CreatorAgent, href: string) => {
    if (!known || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    const opens = known.opens.has(a.slug)
    // Its own page's cookie signs them in there; another code can't be joined.
    if (a.slug === known.from || (!opens && !known.more.has(a.slug))) return
    e.preventDefault()
    if (busy) return
    setBusy(a.slug)
    const hash = href.includes('#') ? href.slice(href.indexOf('#')) : ''
    try {
      let k = known
      if (Date.now() - k.at > FRESH_MS) {
        k = knownFrom(k.from, await refreshAt(k.from))
        setKnown(k)
      }
      const r = await goFrom(k.from, k.token, a.slug, !opens)
      window.location.assign(r.path + hash)
    } catch {
      // Not with this code after all: the page as for anyone.
      window.location.assign(href)
    }
  }

  if (load.state === 'loading') {
    return <div className="pub-boot flex min-h-full items-center justify-center" aria-label="Loading"><Spinner size={22} className="text-pub-faint" /></div>
  }
  if (load.state === 'gone') {
    return <Screen icon={CircleSlash} title="This page isn’t available"
      body="The link may be mistyped, or this creator’s page is no longer here." />
  }
  if (load.state === 'offline' || !view) {
    return <Screen icon={WifiOff} title="Can’t reach this page right now"
      body="Check your connection and try again." onRetry={() => { setLoad({ state: 'loading' }); setTick((n) => n + 1) }} />
  }

  const anyAuto = view.agents.some((a) => a.auto)
  return (
    <div className="pub-aura min-h-full overflow-y-auto">
      <div className="mx-auto flex min-h-full w-full max-w-5xl flex-col px-5 sm:px-8">
        <header className="pub-fade flex items-center justify-between gap-3 py-5">
          <span className="truncate text-sm font-semibold text-pub-soft">{view.deck}</span>
          {anyAuto && (
            <span className="shrink-0 rounded-full bg-pub-surface px-3 py-1 text-xs font-medium text-pub-soft ring-1 ring-pub-line">
              No account needed
            </span>
          )}
        </header>

        <section className="pub-rise flex flex-col items-center pb-10 pt-6 text-center sm:pt-10">
          <Avatar name={view.name} size={88} picture={view.picture ?? null} />
          <h1 className="mt-5 break-words text-[30px] font-semibold leading-tight tracking-tight text-pub-ink sm:text-[38px]" data-testid="creator-name">
            {view.name}
          </h1>
          {view.bio && <p className="mt-2 max-w-xl text-[15px] leading-relaxed text-pub-soft text-balance sm:text-base">{view.bio}</p>}
          {known && (
            <p className="mt-5 max-w-md rounded-2xl bg-pub-accent-soft px-4 py-2 text-sm text-pub-accent-text text-balance" data-testid="creator-known">
              {known.name ? `Welcome back, ${known.name}. ` : 'Welcome back. '}
              Your code goes with you to {view.name}’s other agents.
            </p>
          )}
        </section>

        {view.agents.length ? (
          <ul className={`grid flex-1 grid-cols-1 content-start gap-4 pb-12 ${view.agents.length === 1 ? 'mx-auto w-full max-w-md' : 'sm:grid-cols-2 lg:grid-cols-3'}`}>
            {view.agents.map((a, i) => {
              const k = !!known && (a.slug === known.from || known.opens.has(a.slug) || known.more.has(a.slug))
              return <Card key={a.slug} a={a} index={i} known={k} busy={busy === a.slug} onGo={(e, ag, href) => void go(e, ag, href)} />
            })}
          </ul>
        ) : (
          <p className="pub-fade flex-1 pb-16 text-center text-[15px] text-pub-soft">
            No agents are open right now. Come back a little later.
          </p>
        )}

        <footer className="pb-8 pt-2 text-center text-xs leading-relaxed text-pub-faint">
          {view.name}’s agents on {view.deck}. {view.name} can see your conversations with them, and you can delete
          your data from each agent’s menu.
          {view.powered_by !== false && <p className="mt-1.5"><PoweredBy /></p>}
        </footer>
      </div>
    </div>
  )
}
