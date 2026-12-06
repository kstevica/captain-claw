import { useState, type CSSProperties, type MouseEvent, type ReactNode } from 'react'
import { ArrowRight, ArrowUpRight, KeyRound, Sparkles } from 'lucide-react'
import { useAuthStore } from '../../stores/authStore'
import { initials } from '../../utils/initials'
import { AuthFooter, BrandLogo } from './AuthShell'
import { accentOf, askLink, inkOn, type ListedAgent } from './publicAgents'

// ── The sign-in page of a deck with public agents: the agents first (anyone
// can talk to them, no account), then signing in and the waitlist beside
// them (below them on a phone). One agent gets the stage to itself, with its
// greeting and the questions its owner suggests; several share a grid. Each
// card wears its page's colour. Always the night palette (`.fd-auth`).

const SHOWN = 4

type Vars = CSSProperties & Record<`--${string}`, string>

function agentVars(a: ListedAgent, delay?: number): Vars {
  const accent = accentOf(a)
  const vars: Vars = { '--agent': accent, '--agent-ink': inkOn(accent) }
  if (delay !== undefined) vars['--d'] = `${delay}ms`
  return vars
}

function delay(ms: number): Vars {
  return { '--d': `${ms}ms` }
}

function Avatar({ a, size }: { a: ListedAgent; size: 'md' | 'lg' }) {
  const box = size === 'lg' ? 'h-14 w-14 rounded-[18px] text-lg' : 'h-11 w-11 rounded-[14px] text-sm'
  const [broken, setBroken] = useState(false)
  const pic = a.picture
  let face: ReactNode = initials(a.title)
  if (pic && 'image' in pic && !broken) {
    face = (
      <img
        src={pic.image}
        alt=""
        draggable={false}
        onError={() => setBroken(true)}
        className="absolute inset-0 h-full w-full rounded-[inherit] object-cover"
      />
    )
  } else if (pic && 'emoji' in pic) {
    face = <span className={`leading-none ${size === 'lg' ? 'text-[30px]' : 'text-2xl'}`}>{pic.emoji}</span>
  }
  return (
    <span aria-hidden="true" className={`fd-agent-avatar relative flex ${box} shrink-0 select-none items-center justify-center overflow-hidden font-semibold tracking-tight`}>
      {face}
    </span>
  )
}

function Presence({ a }: { a: ListedAgent }) {
  if (a.status === 'open') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-300/90">
        <span className="relative flex h-2 w-2">
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-50 motion-reduce:animate-none" />
          <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
        </span>
        Online
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-white/50">
      <span className="h-2 w-2 rounded-full bg-white/30" />
      Wakes up when you write
    </span>
  )
}

/** The owner's suggested first questions: each opens the page with it in the message box. */
function Starters({ a, max, size }: { a: ListedAgent; max: number; size: 'md' | 'lg' }) {
  const starters = a.starters.slice(0, max)
  if (!starters.length) return null
  const chip = size === 'lg' ? 'px-3.5 py-2 text-[13.5px]' : 'px-3 py-1.5 text-[12.5px]'
  return (
    <ul className="relative z-10 flex flex-wrap gap-2">
      {starters.map((s) => (
        <li key={s} className="min-w-0 max-w-full">
          <a
            href={askLink(a, s)}
            title={`Ask ${a.title}: ${s}`}
            className={`fd-agent-starter group/chip flex min-w-0 items-center gap-1.5 rounded-full ${chip} text-white/80 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/50`}
          >
            <span className="truncate">{s}</span>
            <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-white/35 transition-all group-hover/chip:translate-x-0.5 group-hover/chip:-translate-y-0.5 group-hover/chip:text-white/80" />
          </a>
        </li>
      ))}
    </ul>
  )
}

/** One agent, on the stage by itself: a chat about to begin. */
function FeaturedAgent({ a }: { a: ListedAgent }) {
  const greeting = a.greeting || 'Hi! Ask me anything — I answer right here, in your browser.'
  return (
    <article style={agentVars(a, 160)} className="fd-agent-card fd-rise rounded-[28px] p-5 sm:p-7">
      <header className="flex items-center gap-3.5">
        <Avatar a={a} size="lg" />
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-lg font-semibold tracking-tight text-white">{a.title}</h2>
          <Presence a={a} />
        </div>
      </header>

      <p className="fd-agent-bubble mt-6 w-fit max-w-[36rem] rounded-[22px] rounded-tl-md px-4 py-3 text-[15px] leading-relaxed text-white/85">
        {greeting}
      </p>

      {a.starters.length > 0 && (
        <div className="mt-6">
          <p className="mb-2.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-white/40">Try asking</p>
          <Starters a={a} max={3} size="lg" />
        </div>
      )}

      <div className="mt-7 flex flex-col gap-3 border-t border-white/[0.07] pt-5 sm:flex-row sm:items-center sm:justify-between">
        <a
          href={a.path}
          className="fd-agent-cta inline-flex h-12 items-center justify-center gap-2 rounded-2xl px-6 text-[15px] font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60 focus-visible:ring-offset-2 focus-visible:ring-offset-[#0b0b16]"
        >
          {a.auto ? 'Start a conversation' : <><KeyRound aria-hidden="true" className="h-4 w-4" /> Enter your access code</>}
          <ArrowRight aria-hidden="true" className="h-4 w-4" />
        </a>
        <p className="text-center text-xs text-white/45 sm:text-right">
          {a.auto ? 'Free · no account needed' : 'Its owner gives out access codes'}
        </p>
      </div>
    </article>
  )
}

/** One of several agents: the whole card opens its page; a question opens it with that question. */
function AgentCard({ a, index }: { a: ListedAgent; index: number }) {
  const about = a.tagline || a.greeting
  return (
    <li style={agentVars(a, 160 + index * 70)} className="fd-agent-card fd-agent-tile fd-rise group relative flex flex-col rounded-[22px] p-5">
      <div className="flex items-center gap-3">
        <Avatar a={a} size="md" />
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-[15px] font-semibold tracking-tight text-white">
            <a href={a.path} className="fd-agent-stretch focus-visible:outline-none">{a.title}</a>
          </h2>
          <Presence a={a} />
        </div>
      </div>
      {about && <p className="mt-3 line-clamp-2 text-sm leading-relaxed text-white/60">{about}</p>}
      {a.starters.length > 0 && <div className="mt-4"><Starters a={a} max={2} size="md" /></div>}
      <div className="mt-auto flex items-center justify-between pt-5 text-sm font-medium">
        <span className="fd-agent-link inline-flex items-center gap-1.5">
          {a.auto ? 'Start a conversation' : <><KeyRound aria-hidden="true" className="h-3.5 w-3.5" /> Enter your code</>}
          <ArrowRight aria-hidden="true" className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
        </span>
        {!a.auto && <span className="text-xs text-white/40">Code from its owner</span>}
      </div>
    </li>
  )
}

function prefersLessMotion(): boolean {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
}

export function AgentsLanding({ agents, caption, children }: {
  agents: ListedAgent[]
  /** Over the sign-in card: what it offers ("Sign in or join the waitlist"). */
  caption: string
  children: ReactNode
}) {
  const { name, description } = useAuthStore((s) => s.branding)
  const [all, setAll] = useState(false)
  const one = agents.length === 1 ? agents[0] : null
  const anyAuto = agents.some((a) => a.auto)
  const shown = all ? agents : agents.slice(0, SHOWN)

  // On a phone the form is below the agents: the header's Sign in goes there.
  const toSignIn = (e: MouseEvent<HTMLAnchorElement>) => {
    e.preventDefault()
    document.getElementById('sign-in')?.scrollIntoView({ behavior: prefersLessMotion() ? 'auto' : 'smooth', block: 'start' })
    window.setTimeout(() => document.getElementById('fd-auth-email')?.focus({ preventScroll: true }), prefersLessMotion() ? 0 : 450)
  }

  const lead = one
    ? (one.tagline || (one.auto ? 'Ask anything — it answers right here, in your browser.' : 'Ask anything — open it with the access code you were given.'))
    : anyAuto
      ? 'Pick one and start talking, right here in your browser. Nothing to install, no account.'
      : 'Open one with the access code its owner gave you.'

  return (
    <div className="fd-auth relative min-h-screen overflow-x-clip">
      <div aria-hidden="true" className="fd-auth-grid pointer-events-none absolute inset-0" />
      <div aria-hidden="true" style={agentVars(agents[0])} className="fd-agent-glow pointer-events-none absolute -left-48 top-[6%] h-[40rem] w-[40rem] rounded-full" />
      <div aria-hidden="true" className="fd-auth-glow pointer-events-none absolute -right-32 bottom-[-6rem] h-[30rem] w-[30rem] rounded-full opacity-50" />

      <div className="relative mx-auto flex min-h-screen w-full max-w-7xl flex-col px-5 sm:px-8 lg:px-12">
        <header className="fd-rise flex items-center justify-between gap-4 py-5 sm:py-7">
          <div className="flex min-w-0 items-center gap-3">
            <BrandLogo size="xs" />
            <div className="min-w-0">
              <p className="truncate text-[15px] font-semibold tracking-tight text-white">{name}</p>
              {description && <p className="truncate text-xs text-white/45">{description}</p>}
            </div>
          </div>
          <a
            href="#sign-in"
            onClick={toSignIn}
            className="shrink-0 rounded-full bg-white/[0.07] px-4 py-2 text-sm font-medium text-white/85 ring-1 ring-white/10 transition-colors hover:bg-white/[0.12] hover:text-white lg:hidden"
          >
            Sign in
          </a>
        </header>

        <main className="grid flex-1 items-center gap-12 pb-12 pt-2 sm:pt-6 lg:grid-cols-[minmax(0,1fr)_25rem] lg:gap-16 lg:pb-16 xl:gap-24">
          <section aria-labelledby="fd-agents-title" className="min-w-0">
            <p style={delay(30)} className="fd-rise inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.04] py-1 pl-2.5 pr-3 text-xs font-medium text-white/70">
              <Sparkles aria-hidden="true" className="h-3.5 w-3.5 text-violet-300" />
              No account needed
            </p>
            <h1
              id="fd-agents-title"
              style={delay(70)}
              className="fd-rise mt-5 break-words text-[2.5rem] font-semibold leading-[1.04] tracking-[-0.035em] text-white sm:text-5xl xl:text-[3.75rem]"
            >
              {one
                ? <>Talk to <span className="fd-agent-name" style={agentVars(one)}>{one.title}</span></>
                : <>Meet our <span className="fd-auth-title">agents</span></>}
            </h1>
            <p style={delay(110)} className="fd-rise mt-4 max-w-xl text-base leading-relaxed text-white/60 sm:text-lg">{lead}</p>

            <div className="mt-8 sm:mt-10">
              {one ? <FeaturedAgent a={one} /> : (
                <ul className="grid gap-4 sm:grid-cols-2">
                  {shown.map((a, i) => <AgentCard key={a.slug || a.path} a={a} index={i} />)}
                </ul>
              )}
              {agents.length > SHOWN && (
                <button
                  type="button"
                  onClick={() => setAll((v) => !v)}
                  className="mt-4 rounded-full px-3 py-1.5 text-sm font-medium text-white/60 ring-1 ring-white/10 transition-colors hover:bg-white/[0.05] hover:text-white/90"
                >
                  {all ? 'Show fewer' : `Show all ${agents.length}`}
                </button>
              )}
            </div>
          </section>

          <aside id="sign-in" aria-label={caption} className={`scroll-mt-6 ${all ? 'lg:sticky lg:top-10 lg:self-start' : ''}`}>
            <div style={delay(200)} className="fd-rise">
              <div className="mb-4 flex items-center gap-3">
                <div className="h-px flex-1 bg-white/10" />
                <span className="text-xs font-medium text-white/50">{caption}</span>
                <div className="h-px flex-1 bg-white/10" />
              </div>
              {children}
            </div>
          </aside>
        </main>

        <footer className="pb-6 pt-2"><AuthFooter /></footer>
      </div>
    </div>
  )
}
