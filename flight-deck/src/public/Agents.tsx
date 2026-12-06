// The agents a visitor's code opens: chosen just after the code (when there
// is more than one), and switched between from the header or the menu. Each
// is its own page (/a/<slug>), with its own look and conversations. More of
// the owner's agents that anyone may open are offered there too: picking one
// adds it to the visitor's code (they stay one visitor, with one memory).

import { useEffect, useRef } from 'react'
import { ArrowRight, Check, Plus } from 'lucide-react'
import { SLUG, type AgentChoice, type JoinableAgent, type PageStatus } from './api'
import { chooseAgent, moreAgents, useStore } from './store'
import { Avatar, PrivacyLine, Stage } from './ui'

const STATUS: Partial<Record<PageStatus, { dot: string; text: string }>> = {
  open: { dot: 'bg-pub-ok', text: 'Online' },
  asleep: { dot: 'bg-pub-faint', text: 'Wakes up when you start' },
  stopped: { dot: 'bg-pub-warn', text: 'Offline right now' },
  paused: { dot: 'bg-pub-warn', text: 'Taking a break' },
}

/** This page's agent first, then the others in the owner's order. */
function useAgents(): AgentChoice[] {
  const agents = useStore((s) => s.me?.agents)
  const list = agents || []
  return [...list.filter((a) => a.current), ...list.filter((a) => !a.current)]
}

function useMore(): JoinableAgent[] {
  const more = useStore((s) => s.me?.more)
  return more || []
}

function StatusLine({ status }: { status: PageStatus }) {
  const s = STATUS[status]
  if (!s) return null
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-pub-faint">
      <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} aria-hidden="true" />
      {s.text}
    </span>
  )
}

/** Just after the code: whom to talk to. */
export function PickStep() {
  const agents = useAgents()
  const name = useStore((s) => s.me?.name || '')
  return (
    <Stage wide>
      <div className="pub-rise text-center">
        <h1 className="text-[26px] font-semibold leading-tight tracking-tight text-balance">
          {name ? `Who would you like to talk to, ${name}?` : 'Who would you like to talk to?'}
        </h1>
        <p className="mt-2 text-[15px] leading-relaxed text-pub-soft text-balance">
          Your code opens {agents.length} agents. You can switch any time from the menu.
        </p>
      </div>
      <ul className="mt-8 w-full space-y-2.5">
        {agents.map((a, i) => (
          <li key={a.slug} className="pub-rise" style={{ animationDelay: `${80 + i * 50}ms` }}>
            <button
              type="button"
              onClick={() => void chooseAgent(a.slug)}
              className="group flex w-full items-center gap-4 rounded-[22px] bg-pub-surface p-4 text-left shadow-sm ring-1 ring-pub-line transition hover:-translate-y-0.5 hover:shadow-[var(--pub-shadow)] hover:ring-pub-accent/40"
            >
              <Avatar name={a.title} size={48} accent={a.accent} picture={a.picture ?? null} />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2">
                  <span className="truncate text-[16px] font-semibold text-pub-ink">{a.title}</span>
                  {a.current && (
                    <span className="shrink-0 rounded-full bg-pub-accent-soft px-2 py-0.5 text-[11px] font-semibold text-pub-accent-text">
                      This page
                    </span>
                  )}
                </span>
                {a.tagline && <span className="mt-0.5 line-clamp-2 block text-[13px] leading-snug text-pub-soft">{a.tagline}</span>}
                <span className="mt-1 block"><StatusLine status={a.status} /></span>
              </span>
              <ArrowRight size={18} className="shrink-0 text-pub-faint transition group-hover:translate-x-0.5 group-hover:text-pub-accent-text" aria-hidden="true" />
            </button>
          </li>
        ))}
      </ul>
      <PrivacyLine className="pub-fade mt-7 max-w-xs" />
    </Stage>
  )
}

function AgentRow({ a, onPick }: { a: AgentChoice; onPick: () => void }) {
  return (
    <button
      type="button"
      onClick={() => { onPick(); if (!a.current) void chooseAgent(a.slug) }}
      aria-current={a.current || undefined}
      className={`flex w-full items-center gap-3 rounded-2xl px-3 py-2.5 text-left transition ${a.current ? 'bg-pub-accent-soft' : 'hover:bg-pub-hover'}`}
    >
      <Avatar name={a.title} size={36} accent={a.accent} picture={a.picture ?? null} />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-semibold text-pub-ink">{a.title}</span>
        <StatusLine status={a.status} />
      </span>
      {a.current && <Check size={16} className="shrink-0 text-pub-accent-text" aria-label="This page" />}
    </button>
  )
}

function MoreRow({ a, onPick }: { a: JoinableAgent; onPick: () => void }) {
  return (
    <button
      type="button"
      onClick={() => { onPick(); void chooseAgent(a.slug) }}
      className="group flex w-full items-center gap-3 rounded-2xl px-3 py-2.5 text-left transition hover:bg-pub-hover"
    >
      <Avatar name={a.title} size={36} accent={a.accent} picture={a.picture ?? null} />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-semibold text-pub-ink">{a.title}</span>
        {a.tagline
          ? <span className="block truncate text-xs text-pub-faint">{a.tagline}</span>
          : <StatusLine status={a.status} />}
      </span>
      <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-pub-raised text-pub-faint transition group-hover:bg-pub-accent-soft group-hover:text-pub-accent-text" aria-hidden="true">
        <Plus size={15} />
      </span>
    </button>
  )
}

function MoreHeading({ first }: { first: boolean }) {
  return (
    <p className={`px-3 pb-1.5 text-xs font-semibold uppercase tracking-[0.08em] text-pub-faint ${first ? 'pt-1.5' : 'pt-3'}`}>
      More agents
    </p>
  )
}

/** The header's switcher, under the agent's name. */
export function AgentMenu({ open, onClose }: { open: boolean; onClose: () => void }) {
  const agents = useAgents()
  const more = useMore()
  const box = useRef<HTMLDivElement | null>(null)
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); onClose() } }
    const onDown = (e: PointerEvent) => {
      const el = box.current
      if (el && !el.contains(e.target as Node) && !(e.target as Element).closest?.('[data-agent-menu-toggle]')) onClose()
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('pointerdown', onDown)
    box.current?.querySelector<HTMLButtonElement>('button')?.focus()
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('pointerdown', onDown) }
  }, [open, onClose])
  if (!open) return null
  return (
    <div ref={box} role="menu" aria-label="Your agents"
      className="pub-rise absolute top-full left-2 z-30 mt-2 w-[min(calc(100vw-1rem),340px)] rounded-[22px] bg-pub-surface p-2 shadow-[var(--pub-shadow)] ring-1 ring-pub-line sm:left-3">
      <p className="px-3 pt-1.5 pb-2 text-xs font-semibold uppercase tracking-[0.08em] text-pub-faint">Your agents</p>
      {agents.map((a) => <AgentRow key={a.slug} a={a} onPick={onClose} />)}
      {more.length > 0 && (
        <>
          <MoreHeading first={false} />
          {more.map((a) => <MoreRow key={a.slug} a={a} onPick={onClose} />)}
          <p className="px-3 pt-1 pb-1.5 text-[11px] leading-snug text-pub-faint">
            They know what you keep in Memory, under the same name.
          </p>
        </>
      )}
    </div>
  )
}

/** The menu's list (only when the code opens more than one). */
export function AgentList({ onPick }: { onPick: () => void }) {
  const agents = useAgents()
  const more = useMore()
  if (agents.length < 2 && !more.length) return null
  return (
    <section className="px-5 py-4">
      <h2 className="mb-2.5 text-xs font-semibold uppercase tracking-[0.08em] text-pub-faint">Your agents</h2>
      <div className="-mx-2 space-y-1">
        {agents.map((a) => <AgentRow key={a.slug} a={a} onPick={onPick} />)}
      </div>
      {more.length > 0 && (
        <div className="-mx-2 mt-1 space-y-1">
          <MoreHeading first={false} />
          {more.map((a) => <MoreRow key={a.slug} a={a} onPick={onPick} />)}
        </div>
      )}
    </section>
  )
}

/** On the way to another agent's page. */
export function Leaving() {
  const title = useStore((s) => s.leaving)
  const agent = useStore((s) => [...(s.me?.agents || []), ...moreAgents(s.me)]
    .find((a) => a.title === s.leaving && a.slug !== SLUG))
  if (!title) return null
  return (
    <div className="pub-fade fixed inset-0 z-50 bg-pub-bg" role="status" aria-live="polite">
      <Stage>
        <Avatar name={title} size={72} accent={agent?.accent} picture={agent?.picture ?? null} className="pub-breathe" />
        <p className="mt-6 text-lg font-semibold">Opening {title}…</p>
      </Stage>
    </div>
  )
}
