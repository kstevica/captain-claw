import { useMemo, useState } from 'react'
import { ChevronDown, Moon } from 'lucide-react'
import { AgentPicture } from '../agents/AgentPicture'
import type { HomeAgent } from '../layout/AgentHome'
import { ago, type AgentDigest, type AgentsDigest, type Loaded } from './todayData'
import { groupByUse } from './todayLists'
import { List, Section } from './TodayParts'

// ── Today's agents: the way into a chat ──
//
// The agents the person can talk to, in two groups: the ones used in the
// last two weeks, most recent first, and the rest. Each row says when it was
// last used, what the two talked about (the agent's topics, then the chat's
// own topic titles) and what it can do (the skill cards the kiosk chat
// offers; its description until those are written). Until /fd/today/agents
// answers — or when it can't — they show as one list, by name, so the way
// into a chat never waits on it.

/** Rows the earlier group shows before "Show more". */
const EARLIER_SHOWN = 5
const EARLIER_OPEN_KEY = 'fd:today-earlier-open'

export function TodayAgents<A extends HomeAgent>({ agents, digest, sessionInfo, booting, switching, onOpen }: {
  agents: A[]
  digest: Loaded<AgentsDigest>
  sessionInfo: Map<string, { busy: boolean; unread: boolean }>
  booting: Set<string>
  switching: Set<string>
  onOpen: (a: A) => void
}) {
  const [earlierOpen, setEarlierOpen] = useState(() => {
    try { return localStorage.getItem(EARLIER_OPEN_KEY) === '1' } catch { return false }
  })
  const toggleEarlier = () => setEarlierOpen((v) => {
    try { localStorage.setItem(EARLIER_OPEN_KEY, v ? '0' : '1') } catch { /* private mode */ }
    return !v
  })

  const known = digest.data?.agents
  const readAt = digest.data?.now
  const groups = useMemo(() => {
    if (!known || !readAt) return null
    return groupByUse(agents, (a) => known[a.id]?.last_used_at, readAt)
  }, [agents, known, readAt])

  const row = (a: A) => (
    <AgentRow key={a.id} agent={a} digest={known?.[a.id]} info={sessionInfo.get(a.id)}
      starting={(booting.has(a.id) && a.state !== 'stopped') || switching.has(a.id) || a.state === 'starting'}
      switching={switching.has(a.id)} hasSession={sessionInfo.has(a.id)} onOpen={() => onOpen(a)} />
  )

  // Not grouped yet (or the read failed): every agent, by name.
  if (!groups) {
    const byName = [...agents].sort((x, y) => x.name.localeCompare(y.name, undefined, { sensitivity: 'base' }))
    return (
      <Section title="Your agents" count={agents.length}
        hint={digest.error ? 'Pick one to chat.' : 'Pick one to chat — what each worked on is on its way.'}>
        <List>{byName.map(row)}</List>
      </Section>
    )
  }

  const { recent, earlier } = groups
  // One more row than shown isn't worth a "Show 1 more".
  const collapsible = earlier.length > EARLIER_SHOWN + 1
  const shownEarlier = earlierOpen || !collapsible ? earlier : earlier.slice(0, EARLIER_SHOWN)
  return (
    <>
      {recent.length > 0 && (
        <Section title="Used in the last two weeks" count={recent.length}
          hint="What you talked about, and what each can do. Pick one to chat.">
          <List>{recent.map(row)}</List>
        </Section>
      )}
      {earlier.length > 0 && (
        <Section title={recent.length > 0 ? 'Earlier' : 'Your agents'} count={earlier.length} delay={20}
          hint={recent.length > 0 ? 'Not used in the past two weeks.' : 'None used in the past two weeks. Pick one to chat.'}>
          <List>{shownEarlier.map(row)}</List>
          {collapsible && (
            <button type="button" onClick={toggleEarlier} aria-expanded={earlierOpen}
              className="mt-2 flex items-center gap-1 text-sm font-medium text-violet-600 transition-colors hover:text-violet-500 dark:text-violet-400 dark:hover:text-violet-300">
              {earlierOpen ? 'Show fewer' : `Show ${earlier.length - shownEarlier.length} more`}
              <ChevronDown className={`h-3.5 w-3.5 transition-transform motion-reduce:transition-none ${earlierOpen ? 'rotate-180' : ''}`} />
            </button>
          )}
        </Section>
      )}
    </>
  )
}

/** One agent: its picture, name and state, when it was last used, then what
 *  you talked about and what it can do. The whole row opens its chat. */
function AgentRow<A extends HomeAgent>({ agent: a, digest, info, starting, switching, hasSession, onOpen }: {
  agent: A
  digest: AgentDigest | undefined
  info: { busy: boolean; unread: boolean } | undefined
  starting: boolean
  switching: boolean
  hasSession: boolean
  onOpen: () => void
}) {
  const openable = !switching && ((a.reachable && !starting) || hasSession)
  const resting = !!a.asleep && !starting && !info?.busy && !info?.unread
  const state = starting ? 'Starting' : info?.busy ? 'Working' : info?.unread ? 'New reply' : a.asleep ? 'Asleep' : ''
  const dot = starting || info?.busy ? 'bg-amber-500 dark:bg-amber-400 animate-pulse' : info?.unread ? 'bg-sky-500 dark:bg-sky-400' : a.asleep ? '' : 'bg-emerald-500 dark:bg-emerald-400'
  const topics = digest?.topics ?? []
  const can = digest?.can ?? []
  const what = a.description.trim()
  const used = ago(digest?.last_used_at)
  return (
    <li>
      <button type="button" onClick={onOpen} disabled={!openable}
        title={openable ? (a.asleep ? `Chat with ${a.name} — it wakes when you open it` : `Chat with ${a.name}`) : `${a.name} — ${state || 'not reachable yet'}`}
        className="flex w-full items-start gap-3 px-4 py-3 text-left transition-colors hover:bg-zinc-800/40 focus-visible:bg-zinc-800/40 focus-visible:outline-none disabled:cursor-default disabled:opacity-60 disabled:hover:bg-transparent sm:px-5">
        <span className="relative mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center overflow-hidden rounded-full bg-zinc-800 text-xs font-semibold text-zinc-400">
          <AgentPicture agentId={a.id} name={a.name} size="md" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-2">
            <span className="min-w-0 truncate text-[15px] font-medium text-zinc-100">{a.name}</span>
            {resting
              ? <Moon className="h-3 w-3 shrink-0 text-indigo-500 dark:text-indigo-400" aria-label="Asleep" />
              : <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dot}`} aria-label={state || 'Ready'} />}
            {state && state !== 'Asleep' && <span className="shrink-0 text-xs text-zinc-500">{state}</span>}
            {used && <span className="ml-auto shrink-0 pl-2 text-xs text-zinc-500" title="Last used">{used}</span>}
          </span>
          {topics.length > 0 && (
            <span className="mt-1 text-sm leading-snug text-zinc-400 line-clamp-2">
              <span className="text-zinc-500">Talked about </span>{topics.join(' · ')}
            </span>
          )}
          {can.length > 0
            ? (
              <span className="mt-1 text-sm leading-snug text-zinc-400 line-clamp-2">
                <span className="text-zinc-500">Can </span>{can.map(lowerFirst).join(' · ')}
              </span>
            )
            : what && (
              <span className="mt-1 text-sm leading-snug text-zinc-500 line-clamp-2">{what}</span>
            )}
        </span>
      </button>
    </li>
  )
}

/** "Fact-check my draft" → "fact-check my draft", to follow "Can"; a word
 *  in capitals ("EOJN", "X") keeps them. */
function lowerFirst(title: string): string {
  return /^[A-Z][a-z]/.test(title) ? title[0].toLowerCase() + title.slice(1) : title
}
