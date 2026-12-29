// Work one agent gave another (Flight Deck's handed_work.py): the words and
// the picking for the strip over both agents' chats (HandedWorkStrip), the
// lane menu and the agent list.

/** One piece of work an agent was given and hasn't answered yet. */
export interface HandedWork {
  id: number
  kind: 'task' | 'ask' | 'delegate' | 'consult'
  from_slug: string
  from_name: string
  /** The task's opening words. */
  what: string
  /** Given, but the agent is still on something else. */
  waiting: boolean
  steps: number
  /** Its last step ("Running: npm test"), and what it last said between steps. */
  doing: string
  said: string
  /** Since it took it (since it was given it, while waiting). */
  seconds: number
}

interface Row { slug: string; name: string; handed?: HandedWork[] }

/** A piece of work with both ends named as the person names their agents. */
export interface HandedRow extends HandedWork { toSlug: string; toName: string; fromName: string }

function rows(processes: Row[]): HandedRow[] {
  const nameOf = new Map(processes.map((p) => [p.slug, p.name]))
  return processes.flatMap((p) => (p.handed ?? []).map((h) => ({
    ...h, toSlug: p.slug, toName: p.name || p.slug, fromName: nameOf.get(h.from_slug) || h.from_name || 'another agent',
  })))
}

/** What the agent `slug` was given (`to`) and what it gave others (`from`), oldest first. */
export function handedAround(processes: Row[], slug: string): { to: HandedRow[]; from: HandedRow[] } {
  if (!slug) return { to: [], from: [] }
  const all = rows(processes).sort((a, b) => a.id - b.id)
  return { to: all.filter((r) => r.toSlug === slug), from: all.filter((r) => r.from_slug === slug) }
}

/** Whose work an agent is on, for its line in the agent list ("" = nobody's). */
export function workingFor(processes: Row[], slug: string): string {
  const names = [...new Set(handedAround(processes, slug).to.filter((r) => !r.waiting).map((r) => r.fromName))]
  return names.length > 1 ? `${names[0]} +${names.length - 1}` : names[0] ?? ''
}

export function lasted(seconds: number): string {
  const m = Math.floor(seconds / 60)
  if (m < 1) return 'under a minute'
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`
}

/** How far along it is: "43 steps · 14 min", or that it hasn't begun. */
export function progressText(w: HandedWork): string {
  if (w.waiting) return 'waiting for its turn'
  return [w.steps ? `${w.steps} ${w.steps === 1 ? 'step' : 'steps'}` : '', lasted(w.seconds)].filter(Boolean).join(' · ')
}
