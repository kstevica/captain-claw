import { Globe, Users } from 'lucide-react'
import { useSharedAgentStore } from '../../stores/sharedAgentStore'
import { sharedCountLabel, sharedCountTitle } from '../../utils/sharedAgent'

// The owner's "shared · N" next to an agent of theirs that has members, or
// "Public" when it has a public page (an agent is one or the other). Reads
// only its own agent's values (numbers and a string), so the shared-agent
// poll never re-renders the card for another agent. Nothing when Flight Deck
// doesn't report them, or nobody has this agent.

export function SharedCountBadge({ agentRef }: { agentRef?: string }) {
  const members = useSharedAgentStore((s) => (agentRef ? Number(s.mine[agentRef]?.members) || 0 : 0))
  const google = useSharedAgentStore((s) => (agentRef ? Number(s.mine[agentRef]?.google) || 0 : 0))
  const publicSlug = useSharedAgentStore((s) => (agentRef ? s.mine[agentRef]?.public?.slug || '' : ''))
  const paused = useSharedAgentStore((s) => (agentRef ? !!s.mine[agentRef]?.public?.paused : false))
  const guests = useSharedAgentStore((s) => (agentRef ? Number(s.mine[agentRef]?.guests) || 0 : 0))
  if (publicSlug) {
    return (
      <span
        className={`flex shrink-0 items-center gap-0.5 rounded border px-1 py-0.5 text-[9px] font-medium ${paused
          ? 'border-amber-500/25 bg-amber-500/15 text-amber-700 dark:text-amber-300'
          : 'border-emerald-500/25 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'}`}
        title={`Public page /a/${publicSlug}${paused ? ' (paused)' : ''} · ${guests} ${guests === 1 ? 'visitor' : 'visitors'} with a code`}
      >
        <Globe className="h-2.5 w-2.5" />{paused ? 'Public · paused' : 'Public'}
      </span>
    )
  }
  if (members <= 0) return null
  return (
    <span
      className="flex shrink-0 items-center gap-0.5 rounded border border-sky-500/25 bg-sky-500/15 px-1 py-0.5 text-[9px] font-medium text-sky-700 dark:text-sky-300"
      title={sharedCountTitle(members, google)}
    >
      <Users className="h-2.5 w-2.5" />{sharedCountLabel(members)}
    </span>
  )
}
