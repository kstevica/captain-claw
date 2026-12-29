import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, CornerDownRight, Loader2 } from 'lucide-react'
import { useProcessStore } from '../../stores/processStore'
import { LANE_AUTO, useChatStore } from '../../stores/chatStore'
import { handedAround, progressText, type HandedRow } from './handedWork'

const SHOWN = 3
// While work is going on, how often it is looked at (the agent list's own poll is slower).
const LOOK_MS = 4000
const slugOf = (agentId: string) => (agentId.startsWith('proc-') ? agentId.slice(5) : '')

/** Opens the agent's automation lane, where work it was given runs. */
function openWork(slug: string) {
  const p = useProcessStore.getState().processes.find((x) => x.slug === slug)
  if (!p) return
  const chat = useChatStore.getState()
  chat.openChat(`proc-${slug}`, p.name || slug, 'localhost', p.web_port, p.web_auth || '', LANE_AUTO)
  chat.setActiveLane(`proc-${slug}`, LANE_AUTO)
}

/** Over an agent's chat while agents work for one another: what this one gave
 *  others (who has it, how far along, the way to watch it) and what it was
 *  given itself. That work runs on the other agent's automation lane, which
 *  nothing pointed to: its chat opens on lane A, where nothing happens. */
export function HandedWorkStrip({ agentId, lane, busy }: { agentId: string; lane: string; busy: boolean }) {
  const processes = useProcessStore((s) => s.processes)
  const [all, setAll] = useState(false)
  const { to, from } = useMemo(() => handedAround(processes, slugOf(agentId)), [processes, agentId])
  const going = to.length + from.length > 0
  useEffect(() => {
    if (!going) return
    const t = setInterval(() => { if (!document.hidden) void useProcessStore.getState().fetchProcesses() }, LOOK_MS)
    return () => clearInterval(t)
  }, [going])
  // A turn that ends may have handed work over; one that begins may be its answer.
  const wasBusy = useRef(busy)
  useEffect(() => {
    if (wasBusy.current === busy) return
    wasBusy.current = busy
    if (slugOf(agentId)) void useProcessStore.getState().fetchProcesses()
  }, [busy, agentId])
  // Work given to others belongs with the chat that gave it; on Auto the run itself is in view.
  const rows: { row: HandedRow; mine: boolean }[] = [
    ...to.map((row) => ({ row, mine: true })), ...from.map((row) => ({ row, mine: false })),
  ]
  if (!rows.length) return null
  const shown = all ? rows : rows.slice(0, SHOWN)
  return (
    <div className="shrink-0 border-b border-zinc-800 bg-[var(--fd-accent-soft)] px-3 py-1.5" data-fd-handed>
      {shown.map(({ row, mine }) => {
        const watching = mine && lane === LANE_AUTO
        const now = row.waiting ? '' : row.said || row.doing
        const Icon = mine ? CornerDownRight : Loader2
        return (
          <div key={`${row.toSlug}:${row.id}`} className="flex min-w-0 items-center gap-2.5 py-1">
            <Icon className={`h-3.5 w-3.5 shrink-0 text-[var(--fd-accent-text)] ${mine || row.waiting ? '' : 'animate-spin motion-reduce:animate-none'}`} aria-hidden />
            <div className="min-w-0 flex-1 text-[13px] leading-snug">
              <div className="flex min-w-0 items-baseline gap-1.5">
                <span className="min-w-0 max-w-[60%] shrink-0 truncate text-zinc-300">
                  {mine ? <>Work from <b className="font-semibold text-zinc-100">{row.fromName}</b></>
                    : <><b className="font-semibold text-zinc-100">{row.toName}</b> <span className="hidden wide:inline">{row.waiting ? 'has work from here' : 'is working on it'}</span></>}
                </span>
                <span className="min-w-0 truncate tabular-nums text-zinc-500 wide:shrink-0">· {progressText(row)}</span>
                {(watching || now) && row.what && <span className="hidden min-w-0 truncate text-zinc-500 wide:inline">· {row.what}</span>}
              </div>
              <div className="truncate text-xs text-zinc-400" title={[row.what, row.said, row.doing].filter(Boolean).join('\n')}>
                {watching ? 'To tell it something now, write below and choose “Send at next step”.' : now || row.what}
              </div>
            </div>
            {!watching && (
              <button
                type="button"
                onClick={() => openWork(row.toSlug)}
                title={`See what ${row.toName} is doing, and write to it while it works`}
                className="flex h-7 shrink-0 items-center gap-1 rounded-full border border-[var(--fd-line)] bg-[var(--fd-surface-raised)] px-2.5 text-xs font-medium text-zinc-200 transition-colors hover:border-violet-500/40 hover:text-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-500/40 pointer-coarse:h-9 pointer-coarse:px-3.5"
              >
                Watch <ArrowRight className="h-3 w-3" aria-hidden />
              </button>
            )}
          </div>
        )
      })}
      {rows.length > SHOWN && (
        <button type="button" onClick={() => setAll((v) => !v)} className="py-0.5 pl-6 text-xs text-zinc-500 hover:text-zinc-300">
          {all ? 'Show fewer' : `${rows.length - SHOWN} more`}
        </button>
      )}
    </div>
  )
}
