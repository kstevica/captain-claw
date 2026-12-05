import { useCallback, useEffect, useState } from 'react'
import { ExternalLink, Globe, KeyRound, MessageSquare, Pause, Play, RefreshCw, Sparkles, Undo2 } from 'lucide-react'
import {
  adminPublicAgent, listAllPublicAgents, pageUrl, type ConsoleAgent,
} from '../../services/publicAgents'
import { Button, Card, EmptyState, Notice, Page, PageHeader, Pill, StatTile, type Tone } from './parts'
import { fmtNumber } from './format'
import { initials } from '../../utils/initials'

// Public agents: every agent on this deck with a page of its own (/a/<address>)
// that anyone with one of its access codes can use — whose it is, its codes,
// today's use. Any admin can pause or close one; its owner manages the codes
// and the look from the agent's Share dialog (Public).

const STATUS: Record<ConsoleAgent['status'], { label: string; tone: Tone; hint: string }> = {
  open: { label: 'Live', tone: 'emerald', hint: 'Visitors can chat now' },
  asleep: { label: 'Live · asleep', tone: 'emerald', hint: 'It wakes up when a visitor starts' },
  stopped: { label: 'Offline', tone: 'amber', hint: 'The agent isn’t running' },
  paused: { label: 'Paused', tone: 'amber', hint: 'Visitors see “taking a break”' },
  gone: { label: 'Unavailable', tone: 'red', hint: 'The agent can’t be reached through Flight Deck' },
}

function Usage({ used, cap, unit }: { used: number; cap: number; unit: string }) {
  const f = cap ? Math.min(1, used / cap) : 0
  return (
    <div className="w-28">
      <div className="text-xs tabular-nums text-zinc-300">
        {fmtNumber(used)}{cap ? <span className="text-zinc-600"> / {fmtNumber(cap)}</span> : null}
        <span className="text-zinc-600"> {unit}</span>
      </div>
      {cap > 0 && (
        <span className="mt-1 block h-1 overflow-hidden rounded-full bg-zinc-800">
          <span className={`block h-full rounded-full ${f >= 1 ? 'bg-red-500' : f >= 0.8 ? 'bg-amber-500' : 'bg-violet-500'}`}
            style={{ width: `${Math.max(f * 100, used ? 4 : 0)}%` }} />
        </span>
      )}
    </div>
  )
}

function Row({ a, busy, onPause, onClose }: { a: ConsoleAgent; busy: string; onPause: () => void; onClose: () => void }) {
  const status = STATUS[a.status] || STATUS.gone
  const owner = a.mine ? 'You' : a.owner.name || a.owner.email || 'Someone'
  return (
    <li className="flex flex-col gap-4 px-5 py-4 xl:flex-row xl:items-center">
      <div className="flex min-w-0 flex-1 items-center gap-3.5">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[13px] text-xs font-semibold text-white shadow-sm"
          style={{ background: a.accent }} aria-hidden="true">{initials(a.title)}</span>
        <div className="min-w-0">
          <div className="flex min-w-0 items-center gap-2">
            <span className="truncate text-sm font-semibold text-zinc-100">{a.title}</span>
            <Pill tone={status.tone} title={status.hint}>{status.label}</Pill>
          </div>
          <div className="mt-0.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-zinc-500">
            <a href={pageUrl(a.path)} target="_blank" rel="noreferrer"
              className="inline-flex items-center gap-1 font-mono hover:text-violet-600 hover:underline dark:hover:text-violet-300">
              /a/{a.slug}<ExternalLink className="h-3 w-3" />
            </a>
            {a.title !== a.name && <span>· {a.name}</span>}
            <span title={a.owner.email}>· {owner}</span>
          </div>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3 xl:flex-nowrap">
        <div className="w-28 whitespace-nowrap text-xs tabular-nums text-zinc-300" title={`${a.codes.active} active of ${a.codes.total} codes`}>
          <span className="inline-flex items-center gap-1"><KeyRound className="h-3 w-3 text-zinc-500" />{a.codes.active}</span>
          <span className="text-zinc-600"> / {a.codes.total} codes</span>
        </div>
        <Usage used={a.today.messages} cap={a.daily_message_cap} unit="msgs" />
        <Usage used={a.today.tokens} cap={a.daily_token_cap} unit="tokens" />
        <div className="flex items-center gap-2 xl:w-[14.5rem] xl:justify-end">
          <Button icon={a.paused ? Play : Pause} busy={busy === 'pause'} onClick={onPause} className="whitespace-nowrap !px-2.5 !py-1 !text-xs">
            {a.paused ? 'Resume' : 'Pause'}
          </Button>
          <Button variant="danger" icon={Undo2} busy={busy === 'close'} onClick={onClose} className="whitespace-nowrap !px-2.5 !py-1 !text-xs">
            Make private
          </Button>
        </div>
      </div>
    </li>
  )
}

export function PublicAgentsConsole() {
  const [agents, setAgents] = useState<ConsoleAgent[] | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState<{ ref: string; what: string } | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setAgents((await listAllPublicAgents()).agents)
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load public agents')
    } finally {
      setLoading(false)
    }
  }, [])
  useEffect(() => { void load() }, [load])

  const act = async (a: ConsoleAgent, what: 'pause' | 'close') => {
    if (what === 'close') {
      const who = a.mine ? '' : ` ${a.owner.name || a.owner.email || 'Its owner'} is told.`
      if (!window.confirm(`Make “${a.title}” private? Its page goes offline and its codes stop working.${who}`)) return
    }
    setBusy({ ref: a.ref, what })
    try {
      const r = await adminPublicAgent(a.ref, what === 'close' ? { on: false } : { paused: !a.paused })
      setAgents(r.agents)
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setBusy(null)
    }
  }

  const list = agents || []
  const paused = list.filter((a) => a.paused).length
  const codes = list.reduce((n, a) => n + a.codes.active, 0)
  const messages = list.reduce((n, a) => n + a.today.messages, 0)
  const tokens = list.reduce((n, a) => n + a.today.tokens, 0)

  return (
    <Page>
      <PageHeader
        icon={Globe}
        title="Public agents"
        description="Agents with a page of their own that anyone with one of its access codes can use, without an account. Pause or close any of them here; each owner makes codes and sets the page’s look from the agent’s Share dialog."
        actions={<Button icon={RefreshCw} busy={loading} onClick={() => void load()}>Refresh</Button>}
      />
      {error && <Notice tone="red">{error}</Notice>}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={Globe} label="Public agents" value={list.length} sub={paused ? `${paused} paused` : 'none paused'} tone="violet" loading={!agents && loading} />
        <StatTile icon={KeyRound} label="Active codes" value={fmtNumber(codes)} sub="each one visitor" tone="sky" loading={!agents && loading} />
        <StatTile icon={MessageSquare} label="Messages today" value={fmtNumber(messages)} sub="from visitors" tone="emerald" loading={!agents && loading} />
        <StatTile icon={Sparkles} label="Tokens today" value={fmtNumber(tokens)} sub="counted on their owners too" tone="amber" loading={!agents && loading} />
      </div>
      {agents && list.length === 0 ? (
        <EmptyState icon={Globe} title="No public agents yet">
          An admin gives one of their agents a page from its Share dialog: Public, then “Make it public”.
        </EmptyState>
      ) : agents ? (
        <Card title="Pages" hint="Today’s use counts every visitor of each page; a code that opens several pages counts on each." bodyClassName="p-0">
          <ul className="divide-y divide-zinc-800/80">
            {list.map((a) => (
              <Row key={a.ref} a={a} busy={busy?.ref === a.ref ? busy.what : ''}
                onPause={() => void act(a, 'pause')} onClose={() => void act(a, 'close')} />
            ))}
          </ul>
        </Card>
      ) : null}
    </Page>
  )
}
