import { useCallback, useEffect, useState } from 'react'
import { DollarSign, Flag, Globe, History, MessageSquare, RefreshCw, Search, Sparkles, Users, Wallet, Zap } from 'lucide-react'
import { getCreators, setCreatorTrusted, type CreatorRow, type CreatorsPage } from '../../services/publicAgents'
import { useConsoleStore } from '../../stores/consoleStore'
import { Button, Card, EmptyState, inputCls, Notice, Page, PageHeader, Pill, Segmented, StatTile, Switch } from './parts'
import { fmtNumber, whenAgo } from './format'
import { SuspendDialog, type SuspendTarget } from './PublicAgentsConsole'
import { HistoryDialog } from './AuditLog'
import { CreatorsFunnel } from './CreatorsFunnel'
import { initials } from '../../utils/initials'

// Creators (C6): the people on this deck who make public agents, apart from
// admins — each one's pages against their plan, their visitors today and what
// those visitors used, replies running now, what their agents spent this
// week, open reports, trust and suspension. An admin trusts a creator here,
// or suspends one with a reason they read (the same as on Public agents);
// plans and creator marks stay on Users.

type Filter = 'all' | 'live' | 'reported' | 'suspended'

const MODE: Record<CreatorsPage['mode'], string> = {
  off: 'admins only (creators mode is off)',
  all: 'everyone on the deck',
  selected: 'people an admin marked',
}

function dollars(usd: number): string {
  return usd > 0 && usd < 0.01 ? '<$0.01' : `$${usd.toFixed(2)}`
}

/** How much of a limit is used. ``full``: reaching it is a warning (a pot
 *  spent), not a plan used as meant (all their pages). */
function Bar({ used, cap, full = true }: { used: number; cap: number; full?: boolean }) {
  if (!cap) return null
  const f = Math.min(1, used / cap)
  const tone = !full ? (used > cap ? 'bg-red-500' : 'bg-violet-500')
    : f >= 1 ? 'bg-red-500' : f >= 0.8 ? 'bg-amber-500' : 'bg-violet-500'
  return (
    <span className="mt-1 block h-1 overflow-hidden rounded-full bg-zinc-800">
      <span className={`block h-full rounded-full ${tone}`}
        style={{ width: `${Math.max(f * 100, used ? 4 : 0)}%` }} />
    </span>
  )
}

/** One figure of a creator's row: the number, what it counts, a line under it. */
function Figure({ label, children, sub, title, className = 'w-28' }: {
  label: string; children: React.ReactNode; sub?: React.ReactNode; title?: string; className?: string
}) {
  return (
    <div className={className} title={title}>
      <div className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">{label}</div>
      <div className="mt-0.5 whitespace-nowrap text-xs tabular-nums text-zinc-200">{children}</div>
      {sub}
    </div>
  )
}

function pagesLine(c: CreatorRow): string {
  const p = c.pages
  const bits = []
  if (p.live !== p.public) bits.push(`${p.live} live`)
  if (p.paused) bits.push(`${p.paused} paused`)
  if (p.held) bits.push(`${p.held} held`)
  if (p.taken_down) bits.push(`${p.taken_down} taken down`)
  return bits.join(' · ')
}

function Row({ c, busy, onTrust, onSuspend, onPages, onHistory }: {
  c: CreatorRow; busy: boolean; onTrust: (on: boolean) => void; onSuspend: () => void; onPages: () => void; onHistory: () => void
}) {
  const who = c.name || c.email
  const p = c.pages
  const v = c.visitors
  const tokenCap = v.caps?.tokens || 0
  const extra = pagesLine(c)
  return (
    <li className="flex flex-col gap-4 px-5 py-4 2xl:flex-row 2xl:items-center" data-testid="creator-row">
      <div className="flex min-w-0 flex-1 items-center gap-3.5">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-zinc-800 text-xs font-semibold text-zinc-300" aria-hidden="true">
          {initials(who)}
        </span>
        <div className="min-w-0">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="truncate text-sm font-semibold text-zinc-100">{who}</span>
            {c.suspended && (
              <Pill tone="amber" title={c.suspended.reason ? `“${c.suspended.reason}”` : 'No reason given'}>Suspended</Pill>
            )}
            {!c.suspended && !c.creator && (
              <Pill title="They can’t make agents public now: the deck’s creators mode, or no creator mark on Users. Their pages stay paused.">Not a creator</Pill>
            )}
            {c.trusted && <Pill tone="violet" title="Their pages may use the agent in a visitor’s Chrome, and links that leave the sandbox">Trusted</Pill>}
            {c.reports > 0 && <Pill tone="red" icon={Flag} title="Visitors’ open reports of their pages (Public agents → Reports)">{c.reports} {c.reports === 1 ? 'report' : 'reports'}</Pill>}
          </div>
          <div className="mt-0.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-zinc-500">
            {c.name && <span className="truncate">{c.email}</span>}
            <span className="capitalize">{c.name ? '· ' : ''}{c.plan}</span>
            {c.last_change && <span title={new Date(c.last_change).toLocaleString()}>· changed {whenAgo(c.last_change)}</span>}
            {c.suspended && <span>· suspended {whenAgo(c.suspended.at)}</span>}
            {c.terms && (
              <span data-testid="creator-terms" className={c.terms.current ? '' : 'text-amber-700 dark:text-amber-400'}
                title={c.terms.accepted ? `Accepted on ${new Date(c.terms.accepted.at).toLocaleString()}` : undefined}>
                · {c.terms.accepted
                  ? `terms v${c.terms.accepted.version}${c.terms.current ? '' : ' (not the current version)'}`
                  : 'terms not accepted yet'}
              </span>
            )}
          </div>
        </div>
      </div>
      <div className="flex flex-wrap items-start gap-x-5 gap-y-3 2xl:flex-nowrap">
        <Figure label="Public pages" title={p.cap === null ? 'Their plan has no limit on public pages' : `Their plan runs ${p.cap} at once`}
          sub={extra ? <div className="mt-0.5 truncate text-[11px] text-zinc-500">{extra}</div> : <Bar used={p.public} cap={p.cap || 0} full={false} />}>
          {p.public}<span className="text-zinc-600"> / {p.cap === null ? '∞' : p.cap}</span>
        </Figure>
        <Figure label="Visitors today" title="Visitors who wrote today, and their messages together (midnight UTC)">
          {fmtNumber(v.people)}<span className="text-zinc-600"> · {fmtNumber(v.messages)} msgs</span>
        </Figure>
        <Figure label="Their tokens" title={tokenCap ? `Today, of their visitor pot of ${fmtNumber(tokenCap)} tokens a day` : 'Today; no daily limit on their visitors'}
          sub={<Bar used={v.tokens} cap={tokenCap} />}>
          {fmtNumber(v.tokens)}{tokenCap > 0 && <span className="text-zinc-600"> / {fmtNumber(tokenCap)}</span>}
        </Figure>
        <Figure label="Replies now" className="w-24" title={c.replies.cap ? `Running now, of ${c.replies.cap} at once` : 'Running now; no limit of their own'}>
          {c.replies.running}<span className="text-zinc-600"> / {c.replies.cap || '∞'}</span>
          {c.replies.waiting > 0 && <span className="text-amber-600 dark:text-amber-400"> · {c.replies.waiting} wait</span>}
        </Figure>
        <Figure label="Spend, 7 days" className="w-24"
          title={`What their agents spent on the deck’s keys at list prices, their visitors’ turns included${c.spend.unpriced_tokens ? `; ${fmtNumber(c.spend.unpriced_tokens)} tokens on models with no price` : ''}${c.spend.own_usd ? `; ${dollars(c.spend.own_usd)} more on their own keys` : ''}`}
          sub={c.spend.unpriced_tokens > 0 ? <div className="mt-0.5 text-[11px] text-zinc-500">+{fmtNumber(c.spend.unpriced_tokens)} unpriced</div> : undefined}>
          {dollars(c.spend.usd)}
        </Figure>
        {c.visitors_cost && (
          <Figure label="Visitors cost" className="w-24"
            title={`What their visitors’ turns cost on the deck’s keys at list prices: ${dollars(c.visitors_cost.today.usd)} today, ${dollars(c.visitors_cost.week.usd)} in the last 7 days${c.visitors_cost.week.unpriced_tokens ? `; ${fmtNumber(c.visitors_cost.week.unpriced_tokens)} tokens on models with no price` : ''}`}
            sub={<div className="mt-0.5 text-[11px] text-zinc-500">{dollars(c.visitors_cost.today.usd)} today</div>}>
            <span data-testid="creator-visitors-cost">{dollars(c.visitors_cost.week.usd)}</span>
          </Figure>
        )}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 sm:ml-auto 2xl:ml-0 2xl:w-[22rem] 2xl:flex-nowrap 2xl:justify-end">
          <label className="flex items-center gap-2 text-xs text-zinc-400">
            <Switch on={c.trusted} busy={busy} label={`Trust ${who}`} onChange={onTrust} />
            Trusted
          </label>
          <Button onClick={onSuspend} className="whitespace-nowrap !px-2.5 !py-1 !text-xs" data-testid="creator-suspend">
            {c.suspended ? 'Lift suspension…' : 'Suspend…'}
          </Button>
          <Button variant="ghost" icon={Globe} onClick={onPages} className="whitespace-nowrap !px-2 !py-1 !text-xs" title="Their pages, on Public agents">Pages</Button>
          <Button variant="ghost" icon={History} onClick={onHistory} className="whitespace-nowrap !px-2 !py-1 !text-xs" title="What they and admins changed about their pages and them" data-testid="creator-history">History</Button>
        </div>
      </div>
    </li>
  )
}

export function CreatorsConsole() {
  const go = useConsoleStore((s) => s.go)
  const [data, setData] = useState<CreatorsPage | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState('')
  const [suspending, setSuspending] = useState<SuspendTarget | null>(null)
  const [history, setHistory] = useState<CreatorRow | null>(null)
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const [tick, setTick] = useState(0)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setData(await getCreators())
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load creators')
    } finally {
      setLoading(false)
    }
  }, [])
  useEffect(() => { void load() }, [load])

  const trust = async (c: CreatorRow, on: boolean) => {
    setBusy(c.id)
    try {
      const r = await setCreatorTrusted(c.id, on)
      setData((d) => d && { ...d, creators: d.creators.map((x) => (x.id === c.id ? { ...x, trusted: r.trusted } : x)) })
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setBusy('')
    }
  }

  const t = data?.totals
  const all = data?.creators || []
  const q = query.trim().toLowerCase()
  const shown = all.filter((c) => (!q || c.name.toLowerCase().includes(q) || c.email.toLowerCase().includes(q))
    && (filter === 'all' || (filter === 'live' && c.pages.live > 0) || (filter === 'reported' && c.reports > 0)
      || (filter === 'suspended' && !!c.suspended)))
  const breaker = data?.breaker
  const waiting = !data && loading

  return (
    <Page>
      <PageHeader
        icon={Sparkles}
        title="Creators"
        description="People on this deck who make public agents, apart from admins: their pages against their plan, what their visitors used today, and what their agents spent this week. Trust a creator or suspend one here; plans and creator marks are on Users."
        actions={<Button icon={RefreshCw} busy={loading} onClick={() => { setTick((n) => n + 1); void load() }}>Refresh</Button>}
      />
      {error && <Notice tone="red">{error}</Notice>}
      {data?.mode === 'off' && (
        <Notice tone="amber">
          Creators mode is off: only admins can make agents public, and creators’ pages stay paused.{' '}
          <button type="button" onClick={() => go('settings')} className="font-medium underline underline-offset-2">Turn it on in Settings</button>
        </Notice>
      )}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 2xl:grid-cols-7">
        <StatTile icon={Users} label="Creators" value={t ? t.creators : 0} tone="violet" loading={waiting}
          sub={t ? `${t.may_publish} may publish${t.suspended ? ` · ${t.suspended} suspended` : ''}` : undefined} />
        <StatTile icon={Globe} label="Live pages" value={t ? t.live : 0} tone="emerald" loading={waiting}
          sub={t ? (t.public !== t.live ? `${t.public} public, ${t.public - t.live} paused or held` : 'all of them open') : undefined} />
        <StatTile icon={MessageSquare} label="Visitors today" value={t ? fmtNumber(t.visitors) : 0} tone="sky" loading={waiting}
          sub={t ? `${fmtNumber(t.messages)} messages` : undefined} />
        <StatTile icon={Sparkles} label="Visitors’ tokens today" value={t ? fmtNumber(t.tokens) : 0} tone="amber" loading={waiting}
          sub={breaker ? (breaker.tokens_per_day ? `deck limit ${fmtNumber(breaker.today)} / ${fmtNumber(breaker.tokens_per_day)}` : 'no deck limit') : undefined} />
        <StatTile icon={Zap} label="Replies now" value={t ? t.running : 0} tone="cyan" loading={waiting}
          sub={t ? (t.waiting ? `${t.waiting} waiting in the line` : 'none waiting') : undefined} />
        <StatTile icon={DollarSign} label="Spend, 7 days" value={t ? dollars(t.usd) : '—'} tone="zinc" loading={waiting}
          sub={t ? (t.unpriced_tokens ? `+${fmtNumber(t.unpriced_tokens)} tokens with no price` : 'their agents, visitors included') : undefined} />
        <StatTile icon={Wallet} label="Visitors cost, 7 days" value={t ? dollars(t.visitors_usd || 0) : '—'} tone="zinc" loading={waiting}
          sub={t ? (t.visitors_unpriced_tokens ? `+${fmtNumber(t.visitors_unpriced_tokens)} tokens with no price` : 'their visitors’ turns, of the spend') : undefined} />
      </div>
      <CreatorsFunnel tick={tick} />
      {data && all.length === 0 ? (
        <EmptyState icon={Sparkles} title="No creators yet">
          Make someone a creator on Users, or when you approve them from the waitlist.
          {data.mode === 'all' && ' With everyone allowed to publish, people show up here once they make an agent public.'}
        </EmptyState>
      ) : data ? (
        <Card title="Creators" bodyClassName="p-0" hint={`Who may publish: ${MODE[data.mode]} (Settings → Creators). Today’s numbers start at midnight UTC. Spend is the last seven days of their agents’ model calls at list prices, their visitors’ turns included; visitors cost is that part of it.`}>
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 px-5 py-3">
            <Segmented value={filter} onChange={setFilter} label="Show" options={[
              { value: 'all', label: 'All', count: all.length },
              { value: 'live', label: 'Live', count: all.filter((c) => c.pages.live > 0).length },
              { value: 'reported', label: 'Reported', count: all.filter((c) => c.reports > 0).length },
              { value: 'suspended', label: 'Suspended', count: all.filter((c) => c.suspended).length },
            ]} />
            {all.length > 8 && (
              <label className="relative block w-full max-w-xs">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
                <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a creator"
                  aria-label="Find a creator" className={`${inputCls} !pl-8`} />
              </label>
            )}
          </div>
          {shown.length === 0 ? (
            <div className="px-5 py-8 text-center text-sm text-zinc-500">No creator matches.</div>
          ) : (
            <ul className="divide-y divide-zinc-800/80">
              {shown.map((c) => (
                <Row key={c.id} c={c} busy={busy === c.id} onTrust={(on) => void trust(c, on)}
                  onSuspend={() => setSuspending({ owner: { id: c.id, name: c.name, email: c.email, suspended: c.suspended } })}
                  onPages={() => go('public')} onHistory={() => setHistory(c)} />
              ))}
            </ul>
          )}
        </Card>
      ) : null}
      {suspending && (
        <SuspendDialog a={suspending} onClose={() => setSuspending(null)}
          onDone={() => { setSuspending(null); void load() }} />
      )}
      {history && <HistoryDialog who={history} onClose={() => setHistory(null)} />}
    </Page>
  )
}
