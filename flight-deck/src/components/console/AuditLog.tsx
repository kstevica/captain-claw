import { useCallback, useEffect, useState } from 'react'
import { History, Loader2 } from 'lucide-react'
import { getAudit, type AuditAction, type AuditEntry, type AuditKind, type AuditPerson } from '../../services/publicAgents'
import { Button, Card, Dialog, Pill, Segmented } from './parts'
import { whenAgo } from './format'

// The public agents' audit log (C6): who published, made private, paused,
// edited or took down a page; who marked, trusted, limited or suspended a
// creator; who changed the deck's creators settings — when, and each field
// before and after. On Public agents (every entry, by kind) and, for one
// person, from a creator's History on Creators.

type Filter = AuditKind | 'all'

// What each action reads as, after the one who did it. {page}: the page;
// {owner}: the person it's about.
const SENTENCE: Record<AuditAction, string> = {
  publish: 'made {page} public',
  unpublish: 'made {page} private',
  pause: 'paused {page}',
  resume: 'resumed {page}',
  feature: 'put {page} on the deck’s sign-in page',
  unfeature: 'took {page} off the deck’s sign-in page',
  edit: 'edited {page}',
  take_down: 'took down {page}',
  allow: 'allowed {page} again',
  suspend: 'suspended {owner} as a creator',
  lift: 'lifted {owner}’s suspension',
  trust: 'trusted {owner}',
  untrust: 'stopped trusting {owner}',
  creator_on: 'made {owner} a creator',
  creator_off: 'took {owner}’s creator mark away',
  limits: 'changed {owner}’s plan or creator limits',
  report_closed: 'closed a visitor’s report on {page}',
  handle: 'changed their page’s address',
  deck_settings: 'changed the deck’s creators settings',
  line_settings: 'changed the visitor line',
  telegram_on: 'connected a Telegram bot to {page}',
  telegram_off: 'disconnected {page}’s Telegram bot',
}

// The weightier ones stand out.
const BADGE: Partial<Record<AuditAction, ['red' | 'amber' | 'emerald', string]>> = {
  take_down: ['red', 'Taken down'], suspend: ['amber', 'Suspended'], allow: ['emerald', 'Allowed'], lift: ['emerald', 'Lifted'],
}

// Fields as the screens name them.
const FIELD: Record<string, string> = {
  title: 'Title', tagline: 'Tagline', welcome: 'Welcome', starters: 'Starters', accent: 'Accent color',
  theme: 'Theme', schedules: 'Visitors may schedule tasks', slug: 'Address',
  daily_message_cap: 'Messages a day', daily_token_cap: 'Tokens a day', listed: 'Listed', line_limit: 'Replies at once',
  'auto_codes.on': 'Codes on the sign-in page', 'auto_codes.per_day': 'New codes a day',
  'auto_codes.messages_per_day': 'Messages a day per new code', 'auto_codes.tokens_per_day': 'Tokens a day per new code',
  'auto_codes.expires_days': 'New codes last (days)', 'connections.tools': 'Connected tools',
  plan: 'Plan', max_public_agents: 'Public pages at once', replies_at_once: 'Replies at once',
  visitor_messages_per_day: 'Visitors’ messages a day', visitor_tokens_per_day: 'Visitors’ tokens a day',
  training_tokens_per_day: 'Training tokens a day',
  creators_mode: 'Who may publish', creators_new_users: 'New users are creators',
  creators_reserved: 'Addresses kept for the deck', creators_visitor_tokens_per_day: 'All visitors’ tokens a day',
  max_running: 'Replies at once', per_agent: 'Per agent', per_owner: 'Per creator', max_waiting: 'Waiting at most',
  handle: 'Page address', embed: 'On your website', telegram: 'Telegram bot',
}

function fieldName(key: string): string {
  if (FIELD[key]) return FIELD[key]
  const [col, rest] = key.includes('.') ? key.split(/\.(.*)/s) : ['', key]
  const words = (rest || key).replace(/_/g, ' ')
  const name = words.charAt(0).toUpperCase() + words.slice(1)
  return col === 'agents' ? `Other agents: ${name}` : col === 'auto_codes' ? `Sign-in codes: ${name}` : name
}

function value(v: unknown): string {
  if (v === null || v === undefined || v === '') return '—'
  if (v === true) return 'on'
  if (v === false) return 'off'
  if (typeof v === 'number') return v.toLocaleString()
  return `“${String(v)}”`
}

function person(p: AuditPerson | null): string {
  if (!p) return 'The deck'
  return p.name || p.email || (p.removed ? 'A removed account' : 'Someone')
}

function Sentence({ e, hideOwner }: { e: AuditEntry; hideOwner?: boolean }) {
  const page = <span className="font-mono text-[12px] text-zinc-200">/a/{e.slug || '…'}</span>
  const owner = <span className="font-medium text-zinc-200">{person(e.owner)}</span>
  const theirs = !hideOwner && e.owner && e.owner.id !== e.actor?.id
  const parts = (SENTENCE[e.action] || e.action.replace(/_/g, ' ')).split(/(\{page\}|\{owner\})/)
  return (
    <span className="text-sm text-zinc-400">
      <span className="font-medium text-zinc-100" title={e.actor?.email || undefined}>{person(e.actor)}</span>
      {e.actor?.admin && <span className="text-zinc-500"> (admin)</span>}{' '}
      {parts.map((s, i) => (s === '{page}' ? <span key={i}>{page}</span> : s === '{owner}' ? <span key={i}>{owner}</span> : s))}
      {theirs && SENTENCE[e.action]?.includes('{page}') && <span className="text-zinc-500"> · {person(e.owner)}’s page</span>}
    </span>
  )
}

function Entry({ e, hideOwner }: { e: AuditEntry; hideOwner?: boolean }) {
  const changes = Object.entries(e.changes || {})
  const badge = BADGE[e.action]
  return (
    <li className="px-5 py-3" data-testid="audit-entry">
      <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
        <Sentence e={e} hideOwner={hideOwner} />
        {badge && <Pill tone={badge[0]}>{badge[1]}</Pill>}
        <span className="ml-auto whitespace-nowrap text-xs text-zinc-500" title={new Date(e.at).toLocaleString()}>{whenAgo(e.at)}</span>
      </div>
      {e.note && <p className="mt-1 text-xs text-zinc-400">“{e.note}”</p>}
      {changes.length > 0 && (
        <ul className="mt-1.5 space-y-0.5 text-xs text-zinc-500">
          {changes.map(([k, [before, after]]) => (
            <li key={k} className="break-words">
              <span className="text-zinc-400">{fieldName(k)}</span>: {value(before)} <span aria-label="to">→</span> <span className="text-zinc-300">{value(after)}</span>
            </li>
          ))}
        </ul>
      )}
    </li>
  )
}

/** The entries, newest first, with "Show older" while there are more. */
function AuditList({ owner = '', kind = '', hideOwner, empty }: { owner?: string; kind?: AuditKind | ''; hideOwner?: boolean; empty: string }) {
  const [entries, setEntries] = useState<AuditEntry[] | null>(null)
  const [next, setNext] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const load = useCallback(async (before = 0) => {
    setBusy(true)
    try {
      const r = await getAudit({ owner, kind, before })
      setEntries((old) => (before && old ? [...old, ...r.entries] : r.entries))
      setNext(r.next)
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load the audit log')
    } finally {
      setBusy(false)
    }
  }, [owner, kind])
  useEffect(() => { setEntries(null); void load() }, [load])

  if (error && !entries) return <div className="px-5 py-6 text-sm text-red-600 dark:text-red-400">{error}</div>
  if (!entries) {
    return <div className="flex items-center gap-2 px-5 py-6 text-sm text-zinc-500"><Loader2 className="h-4 w-4 animate-spin" /> Loading…</div>
  }
  if (entries.length === 0) return <div className="px-5 py-8 text-center text-sm text-zinc-500">{empty}</div>
  return (
    <>
      <ul className="divide-y divide-zinc-800/80">
        {entries.map((e) => <Entry key={e.id} e={e} hideOwner={hideOwner} />)}
      </ul>
      {(next || error) && (
        <div className="flex items-center justify-center gap-3 border-t border-zinc-800/80 px-5 py-3">
          {error && <span className="text-xs text-red-600 dark:text-red-400">{error}</span>}
          {next && <Button busy={busy} onClick={() => void load(next)} className="!px-3 !py-1 !text-xs">Show older</Button>}
        </div>
      )}
    </>
  )
}

/** On Public agents: every entry, by kind. ``tick`` reloads it (after a change made here). */
export function AuditCard({ tick = 0 }: { tick?: number }) {
  const [filter, setFilter] = useState<Filter>('all')
  return (
    <Card icon={History} title="Audit log" bodyClassName="p-0"
      hint="Who changed what about public pages and creators, and when — each field before and after. Visitors’ conversations and codes aren’t in it. Kept two years.">
      <div className="border-b border-zinc-800/80 px-5 py-3">
        <Segmented value={filter} onChange={setFilter} label="Show" options={[
          { value: 'all', label: 'All' },
          { value: 'publishing', label: 'Publishing' },
          { value: 'page', label: 'Page edits' },
          { value: 'creators', label: 'Creators' },
          { value: 'deck', label: 'Deck' },
        ]} />
      </div>
      <AuditList key={tick} kind={filter === 'all' ? '' : filter} empty="Nothing here yet." />
    </Card>
  )
}

/** On Creators: one person's history — their pages and what admins changed about them. */
export function HistoryDialog({ who, onClose }: { who: { id: string; name: string; email: string }; onClose: () => void }) {
  return (
    <Dialog title={`${who.name || who.email}’s history`} icon={History} onClose={onClose} wide>
      <div className="-mx-5 -my-5">
        <AuditList owner={who.id} hideOwner empty="Nothing recorded about them yet." />
      </div>
    </Dialog>
  )
}
