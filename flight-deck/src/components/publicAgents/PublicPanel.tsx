// The Share dialog's Public side (an admin's own agent, on a deck with public
// agents): give the agent a page of its own at /a/<address> that anyone with
// an access code can use. Before: what it means, and the one action (taking
// it back from the team first when it is shared there). After: the link, a
// live switch, and three tabs — the codes, the page's look with a live
// preview, and the settings: address, the sign-in page, new visitors' own
// codes, limits, replies at once (its place in the visitor line) and "make private".

import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  ExternalLink, Eye, Gauge, Globe, KeyRound, LogIn, Loader2, Palette, QrCode, RotateCcw, Settings2, ShieldAlert,
  Sparkles, Users,
} from 'lucide-react'
import {
  getPublicAgent, pageUrl, setPublicAgent, type PageSettings, type PublicChange, type PublicState,
} from '../../services/publicAgents'
import { useSharedAgentStore } from '../../stores/sharedAgentStore'
import { Button, inputCls, labelCls, Switch } from '../console/parts'
import { CopyButton } from './bits'
import { CodesView } from './CodesView'
import { LookEditor, type LookDraft } from './LookEditor'
import { PagePreview, type PreviewPage } from './PagePreview'
import { useAgentAvatarStore } from '../../stores/agentAvatarStore'
import { AgentPicture, useAvatarImage } from '../agents/AgentPicture'
import { QrDialog } from './QrCode'
import { compact } from './when'
import { initials } from '../../utils/initials'

type Tab = 'codes' | 'page' | 'settings'

const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/
const HEX = /^#[0-9a-f]{6}$/i

function draftOf(s: PageSettings | undefined): LookDraft {
  return {
    title: s?.title || '',
    tagline: s?.tagline || '',
    welcome: s?.welcome || '',
    starters: [...(s?.starters || [])],
    accent: s?.accent || '',
    theme: s?.theme || 'auto',
  }
}

function settingsOf(d: LookDraft): PageSettings {
  return {
    title: d.title.trim(), tagline: d.tagline.trim(), welcome: d.welcome.trim(),
    starters: d.starters.map((s) => s.trim()).filter(Boolean), accent: HEX.test(d.accent) ? d.accent.toLowerCase() : '',
    theme: d.theme,
  }
}

function sameLook(a: LookDraft, b: LookDraft): boolean {
  return JSON.stringify(settingsOf(a)) === JSON.stringify(settingsOf(b))
}

function slugProblem(slug: string): string {
  if (!slug) return 'Type an address'
  if (slug.length > 48) return 'At most 48 characters'
  if (!SLUG_RE.test(slug)) return 'Lowercase letters, digits and single dashes'
  return ''
}

const STATUS: Record<string, { text: string; dot: string; hint: string }> = {
  open: { text: 'Live', dot: 'bg-emerald-500', hint: 'Visitors can chat now' },
  asleep: { text: 'Live', dot: 'bg-emerald-500', hint: 'It wakes up when a visitor starts' },
  stopped: { text: 'Offline', dot: 'bg-amber-500', hint: 'Start the agent so visitors can chat' },
  paused: { text: 'Paused', dot: 'bg-amber-500', hint: 'Visitors see “taking a break”' },
  gone: { text: 'Unavailable', dot: 'bg-red-500', hint: 'The agent can’t be reached through Flight Deck' },
}

function AddressField({ value, onChange, id }: { value: string; onChange: (v: string) => void; id: string }) {
  return (
    <div className="flex items-stretch overflow-hidden rounded-xl border border-zinc-700 bg-zinc-950 focus-within:border-violet-500/60 focus-within:ring-2 focus-within:ring-violet-500/15">
      <span className="flex items-center whitespace-nowrap border-r border-zinc-800 bg-zinc-900/60 px-3 font-mono text-xs text-zinc-500">
        {window.location.host}/a/
      </span>
      <input id={id} value={value} maxLength={48} spellCheck={false} autoCapitalize="off"
        onChange={(e) => onChange(e.target.value.toLowerCase().replace(/\s+/g, '-'))}
        className="min-w-0 flex-1 bg-transparent px-3 py-2 font-mono text-sm text-zinc-100 focus:outline-none" />
    </div>
  )
}

// ── Before: what a public page is, and the one action ──

function GoPublic({ st, busy, onPublish }: {
  st: PublicState
  busy: boolean
  onPublish: (slug: string, takeFromTeam: boolean) => void
}) {
  const [slug, setSlug] = useState(st.suggested_slug)
  const problem = slugProblem(slug)
  const people = st.team.members
  const shared = st.team.everyone || people > 0
  const whom = st.team.everyone ? 'everyone on this deck' : `${people} ${people === 1 ? 'person' : 'people'} on this deck`
  const points = [
    { icon: KeyRound, title: 'One code, one visitor', text: 'Each person you invite gets their own private conversations and files. No account needed.' },
    { icon: Gauge, title: 'Limits you set', text: 'Daily messages and tokens for each code and for the whole page. Their turns count against your allowance too.' },
    { icon: Eye, title: 'You stay in charge', text: 'You can see their conversations, pause the page, or revoke a code at any time.' },
  ]
  return (
    <div className="mx-auto max-w-xl py-4">
      <div className="text-center">
        <span className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-500/20 to-sky-500/10 text-violet-600 ring-1 ring-violet-500/20 dark:text-violet-300">
          <Globe className="h-7 w-7" />
        </span>
        <h3 className="mt-4 text-xl font-semibold tracking-tight text-zinc-100">Give {st.name} a page of its own</h3>
        <p className="mx-auto mt-1.5 max-w-md text-sm leading-relaxed text-zinc-500">
          People you give an access code can chat with it on a clean page, on their phone or computer — no Flight Deck account.
        </p>
      </div>
      <ul className="mt-6 grid gap-2.5">
        {points.map((p) => (
          <li key={p.title} className="flex items-start gap-3 rounded-xl border border-zinc-800 bg-zinc-900/40 px-4 py-3">
            <p.icon className="mt-0.5 h-4 w-4 shrink-0 text-violet-600 dark:text-violet-400" />
            <span>
              <span className="block text-sm font-medium text-zinc-200">{p.title}</span>
              <span className="block text-xs leading-relaxed text-zinc-500">{p.text}</span>
            </span>
          </li>
        ))}
      </ul>
      <div className="mt-6">
        <label htmlFor="pub-slug-new" className={labelCls}>Its address</label>
        <AddressField id="pub-slug-new" value={slug} onChange={setSlug} />
        <p className={`mt-1.5 text-[11px] ${slug && problem ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
          {slug && problem ? problem : 'You can change it later.'}
        </p>
      </div>
      {shared ? (
        <div className="mt-5 rounded-xl border border-amber-500/30 bg-amber-500/5 p-4">
          <p className="text-sm leading-relaxed text-amber-700 dark:text-amber-300">
            It’s shared with {whom}. An agent is either shared with your team or public, not both — making it public takes it back from them first.
          </p>
          <Button className="mt-3 w-full" variant="primary" icon={Globe} busy={busy} disabled={!!problem}
            onClick={() => {
              if (window.confirm(`Stop sharing ${st.name} with ${whom} and make it public? They lose it now and are told.`)) onPublish(slug, true)
            }}>
            Stop sharing with {st.team.everyone ? 'everyone' : whom.replace(' on this deck', '')} and make it public
          </Button>
        </div>
      ) : (
        <Button className="mt-5 w-full" variant="primary" icon={Globe} busy={busy} disabled={!!problem}
          onClick={() => onPublish(slug, false)}>
          Make it public
        </Button>
      )}
    </div>
  )
}

// ── After: settings ──

const digits = (v: string) => v.replace(/[^\d]/g, '').slice(0, 10)

/** New visitors get a code of their own from the page: the switch, and each
 *  new visitor's limits. */
function NewVisitors({ st, busy, apply }: {
  st: PublicState
  busy: string
  apply: (change: PublicChange, what: string, confirm?: string) => Promise<void>
}) {
  const pub = st.public!
  const auto = pub.auto_codes
  const [msgs, setMsgs] = useState(String(auto.messages_per_day))
  const [toks, setToks] = useState(String(auto.tokens_per_day))
  const [perDay, setPerDay] = useState(String(auto.per_day))
  const [days, setDays] = useState(String(auto.expires_days))
  const fields = [msgs, toks, perDay, days]
  const changed = msgs !== String(auto.messages_per_day) || toks !== String(auto.tokens_per_day)
    || perDay !== String(auto.per_day) || days !== String(auto.expires_days)
  const tooLong = Number(days) > st.limits.max_expiry_days
  const tooMany = Number(perDay) > st.limits.max_new_visitors_per_day
  const noCaps = !pub.daily_message_cap && !pub.daily_token_cap
  const gotOne = st.codes.filter((c) => c.origin === 'auto' && c.status === 'active').length

  const turn = (on: boolean) => void apply({ auto_codes: { on } }, 'auto', on
    ? `Let anyone with the page’s link in? Each new visitor gets a code of their own with ${auto.messages_per_day ? `${auto.messages_per_day} messages a day` : 'no daily message limit'}${auto.per_day ? `, up to ${auto.per_day} new visitors a day` : ''}. Their turns count against your own allowance.`
    : undefined)

  return (
    <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5">
      <div className="flex items-start gap-3">
        <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
          <Sparkles className="h-4 w-4" />
        </span>
        <div className="min-w-0 flex-1">
          <h4 className="text-sm font-semibold text-zinc-100">New visitors get a code automatically</h4>
          <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
            Anyone with the page’s link can press Start and get a code of their own — no one has to make or send it. Each one shows up under Codes, with its own private conversations.
          </p>
        </div>
        <Switch on={auto.on} busy={busy === 'auto'} label="New visitors get a code automatically" onChange={turn} />
      </div>
      {!auto.on && gotOne > 0 && (
        <p className="mt-3 text-[11px] text-zinc-500">
          {gotOne === 1 ? 'One code a new visitor got still works' : `${gotOne} codes new visitors got still work`}. Revoke them under Codes if you want them gone.
        </p>
      )}
      {auto.on && (
        <>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="pub-auto-msgs" className={labelCls}>Messages a day, each visitor</label>
              <input id="pub-auto-msgs" className={inputCls} inputMode="numeric" value={msgs} onChange={(e) => setMsgs(digits(e.target.value))} />
            </div>
            <div>
              <label htmlFor="pub-auto-toks" className={labelCls}>Tokens a day, each visitor</label>
              <input id="pub-auto-toks" className={inputCls} inputMode="numeric" value={toks} onChange={(e) => setToks(digits(e.target.value))} />
            </div>
            <div>
              <label htmlFor="pub-auto-perday" className={labelCls}>New visitors a day</label>
              <input id="pub-auto-perday" className={inputCls} inputMode="numeric" value={perDay} onChange={(e) => setPerDay(digits(e.target.value))} />
              <p className={`mt-1 text-[11px] ${tooMany ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
                {tooMany ? `At most ${st.limits.max_new_visitors_per_day.toLocaleString()}` : `Today: ${st.new_visitors_today}`}
              </p>
            </div>
            <div>
              <label htmlFor="pub-auto-days" className={labelCls}>A visitor’s code lasts (days)</label>
              <input id="pub-auto-days" className={inputCls} inputMode="numeric" value={days} onChange={(e) => setDays(digits(e.target.value))} />
              <p className={`mt-1 text-[11px] ${tooLong ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
                {tooLong ? `At most ${st.limits.max_expiry_days}` : '0 keeps it working for good'}
              </p>
            </div>
          </div>
          <p className="mt-2 text-[11px] text-zinc-500">0 for no limit. Changes apply to visitors who come in from now on.</p>
          {noCaps && (
            <p className="mt-3 rounded-xl border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-[11px] leading-relaxed text-amber-700 dark:text-amber-300">
              Anyone can come in now. Set limits for all visitors together below, so strangers can’t spend more than you mean to.
            </p>
          )}
          <div className="mt-3 flex justify-end">
            <Button busy={busy === 'auto-limits'} disabled={!changed || fields.includes('') || tooLong || tooMany}
              onClick={() => void apply({ auto_codes: {
                messages_per_day: Number(msgs), tokens_per_day: Number(toks), per_day: Number(perDay), expires_days: Number(days),
              } }, 'auto-limits')}>
              Save
            </Button>
          </div>
        </>
      )}
    </section>
  )
}

// How many of this agent's visitors get a reply at the same time: its own
// limit in the deck's visitor line (public_line.py), or the deck's.
function RepliesAtOnce({ st, busy, apply }: {
  st: PublicState
  busy: string
  apply: (change: PublicChange, what: string, confirm?: string) => Promise<void>
}) {
  const pub = st.public!
  const line = st.line
  const [limit, setLimit] = useState(String(pub.line_limit))
  const tooMany = Number(limit) > line.max_limit
  const changed = limit !== String(pub.line_limit)
  const deckOn = line.max_running > 0
  const zero = deckOn && line.per_agent > 0
    ? `0 uses the deck’s limit for one agent (${line.per_agent}).`
    : '0 means no limit of its own.'
  const own = pub.line_limit > 0

  return (
    <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5">
      <div className="flex items-start gap-3">
        <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-zinc-800 text-zinc-400">
          <Users className="h-4 w-4" />
        </span>
        <div className="min-w-0 flex-1">
          <h4 className="text-sm font-semibold text-zinc-100">Replies at once</h4>
          <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
            How many of this agent’s visitors get a reply at the same time. The others wait their turn and see their place in line. {zero}
            {deckOn && ` All public agents together get at most ${line.max_running} at once.`}
          </p>
        </div>
      </div>
      <div className="mt-3 flex items-end gap-2">
        <div className="w-32">
          <label htmlFor="pub-line-limit" className={labelCls}>Most at once</label>
          <input id="pub-line-limit" className={inputCls} inputMode="numeric" value={limit}
            onChange={(e) => setLimit(digits(e.target.value).slice(0, 4))} />
        </div>
        <Button busy={busy === 'line'} disabled={!changed || limit === '' || tooMany}
          onClick={() => apply({ line_limit: Number(limit) }, 'line')}>
          Save
        </Button>
      </div>
      <p className={`mt-1.5 text-[11px] tabular-nums ${tooMany ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
        {tooMany
          ? `At most ${line.max_limit}.`
          : `Now: ${line.running}${own ? ` of ${pub.line_limit}` : ''} running${line.waiting ? `, ${line.waiting} waiting` : ''}.`}
      </p>
    </section>
  )
}

function SettingsView({ st, busy, apply }: {
  st: PublicState
  busy: string
  apply: (change: PublicChange, what: string, confirm?: string) => Promise<void>
}) {
  const pub = st.public!
  const [slug, setSlug] = useState(pub.slug)
  const [msgCap, setMsgCap] = useState(String(pub.daily_message_cap))
  const [tokCap, setTokCap] = useState(String(pub.daily_token_cap))
  const slugBad = slugProblem(slug)
  const capsChanged = msgCap !== String(pub.daily_message_cap) || tokCap !== String(pub.daily_token_cap)
  const activeCodes = st.codes.filter((c) => c.status === 'active').length
  const title = pub.settings.title || st.page.defaults.title

  return (
    <div className="mx-auto max-w-2xl space-y-4">
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5">
        <h4 className="text-sm font-semibold text-zinc-100">Address</h4>
        <p className="mt-0.5 text-xs text-zinc-500">Where the page lives.</p>
        <div className="mt-3 flex flex-col gap-2 sm:flex-row">
          <div className="min-w-0 flex-1"><AddressField id="pub-slug" value={slug} onChange={setSlug} /></div>
          <Button busy={busy === 'slug'} disabled={slug === pub.slug || !!slugBad}
            onClick={() => apply({ slug }, 'slug', 'Change the address? Links you’ve sent stop working, and visitors sign in again with their code.')}>
            Change
          </Button>
        </div>
        {slug !== pub.slug && (
          <p className={`mt-1.5 text-[11px] ${slugBad ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
            {slugBad || 'Links you’ve sent stop working; visitors sign in again with their code.'}
          </p>
        )}
      </section>

      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5">
        <div className="flex items-start gap-3">
          <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-zinc-800 text-zinc-400">
            <LogIn className="h-4 w-4" />
          </span>
          <div className="min-w-0 flex-1">
            <h4 className="text-sm font-semibold text-zinc-100">Show on the sign-in page</h4>
            <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">
              People who open this deck’s sign-in page see {title} there and can open its page — {pub.auto_codes.on
                ? 'new visitors start chatting right away'
                : 'they still need a code to chat'}. Not while the page is paused.
            </p>
          </div>
          <Switch on={pub.listed} busy={busy === 'listed'} label="Show on the sign-in page"
            onChange={(on) => void apply({ listed: on }, 'listed')} />
        </div>
      </section>

      <NewVisitors key={JSON.stringify(pub.auto_codes)} st={st} busy={busy} apply={apply} />

      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5">
        <h4 className="text-sm font-semibold text-zinc-100">Limits for all visitors together</h4>
        <p className="mt-0.5 text-xs text-zinc-500">On top of each code’s own limits. 0 for no limit.</p>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          <div>
            <label htmlFor="pub-msgcap" className={labelCls}>Messages a day</label>
            <input id="pub-msgcap" className={inputCls} inputMode="numeric" value={msgCap} onChange={(e) => setMsgCap(digits(e.target.value))} />
            <p className="mt-1 text-[11px] text-zinc-500">Today: {st.today.messages}</p>
          </div>
          <div>
            <label htmlFor="pub-tokcap" className={labelCls}>Tokens a day</label>
            <input id="pub-tokcap" className={inputCls} inputMode="numeric" value={tokCap} onChange={(e) => setTokCap(digits(e.target.value))} />
            <p className="mt-1 text-[11px] text-zinc-500">Today: {compact(st.today.tokens)}</p>
          </div>
        </div>
        <div className="mt-3 flex justify-end">
          <Button busy={busy === 'caps'} disabled={!capsChanged || msgCap === '' || tokCap === ''}
            onClick={() => apply({ daily_message_cap: Number(msgCap), daily_token_cap: Number(tokCap) }, 'caps')}>
            Save limits
          </Button>
        </div>
      </section>

      <RepliesAtOnce key={pub.line_limit} st={st} busy={busy} apply={apply} />

      <section className="rounded-2xl border border-red-500/20 bg-red-500/[0.03] p-5">
        <h4 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
          <ShieldAlert className="h-4 w-4 text-red-600 dark:text-red-400" /> Make private
        </h4>
        <p className="mt-1 text-xs leading-relaxed text-zinc-500">
          The page goes offline and its codes stop working here. A code that also opens another of your public agents keeps working there. You can make it public again later and restore the codes.
        </p>
        <div className="mt-3 flex justify-end">
          <Button variant="danger" busy={busy === 'off'}
            onClick={() => apply({ on: false }, 'off',
              `Make ${st.name} private? The page goes offline${activeCodes ? ` and its ${activeCodes} active ${activeCodes === 1 ? 'code stops' : 'codes stop'} working` : ''}.`)}>
            Make private
          </Button>
        </div>
      </section>
    </div>
  )
}

// ── The panel ──

export function PublicPanel({ agentRef }: { agentRef: string }) {
  const [st, setSt] = useState<PublicState | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const [tab, setTab] = useState<Tab>('codes')
  const [draft, setDraft] = useState<LookDraft | null>(null)
  const [qr, setQr] = useState(false)

  const adopt = useCallback((next: PublicState) => {
    setSt(next)
    // The look's draft follows what is saved, unless the owner is editing it.
    setDraft((d) => (d && next.public && !sameLook(d, draftOf(next.public.settings)) ? d : draftOf(next.public?.settings)))
  }, [])

  const reload = useCallback(async () => {
    try {
      adopt(await getPublicAgent(agentRef))
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load the public page')
    }
  }, [agentRef, adopt])

  useEffect(() => { void reload() }, [reload])

  const apply = useCallback(async (change: PublicChange, what: string, confirm?: string) => {
    if (confirm && !window.confirm(confirm)) return
    setBusy(what)
    try {
      const next = await setPublicAgent(agentRef, change)
      setSt(next)
      if (what === 'look' || what === 'on') setDraft(draftOf(next.public?.settings))
      if (what === 'on') setTab('codes')
      setError('')
      void useSharedAgentStore.getState().fetch()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setBusy('')
    }
  }, [agentRef])

  const saved = useMemo(() => draftOf(st?.public?.settings), [st?.public?.settings])
  const dirty = !!draft && !sameLook(draft, saved)

  // The picture the agent wears in this deck: the page shows it too.
  const avatar = useAgentAvatarStore((a) => (st?.page.avatar_key ? a.avatars[st.page.avatar_key] : undefined))
  const avatarImage = useAvatarImage(avatar && 'image' in avatar ? avatar.image : undefined)

  const preview: PreviewPage | null = useMemo(() => {
    if (!st || !draft) return null
    const s = settingsOf(draft)
    return {
      title: s.title || st.page.defaults.title,
      tagline: s.tagline || '',
      welcome: s.welcome || '',
      starters: s.starters || [],
      accent: s.accent || st.page.defaults.accent,
      theme: s.theme || 'auto',
      disclaimer: st.page.disclaimer,
      status: st.page.status,
      files: st.page.files,
      auto: !!st.public?.auto_codes?.on,
      picture: avatar && 'emoji' in avatar ? { emoji: avatar.emoji } : avatarImage ? { image: avatarImage } : null,
    }
  }, [st, draft, avatar, avatarImage])

  if (!st) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 py-16 text-sm text-zinc-500">
        {error ? (
          <>
            <p className="text-red-600 dark:text-red-400">{error}</p>
            <Button icon={RotateCcw} onClick={() => void reload()}>Try again</Button>
          </>
        ) : <Loader2 className="h-5 w-5 animate-spin" />}
      </div>
    )
  }

  const banner = error && (
    <div role="alert" className="mb-4 rounded-xl border border-red-500/30 bg-red-500/5 px-4 py-2.5 text-sm text-red-700 dark:text-red-300">{error}</div>
  )

  if (!st.public) {
    return (
      <div className="p-5">
        {banner}
        <GoPublic st={st} busy={busy === 'on'}
          onPublish={(slug, take) => void apply({ on: true, slug, ...(take ? { take_from_team: true } : {}) }, 'on')} />
      </div>
    )
  }

  const pub = st.public
  const url = pageUrl(pub.path)
  const title = pub.settings.title || st.page.defaults.title
  const accent = HEX.test(pub.settings.accent || '') ? pub.settings.accent! : st.page.defaults.accent
  const status = STATUS[st.page.status || 'open'] || STATUS.open
  const tabs: { value: Tab; label: string; icon: typeof KeyRound; count?: number }[] = [
    { value: 'codes', label: 'Codes', icon: KeyRound, count: st.codes.length },
    { value: 'page', label: 'Page', icon: Palette },
    { value: 'settings', label: 'Settings', icon: Settings2 },
  ]

  return (
    <div className="flex min-h-full flex-col">
      <div className="border-b border-zinc-800 px-5 pt-4 pb-0">
        {banner}
        <div className="flex flex-wrap items-center gap-3.5">
          <span className="relative flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-[14px] text-sm font-semibold text-white shadow-sm"
            style={{ background: accent }} aria-hidden="true">
            {st.page.avatar_key ? <AgentPicture agentId={st.page.avatar_key} name={title} size="md" /> : initials(title)}
          </span>
          <div className="min-w-0 flex-1 basis-52">
            <div className="flex min-w-0 items-center gap-2">
              <span className="truncate text-[15px] font-semibold text-zinc-100">{title}</span>
              <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-zinc-800/80 px-2 py-0.5 text-[11px] font-medium text-zinc-300" title={status.hint}>
                <span className={`h-1.5 w-1.5 rounded-full ${status.dot} ${st.page.status === 'open' ? 'animate-pulse' : ''}`} />
                {status.text}
              </span>
            </div>
            <div className="mt-0.5 flex min-w-0 items-center gap-0.5">
              <a href={url} target="_blank" rel="noreferrer" className="min-w-0 truncate font-mono text-xs text-zinc-400 hover:text-violet-600 hover:underline dark:hover:text-violet-300">
                {url.replace(/^https?:\/\//, '')}
              </a>
              <CopyButton text={url} compact label="Copy the page’s link" />
              <button type="button" onClick={() => setQr(true)} aria-label="QR code" title="QR code"
                className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
                <QrCode className="h-3.5 w-3.5" />
              </button>
              <a href={url} target="_blank" rel="noreferrer" aria-label="Open the page" title="Open the page"
                className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
          </div>
          <label className="flex w-full shrink-0 items-center justify-between gap-2.5 rounded-xl border border-zinc-800 bg-zinc-900/50 py-1.5 pl-3 pr-2 sm:w-auto">
            <span className="text-xs">
              <span className="block font-medium text-zinc-200">{pub.paused ? 'Paused' : 'Open to visitors'}</span>
              <span className="block text-[11px] text-zinc-500">{pub.paused ? 'Nobody can chat' : pub.auto_codes.on ? 'Anyone with the link' : 'With a code'}</span>
            </span>
            <Switch on={!pub.paused} busy={busy === 'pause'} label="Open to visitors"
              onChange={(on) => void apply({ paused: !on }, 'pause')} />
          </label>
        </div>
        <div role="tablist" aria-label="Public page" className="-mb-px mt-4 flex gap-1">
          {tabs.map((t) => {
            const on = tab === t.value
            return (
              <button key={t.value} type="button" role="tab" aria-selected={on} onClick={() => setTab(t.value)}
                className={`flex items-center gap-1.5 border-b-2 px-3 py-2 text-sm font-medium transition-colors ${on
                  ? 'border-violet-500 text-zinc-100' : 'border-transparent text-zinc-500 hover:text-zinc-200'}`}>
                <t.icon className="h-3.5 w-3.5" />{t.label}
                {t.count !== undefined && t.count > 0 && (
                  <span className="rounded-full bg-zinc-800 px-1.5 text-[11px] tabular-nums text-zinc-400">{t.count}</span>
                )}
                {t.value === 'page' && dirty && <span className="h-1.5 w-1.5 rounded-full bg-amber-500" title="Unsaved changes" />}
              </button>
            )
          })}
        </div>
      </div>

      <div className="flex-1 p-5">
        {tab === 'codes' && <CodesView st={st} reload={reload} onError={setError} />}
        {tab === 'page' && draft && preview && (
          <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_auto]">
            <div className="min-w-0">
              <LookEditor draft={draft} info={st.page} agentName={st.name}
                onChange={(patch) => setDraft((d) => (d ? { ...d, ...patch } : d))} />
              <div className="sticky bottom-0 z-10 -mb-5 mt-6 flex items-center justify-end gap-2 border-t border-zinc-800 bg-zinc-900 py-3">
                {dirty && <span className="mr-auto text-xs text-zinc-500">Unsaved changes</span>}
                <Button variant="ghost" disabled={!dirty} onClick={() => setDraft(saved)}>Discard</Button>
                <Button variant="primary" busy={busy === 'look'} disabled={!dirty}
                  onClick={() => draft && void apply({ settings: settingsOf(draft) }, 'look')}>Save</Button>
              </div>
            </div>
            <div className="lg:sticky lg:top-0 lg:self-start">
              <PagePreview page={preview} />
            </div>
          </div>
        )}
        {tab === 'settings' && <SettingsView key={`${pub.slug}:${pub.daily_message_cap}:${pub.daily_token_cap}`} st={st} busy={busy} apply={apply} />}
      </div>

      {qr && (
        <QrDialog text={url} title="The page’s QR code" filename={`${pub.slug}-page`}
          hint="Scanning it opens the page; the visitor types their code there. For one person, use the QR on their code instead: it has the code in it."
          onClose={() => setQr(false)} />
      )}
    </div>
  )
}
