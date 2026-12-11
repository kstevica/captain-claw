// The Share dialog's Public side (an admin's own agent, on a deck with public
// agents): give the agent a page of its own at /a/<address> that anyone with
// an access code can use. Before: what it means, and the one action (taking
// it back from the team first when it is shared there). After: the Public
// console, full window — a sidebar with the agent, its link, the live switch
// and seven sections: Overview (what visitors do), Conversations (their chats,
// read whole), Owner chat (ask the agent about them, write to one), Visitors
// (the codes), Apps (small web apps for visitors, AppsView.tsx), Page (the
// look, with a live preview) and
// Settings (who can come in, the sign-in page, limits, replies at once, the
// address and "make private", in SettingsView.tsx).

import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  ExternalLink, Eye, Gauge, Globe, KeyRound, LayoutDashboard, LayoutGrid, Loader2, MessageCircle, MessagesSquare, Palette, QrCode, RefreshCw,
  RotateCcw, Settings2, X,
} from 'lucide-react'
import {
  getPublicAgent, needsTerms, pageUrl, setPublicAgent, type PageSettings, type PublicChange, type PublicState,
} from '../../services/publicAgents'
import { CreatorTermsDialog } from '../studio/CreatorTermsDialog'
import { useSharedAgentStore } from '../../stores/sharedAgentStore'
import { Button, labelCls, Switch } from '../console/parts'
import { CopyButton } from './bits'
import { AppsView } from './AppsView'
import { CodesView } from './CodesView'
import { slugProblem } from './address'
import { AddressField, SettingsView } from './SettingsView'
import { ConversationsView } from './ConversationsView'
import { OverviewView } from './OverviewView'
import { OwnerChatView } from './OwnerChatView'
import { LookEditor, type LookDraft } from './LookEditor'
import { PagePreview, type PreviewPage, type PreviewScreen } from './PagePreview'
import { useAgentAvatarStore } from '../../stores/agentAvatarStore'
import { AgentPicture, useAvatarImage } from '../agents/AgentPicture'
import { QrDialog } from './QrCode'
import { initials } from '../../utils/initials'

type Section = 'overview' | 'conversations' | 'chat' | 'visitors' | 'apps' | 'page' | 'settings'

const SECTIONS: { value: Section; label: string; icon: typeof KeyRound; hint: string }[] = [
  { value: 'overview', label: 'Overview', icon: LayoutDashboard, hint: 'What visitors do with it: when they come, what they ask, what it makes' },
  { value: 'conversations', label: 'Conversations', icon: MessagesSquare, hint: 'Every visitor’s chats, as their page showed them' },
  { value: 'chat', label: 'Owner chat', icon: MessageCircle, hint: 'Ask the agent about your visitors, or write to one of them' },
  { value: 'visitors', label: 'Visitors', icon: KeyRound, hint: 'Their codes: who can come in, their limits, when they were last here' },
  { value: 'apps', label: 'Apps', icon: LayoutGrid, hint: 'Small web apps visitors open beside the chat, and what they save in them' },
  { value: 'page', label: 'Page', icon: Palette, hint: 'How the page looks, with a live preview' },
  { value: 'settings', label: 'Settings', icon: Settings2, hint: 'Who can come in, daily limits, replies at once, the address' },
]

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

const STATUS: Record<string, { text: string; dot: string; hint: string }> = {
  open: { text: 'Live', dot: 'bg-emerald-500', hint: 'Visitors can chat now' },
  asleep: { text: 'Live', dot: 'bg-emerald-500', hint: 'It wakes up when a visitor starts' },
  stopped: { text: 'Offline', dot: 'bg-amber-500', hint: 'Start the agent so visitors can chat' },
  paused: { text: 'Paused', dot: 'bg-amber-500', hint: 'Visitors see “taking a break”' },
  gone: { text: 'Unavailable', dot: 'bg-red-500', hint: 'The agent can’t be reached through Flight Deck' },
}

// ── Before: what a public page is, and the one action ──

function GoPublic({ st, busy, onPublish }: {
  st: PublicState
  busy: boolean
  onPublish: (slug: string, takeFromTeam: boolean) => void
}) {
  const [slug, setSlug] = useState(st.suggested_slug)
  const problem = slugProblem(slug)
  // Creators mode (creators.py): whether this owner may publish, and their
  // plan's public pages at once (cap null: no limit).
  const pubs = st.publishing
  const refused = pubs && !pubs.may
    ? (pubs.suspended
      ? `An admin suspended you as a creator, so you can’t make agents public right now.${pubs.suspended.reason ? ` The reason they gave: “${pubs.suspended.reason}”` : ''} Ask an admin if you think it’s a mistake.`
      : 'You can’t make agents public on this deck. An admin can make you a creator.')
    : ''
  // An admin took this agent's page down (C6): it waits for an admin.
  const down = st.taken_down
    ? `An admin took this page down, so you can’t make it public again until an admin allows it.${st.taken_down.reason ? ` The reason they gave: “${st.taken_down.reason}”` : ''} Ask an admin if you think it’s a mistake.`
    : ''
  const full = pubs && pubs.cap !== null && pubs.live >= pubs.cap
    ? (pubs.cap === 0 ? 'Your plan doesn’t include public pages.'
      : `Your plan allows ${pubs.cap} public ${pubs.cap === 1 ? 'page' : 'pages'} at once, and ${pubs.live === 1 ? 'one is' : `${pubs.live} are`} live. Take one down first.`)
    : ''
  const blocked = refused || down || full
  const people = st.team.members
  const shared = st.team.everyone || people > 0
  const whom = st.team.everyone ? 'everyone on this deck' : `${people} ${people === 1 ? 'person' : 'people'} on this deck`
  const points = [
    { icon: KeyRound, title: 'One code, one visitor', text: 'Each person you invite gets their own private conversations and files. No account needed.' },
    { icon: Gauge, title: 'Limits you set', text: 'Daily messages and tokens for each code and for the whole page. Their turns don’t use your own allowance.' },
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
      {blocked ? (
        <p role="alert" className="mt-5 rounded-xl border border-amber-500/30 bg-amber-500/5 px-4 py-3 text-sm leading-relaxed text-amber-700 dark:text-amber-300">
          {blocked}
        </p>
      ) : pubs && pubs.cap !== null && (
        <p className="mt-3 text-[11px] text-zinc-500" data-testid="page-cap">
          Public pages: {pubs.live} of {pubs.cap} on your plan.
        </p>
      )}
      {shared ? (
        <div className="mt-5 rounded-xl border border-amber-500/30 bg-amber-500/5 p-4">
          <p className="text-sm leading-relaxed text-amber-700 dark:text-amber-300">
            It’s shared with {whom}. An agent is either shared with your team or public, not both — making it public takes it back from them first.
          </p>
          <Button className="mt-3 w-full" variant="primary" icon={Globe} busy={busy} disabled={!!problem || !!blocked}
            onClick={() => {
              if (window.confirm(`Stop sharing ${st.name} with ${whom} and make it public? They lose it now and are told.`)) onPublish(slug, true)
            }}>
            Stop sharing with {st.team.everyone ? 'everyone' : whom.replace(' on this deck', '')} and make it public
          </Button>
        </div>
      ) : (
        <Button className="mt-5 w-full" variant="primary" icon={Globe} busy={busy} disabled={!!problem || !!blocked}
          onClick={() => onPublish(slug, false)}>
          Make it public
        </Button>
      )}
      {!blocked && pubs?.terms?.needed && (
        <p className="mt-2 text-center text-[11px] text-zinc-500" data-testid="terms-first">
          {pubs.terms.accepted ? 'The deck’s terms for creators changed: you’ll read and accept them first.'
            : 'First you’ll read and accept the deck’s terms for creators.'}
        </p>
      )}
    </div>
  )
}

// ── The panel ──

export function PublicPanel({ agentRef, onClose, onChange, readAgainOn = '' }: {
  agentRef: string
  onClose?: () => void
  /** After a change the owner made here (Studio's list follows it). */
  onChange?: () => void
  /** Read again when this changes: Studio passes the agent's name, which a rename may give its page. */
  readAgainOn?: string
}) {
  const [st, setSt] = useState<PublicState | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  // Making it public waits for the deck's terms (C7): the change to make once accepted.
  const [termsFor, setTermsFor] = useState<PublicChange | null>(null)
  const [picked, setPicked] = useState<Section | null>(null)
  const [draft, setDraft] = useState<LookDraft | null>(null)
  const [qr, setQr] = useState(false)
  // The phone beside the look: the screen of the part being edited.
  const [screen, setScreen] = useState<PreviewScreen>('gate')
  // Conversations: one visitor's ('' = everyone's), and the one being read.
  const [convCode, setConvCode] = useState('')
  const [convOpen, setConvOpen] = useState('')
  // Fresh numbers whenever a page opens, and when the owner asks.
  const [tick, setTick] = useState(0)
  const [refreshing, setRefreshing] = useState(false)
  const [fresh, setFresh] = useState<Date | null>(null)

  const adopt = useCallback((next: PublicState) => {
    setSt(next)
    // The look's draft follows what is saved, unless the owner is editing it.
    setDraft((d) => (d && next.public && !sameLook(d, draftOf(next.public.settings)) ? d : draftOf(next.public?.settings)))
  }, [])

  const reload = useCallback(async () => {
    try {
      adopt(await getPublicAgent(agentRef))
      setFresh(new Date())
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load the public page')
    }
  }, [agentRef, adopt])

  useEffect(() => { void reload() }, [reload, readAgainOn])

  const apply = useCallback(async (change: PublicChange, what: string, confirm?: string) => {
    if (confirm && !window.confirm(confirm)) return
    setBusy(what)
    try {
      const next = await setPublicAgent(agentRef, change)
      setSt(next)
      if (what === 'look' || what === 'on') setDraft(draftOf(next.public?.settings))
      if (what === 'on') setPicked('visitors')
      setError('')
      void useSharedAgentStore.getState().fetch()
      onChange?.()
    } catch (e) {
      if (needsTerms(e)) setTermsFor(change)
      else setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setBusy('')
    }
  }, [agentRef, onChange])

  // The page's own numbers (tick) and the codes, the look and the settings (reload).
  const refresh = useCallback(async () => {
    setRefreshing(true)
    setTick((n) => n + 1)
    await reload()
    setRefreshing(false)
  }, [reload])

  // Opening a page, even the one already open, shows it as it is now. A look
  // or settings being edited is kept: adopt() leaves an unsaved draft alone.
  const open = useCallback((s: Section) => {
    setPicked(s)
    void refresh()
  }, [refresh])

  const openConversation = useCallback((id: string) => {
    setConvCode('')
    setConvOpen(id)
    open('conversations')
  }, [open])
  const visitorConversations = useCallback((codeId: string) => {
    setConvCode(codeId)
    setConvOpen('')
    open('conversations')
  }, [open])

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
      made_by: st.page.made_by ?? null,
      share: st.public?.settings?.share !== false,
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

  // The deck paused the page (creators.py: its owner is no longer a creator):
  // the owner's own switch can't open it again.
  const held = !!st.public?.held
  const banner = (error || held) && (
    <>
      {held && (
        <div role="status" data-testid="held" className="mb-4 rounded-xl border border-amber-500/30 bg-amber-500/5 px-4 py-2.5 text-sm text-amber-700 dark:text-amber-300">
          {st.public?.held_text || 'The deck paused this page.'}
        </div>
      )}
      {error && <div role="alert" className="mb-4 rounded-xl border border-red-500/30 bg-red-500/5 px-4 py-2.5 text-sm text-red-700 dark:text-red-300">{error}</div>}
    </>
  )

  if (!st.public) {
    const publish = (change: PublicChange) => {
      if (st.publishing?.terms?.needed) setTermsFor(change)  // read and accept them first
      else void apply(change, 'on')
    }
    return (
      <div className="p-5">
        {banner}
        <GoPublic st={st} busy={busy === 'on'}
          onPublish={(slug, take) => publish({ on: true, slug, ...(take ? { take_from_team: true } : {}) })} />
        {termsFor && (
          <CreatorTermsDialog onClose={() => setTermsFor(null)} onAccepted={() => void apply(termsFor, 'on')} />
        )}
      </div>
    )
  }

  const pub = st.public
  const url = pageUrl(pub.path)
  const title = pub.settings.title || st.page.defaults.title
  const accent = HEX.test(pub.settings.accent || '') ? pub.settings.accent! : st.page.defaults.accent
  const status = STATUS[st.page.status || 'open'] || STATUS.open
  // Paused by its owner with words of their own (Settings → While it's paused).
  const statusHint = st.page.status === 'paused' && pub.paused && !held && pub.settings.paused_message
    ? 'Visitors see your message' : status.hint
  // New pages start where the work is: making codes; then what visitors do.
  const section: Section = picked ?? (st.codes.length ? 'overview' : 'visitors')
  const here = SECTIONS.find((s) => s.value === section)!
  const count = (s: Section) => (s === 'visitors' ? st.codes.length : 0)

  const picture = (big: boolean) => (
    <span className={`relative flex shrink-0 items-center justify-center overflow-hidden font-semibold text-white shadow-sm ${big ? 'h-11 w-11 rounded-[14px] text-sm' : 'h-8 w-8 rounded-[10px] text-xs'}`}
      style={{ background: accent }} aria-hidden="true">
      {st.page.avatar_key ? <AgentPicture agentId={st.page.avatar_key} name={title} size={big ? 'md' : 'sm'} /> : initials(title)}
    </span>
  )
  const statusPill = (
    <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-zinc-800/80 px-2 py-0.5 text-[11px] font-medium text-zinc-300" title={statusHint}>
      <span className={`h-1.5 w-1.5 rounded-full ${status.dot} ${st.page.status === 'open' ? 'animate-pulse' : ''}`} />
      {status.text}
    </span>
  )
  const openSwitch = (
    <Switch on={!pub.paused && !held} busy={busy === 'pause' || held} label="Open to visitors"
      onChange={(on) => void apply({ paused: !on }, 'pause')} />
  )
  const go = open
  // Pages that show what visitors do get a Refresh button; Page and Settings
  // are forms, fresh each time they open.
  const live = section !== 'page' && section !== 'settings'
  const updated = fresh ? fresh.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : ''

  return (
    <div className="flex h-full min-h-0 w-full">
      {/* The sidebar: the agent, its link, the live switch, the sections. */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-zinc-800 bg-zinc-950 md:flex">
        <div className="border-b border-zinc-800 p-4">
          <div className="flex items-center gap-3">
            {picture(true)}
            <div className="min-w-0">
              <div className="truncate text-[15px] font-semibold text-zinc-100">{title}</div>
              <div className="mt-0.5">{statusPill}</div>
            </div>
          </div>
          <div className="mt-3 flex min-w-0 items-center gap-0.5 rounded-lg border border-zinc-800 bg-zinc-900/60 py-0.5 pl-2.5 pr-0.5">
            <a href={url} target="_blank" rel="noreferrer" title={url}
              className="min-w-0 flex-1 truncate font-mono text-[11px] text-zinc-400 hover:text-violet-600 hover:underline dark:hover:text-violet-300">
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
          <label className="mt-3 flex items-center justify-between gap-2.5 rounded-xl border border-zinc-800 bg-zinc-900/60 py-1.5 pl-3 pr-2">
            <span className="text-xs">
              <span className="block font-medium text-zinc-200">{held ? 'Paused by the deck' : pub.paused ? 'Paused' : 'Open to visitors'}</span>
              <span className="block text-[11px] text-zinc-500">{pub.paused || held ? 'Nobody can chat' : pub.auto_codes.on ? 'Anyone with the link' : 'With a code'}</span>
            </span>
            {openSwitch}
          </label>
        </div>
        <nav aria-label="Public page" className="flex-1 space-y-0.5 overflow-y-auto p-2">
          {SECTIONS.map((s) => {
            const on = section === s.value
            return (
              <button key={s.value} type="button" onClick={() => go(s.value)} aria-current={on ? 'page' : undefined}
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-sm font-medium transition-colors ${on
                  ? 'bg-zinc-800/80 text-zinc-100' : 'text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100'}`}>
                <s.icon className={`h-4 w-4 ${on ? 'text-violet-600 dark:text-violet-400' : 'text-zinc-500'}`} />
                <span className="flex-1">{s.label}</span>
                {count(s.value) > 0 && <span className="rounded-full bg-zinc-800 px-1.5 text-[11px] tabular-nums text-zinc-400">{count(s.value)}</span>}
                {s.value === 'page' && dirty && <span className="h-1.5 w-1.5 rounded-full bg-amber-500" title="Unsaved changes" />}
              </button>
            )
          })}
        </nav>
        <p className="border-t border-zinc-800 px-4 py-3 text-[11px] leading-relaxed text-zinc-500">
          Visitors are told on the page that you can see their conversations.
        </p>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col bg-zinc-900">
        <header className="flex items-center gap-3 border-b border-zinc-800 px-4 py-3 sm:px-6">
          <span className="md:hidden">{picture(false)}</span>
          <div className="min-w-0 flex-1">
            <div className="flex min-w-0 items-center gap-2">
              <h2 className="truncate text-base font-semibold text-zinc-100">
                <span className="md:hidden">{title}</span><span className="hidden md:inline">{here.label}</span>
              </h2>
              <span className="md:hidden">{statusPill}</span>
            </div>
            <p className="hidden truncate text-xs text-zinc-500 md:block">{here.hint}</p>
          </div>
          <span className="md:hidden">{openSwitch}</span>
          {live && (
            <button type="button" onClick={() => void refresh()} disabled={refreshing} aria-label="Refresh"
              title={updated ? `Updated at ${updated}` : 'Refresh'} data-testid="refresh"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-zinc-800 p-1.5 text-xs font-medium text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-70 sm:px-2.5">
              <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">Refresh</span>
            </button>
          )}
          {onClose && (
            <button type="button" onClick={onClose} aria-label="Close" title="Close"
              className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
              <X className="h-4 w-4" />
            </button>
          )}
        </header>
        {/* Narrow screens: the sections as a row of tabs, the link under them. */}
        <nav aria-label="Public page" className="flex gap-1 overflow-x-auto border-b border-zinc-800 px-3 py-2 md:hidden">
          {SECTIONS.map((s) => {
            const on = section === s.value
            return (
              <button key={s.value} type="button" onClick={() => go(s.value)} aria-current={on ? 'page' : undefined}
                className={`flex shrink-0 items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium ${on
                  ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-200'}`}>
                <s.icon className="h-3.5 w-3.5" />{s.label}
                {count(s.value) > 0 && <span className="tabular-nums text-zinc-500">{count(s.value)}</span>}
              </button>
            )
          })}
          <span className="mx-1 w-px shrink-0 bg-zinc-800" aria-hidden="true" />
          <CopyButton text={url} compact label="Copy the page’s link" />
          <button type="button" onClick={() => setQr(true)} aria-label="QR code" title="QR code"
            className="shrink-0 rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <QrCode className="h-3.5 w-3.5" />
          </button>
          <a href={url} target="_blank" rel="noreferrer" aria-label="Open the page" title="Open the page"
            className="shrink-0 rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </nav>

        {section === 'conversations' || section === 'chat' ? (
          <main className="flex min-h-0 flex-1 flex-col">
            {banner && <div className="px-4 pt-4">{banner}</div>}
            <div className="min-h-0 flex-1">
              {section === 'conversations' ? (
                <ConversationsView st={st} agent={{ name: title, picture: picture(false) }} tick={tick} code={convCode} openId={convOpen}
                  onCode={setConvCode} onOpen={setConvOpen} />
              ) : (
                <OwnerChatView st={st} agent={{ name: title, picture: picture(false) }} tick={tick}
                  onConversations={visitorConversations} onOpen={openConversation} />
              )}
            </div>
          </main>
        ) : (
          <main key={section} className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
            {banner}
            {section === 'overview' && (
              <OverviewView agentRef={st.agent_ref} tick={tick} onOpen={openConversation} onVisitor={visitorConversations} />
            )}
            {section === 'visitors' && (
              <div className="mx-auto max-w-5xl">
                <CodesView st={st} reload={reload} onError={setError} onConversations={visitorConversations} />
              </div>
            )}
            {section === 'apps' && <AppsView agentRef={st.agent_ref} tick={tick} audience="visitors" />}
            {section === 'page' && draft && preview && (
              <div className="mx-auto grid max-w-6xl gap-8 lg:grid-cols-[minmax(0,1fr)_auto]">
                <div className="min-w-0">
                  <LookEditor draft={draft} info={st.page} agentName={st.name}
                    onPart={(part) => setScreen(part === 'chat' ? 'chat' : 'gate')}
                    onChange={(patch) => setDraft((d) => (d ? { ...d, ...patch } : d))} />
                  <div className="sticky -bottom-4 z-10 -mb-4 mt-6 flex items-center justify-end gap-2 border-t border-zinc-800 bg-zinc-900 py-3 sm:-bottom-6 sm:-mb-6">
                    {dirty && <span className="mr-auto text-xs text-zinc-500">Unsaved changes</span>}
                    <Button variant="ghost" disabled={!dirty} onClick={() => setDraft(saved)}>Discard</Button>
                    <Button variant="primary" busy={busy === 'look'} disabled={!dirty}
                      onClick={() => draft && void apply({ settings: settingsOf(draft) }, 'look')}>Save</Button>
                  </div>
                </div>
                <div className="lg:sticky lg:top-0 lg:self-start">
                  <PagePreview page={preview} screen={screen} onScreen={setScreen} />
                </div>
              </div>
            )}
            {/* The form starts again from what is saved whenever that changes. */}
            {section === 'settings' && (
              <SettingsView st={st} busy={busy} apply={apply}
                key={JSON.stringify([pub.slug, pub.auto_codes, pub.listed, pub.daily_message_cap, pub.daily_token_cap, pub.line_limit, pub.connections])} />
            )}
          </main>
        )}
      </div>

      {qr && (
        <QrDialog text={url} title="The page’s QR code" filename={`${pub.slug}-page`}
          hint="Scanning it opens the page; the visitor types their code there. For one person, use the QR on their code instead: it has the code in it."
          onClose={() => setQr(false)} />
      )}
    </div>
  )
}
