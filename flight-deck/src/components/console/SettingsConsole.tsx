import { useEffect, useState } from 'react'
import { Settings2, ClipboardList, MessageSquare, Boxes, Save, Wrench, Archive, Globe } from 'lucide-react'
import { AgentFilesSigning } from '../layout/AgentBackupsDialog'
import { useAuthStore } from '../../stores/authStore'
import { useConsoleStore } from '../../stores/consoleStore'
import { BrandingAdmin } from '../admin/BrandingAdmin'
import { Switch } from '../admin/Switch'
import { IdleAgentsSetting, IDLE_AGENTS_HINT, IDLE_AGENTS_TITLE } from '../admin/IdleAgentsSetting'
import { IdlePauseSetting, IDLE_PAUSE_HINT, IDLE_PAUSE_TITLE } from '../admin/IdlePauseSetting'
import { DeckProfileDefaults } from '../profile/DeckProfileDefaults'
import { DeckCourseSettings } from '../course/DeckCourseSettings'
import { TrustedModelCard } from '../anonymize/TrustedModelCard'
import { NamePackCard } from '../anonymize/NamePackCard'
import { ApprovalsPolicyCard } from '../approvals/ApprovalsPolicyCard'
import { FirstMateDeckCard } from '../firstMate/FirstMateDeckCard'
import { BatDeckCard } from '../bat/BatDeckCard'
import {
  CUSTOM_TOOLS_HINT, CUSTOM_TOOLS_TITLE, EVERYBODY_APPROVAL_HINT, EVERYBODY_APPROVAL_TITLE, SANDBOX_HINT, SANDBOX_TITLE, sandboxLine,
} from '../admin/customTools'
import { useCustomToolsStore } from '../../stores/customToolsStore'
import {
  CONFIG_DEFAULTS, fetchConfig, saveConfig, waitlistName, type CreatorsMode, type KioskMode, type SystemConfig,
} from '../admin/deckConfig'
import { Page, PageHeader, Card, SettingRow, Segmented, Notice, Button, inputCls } from './parts'
import { fmtNumber } from './format'

// Settings: how the deck looks and who gets in — branding, sign-up and the
// waitlist, kiosk mode, how agents run, First Mate, and what every agent knows
// about the company. The same system config as Admin → Settings.

const KIOSK_HINT: Record<KioskMode, string> = {
  off: 'Everyone gets the normal layout.',
  all: 'Every non-admin is locked to the simple chat.',
  selected: 'Only the users marked on the Users page are locked.',
}

const CREATORS_HINT: Record<CreatorsMode, string> = {
  off: 'Only admins make agents public.',
  all: 'Everyone on the deck can make public agents, up to their plan\'s public pages.',
  selected: 'Only the people marked as creators on the Users page (or when you approve them from the waitlist).',
}

// The deck breaker (usage_quota): every non-admin creator's visitors together, a day.
const BREAKER_MAX = 1_000_000_000_000

// How long public pages keep visitors' conversations (visitor_retention.CHOICES).
const RETENTION_CHOICES = [0, 30, 90, 365]
const retentionLabel = (d: number) => (!d ? 'Never' : d === 365 ? '1 year' : `${d} days`)
const TERMS_MAX = 20_000

function TermsRow({ config, value, onChange, busy, onSave }: {
  config: SystemConfig; value: string; onChange: (v: string) => void; busy: boolean
  onSave: (text: string) => void
}) {
  const stored = config.creators_terms || ''
  const changed = value.trim() !== stored.trim()
  return (
    <div className="py-4 last:pb-0" data-testid="creators-terms">
      <div className="text-sm font-medium text-zinc-200">Terms for creators</div>
      <div className="mt-0.5 text-xs text-zinc-500">
        Creators who aren’t admins read and accept them before their first page goes public. Saving changed terms makes a new version: each creator accepts it before they next make a page public. Pages already public stay up.
      </div>
      <textarea value={value} onChange={(e) => onChange(e.target.value)} rows={10} maxLength={TERMS_MAX} aria-label="Terms for creators"
        className={`${inputCls} mt-3 min-h-[12rem] resize-y font-sans text-[13px] leading-relaxed`} />
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <span className="mr-auto text-xs text-zinc-500">
          Version {config.creators_terms_version || 1}
          {config.creators_terms_custom ? (config.creators_terms_at ? `, saved ${new Date(config.creators_terms_at).toLocaleDateString()}` : '') : ' · the deck’s default'}
          {value.length > TERMS_MAX * 0.9 ? ` · ${value.length.toLocaleString()} of ${TERMS_MAX.toLocaleString()} characters` : ''}
        </span>
        {config.creators_terms_custom && (
          <Button variant="ghost" disabled={busy} onClick={() => {
            if (window.confirm('Go back to the deck’s default terms? It’s a new version: creators accept it before they next publish.')) onSave('')
          }}>Use the default</Button>
        )}
        <Button icon={Save} busy={busy} disabled={!changed || !value.trim()} onClick={() => {
          if (window.confirm('Save the new terms? Every creator accepts them before they next make a page public.')) onSave(value)
        }}>Save as a new version</Button>
      </div>
    </div>
  )
}

function BreakerRow({ config, value, onChange, busy, onSave }: {
  config: SystemConfig; value: string; onChange: (v: string) => void; busy: boolean
  onSave: (n: number) => void
}) {
  const n = value.trim() === '' ? 0 : Number(value)
  const bad = !Number.isInteger(n) || n < 0 || n > BREAKER_MAX
  const limit = config.creators_visitor_tokens_per_day || 0
  const today = config.creators_visitor_tokens_today || 0
  const tripped = limit > 0 && today >= limit
  return (
    <div className="py-4 last:pb-0" data-testid="creators-breaker">
      <div className="text-sm font-medium text-zinc-200">Creators’ visitors, AI tokens a day</div>
      <div className="mt-0.5 text-xs text-zinc-500">
        All creators’ visitors together, on the deck’s model. When they reach it, creators’ pages tell visitors they’re busy until midnight UTC and you get a Needs-you item. Your own pages and creators on their own keys keep going. Each creator also has their plan’s visitor allowance (Usage &amp; limits). Empty or 0: no deck limit.
      </div>
      <form className="mt-3 flex items-center gap-2" onSubmit={(e) => { e.preventDefault(); if (!bad) onSave(n) }}>
        <input value={value} onChange={(e) => onChange(e.target.value.replace(/[^0-9]/g, '').slice(0, 13))} inputMode="numeric"
          placeholder="No limit" aria-label="Creators’ visitors, AI tokens a day" className={inputCls} />
        <Button type="submit" icon={Save} busy={busy} disabled={bad || n === limit}>Save</Button>
      </form>
      <p className={`mt-2 text-xs ${tripped ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
        Today: {fmtNumber(today)}{limit ? ` of ${fmtNumber(limit)}` : ''} tokens{tripped ? ' — creators’ pages are busy until midnight UTC' : ''}
      </p>
    </div>
  )
}

export function SettingsConsole() {
  const go = useConsoleStore((s) => s.go)
  const signUpMode = useAuthStore((s) => s.signUp.mode)
  // No sign-in (the desktop app): nobody signs up and nobody is locked.
  const accounts = useAuthStore((s) => s.authEnabled !== false)
  const [config, setConfig] = useState<SystemConfig>({ ...CONFIG_DEFAULTS })
  const [loaded, setLoaded] = useState(false)
  const [cohort, setCohort] = useState('')
  const [reserved, setReserved] = useState('')
  const [breaker, setBreaker] = useState('')
  const [terms, setTerms] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  // What this host offers custom tools (the sandbox), from their status.
  const toolStatus = useCustomToolsStore((s) => s.status)
  const refreshToolStatus = useCustomToolsStore((s) => s.refreshStatus)
  useEffect(() => { refreshToolStatus() }, [refreshToolStatus])

  useEffect(() => {
    fetchConfig()
      .then((c) => {
        setConfig(c); setCohort(c.waitlist_cohort); setReserved(c.creators_reserved)
        setBreaker(c.creators_visitor_tokens_per_day ? String(c.creators_visitor_tokens_per_day) : '')
        setTerms(c.creators_terms || '')
      })
      .catch(() => setError("Couldn't load the deck's settings"))
      .finally(() => setLoaded(true))
  }, [])

  // Save one change; what the app shows elsewhere follows it.
  const save = async (key: string, patch: Partial<SystemConfig>) => {
    setBusy(key); setError('')
    try {
      const next = await saveConfig(patch)
      setConfig(next)
      const auth = useAuthStore.getState()
      if ('docker_spawn_enabled' in patch) auth.setDockerSpawnEnabled(next.docker_spawn_enabled)
      if ('kiosk_mode' in patch) auth.setSimpleChatOnly(next.kiosk_mode === 'all')
      if ('waitlist_enabled' in patch || 'waitlist_cohort' in patch) {
        const mode = auth.signUp.mode === 'register' ? 'register' : next.waitlist_enabled ? 'waitlist' : 'closed'
        auth.setSignUp({ mode, cohort: waitlistName(next) })
      }
      return next
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save')
      return null
    } finally {
      setBusy('')
    }
  }

  return (
    <Page>
      <PageHeader
        icon={Settings2}
        title="Settings"
        description={accounts
          ? 'How the deck looks and who gets in: its name and logo, sign-up and the waitlist, kiosk mode, and what every agent knows about your company.'
          : 'How the deck looks, how agents run, and what every agent knows about your company.'}
      />

      {error && <Notice tone="red">{error}</Notice>}

      {loaded && (
        <BrandingAdmin
          name={config.instance_name}
          description={config.instance_description}
          poweredBy={config.show_powered_by}
          onSave={async (patch) => {
            const next = await saveConfig(patch)
            setConfig(next)
            const { signUp, setSignUp } = useAuthStore.getState()
            setSignUp({ ...signUp, cohort: waitlistName(next) })
            return next
          }}
        />
      )}

      {accounts && <Card
        icon={ClipboardList}
        title="Sign-up"
        hint={signUpMode === 'register'
          ? 'Self-registration is open on this deck (FD_REGISTRATION_OPEN): anyone can create an account, so there is no waitlist.'
          : 'Registration is closed. People apply on the waitlist, or you add and invite them on the Users page.'}
        bodyClassName="divide-y divide-zinc-800/80 px-5 py-4"
      >
        <SettingRow
          title="Take waitlist applications"
          hint={signUpMode === 'register'
            ? 'Not used while self-registration is open: people create their own accounts instead.'
            : <>The sign-up page takes applications: name, email, a password and who recommended them. You approve them on{' '}
              <button onClick={() => go('users', { usersTab: 'waitlist' })} className="text-violet-600 underline underline-offset-2 hover:no-underline dark:text-violet-400">Users → Waitlist</button>.
              Off: the sign-in page says an administrator creates accounts.</>}
        >
          <Switch
            on={config.waitlist_enabled && signUpMode !== 'register'}
            disabled={busy === 'waitlist' || signUpMode === 'register'}
            label="Take waitlist applications"
            onToggle={() => save('waitlist', { waitlist_enabled: !config.waitlist_enabled })}
          />
        </SettingRow>
        <div className="py-4 last:pb-0">
          <div className="text-sm font-medium text-zinc-200">Waitlist name</div>
          <div className="mt-0.5 text-xs text-zinc-500">
            Shown on the sign-up page and saved with each application. Blank uses the deck's name ({config.instance_name}).
          </div>
          <form
            className="mt-3 flex gap-2"
            onSubmit={async (e) => {
              e.preventDefault()
              const next = await save('cohort', { waitlist_cohort: cohort })
              if (next) setCohort(next.waitlist_cohort)
            }}
          >
            <input value={cohort} onChange={(e) => setCohort(e.target.value)} maxLength={60} placeholder={config.instance_name} className={inputCls} />
            <Button type="submit" icon={Save} busy={busy === 'cohort'} disabled={cohort.trim() === config.waitlist_cohort}>Save</Button>
          </form>
        </div>
      </Card>}

      {accounts && <Card
        icon={MessageSquare}
        title="Kiosk mode"
        hint="Locks people to the simple, chat-first layout: they chat, start an agent from an archetype, manage their own connections and profile, and sign out. Admins are never locked; a change reaches people already signed in within about 15 minutes."
        bodyClassName="divide-y divide-zinc-800/80 px-5 py-4"
      >
        <div className="pb-4">
          <Segmented
            value={config.kiosk_mode}
            label="Kiosk mode"
            onChange={(m) => { if (m !== config.kiosk_mode || config.kiosk_mode_from_env) save('kiosk', { kiosk_mode: m }) }}
            options={[
              { value: 'off', label: 'Off' },
              { value: 'all', label: 'Everyone' },
              { value: 'selected', label: 'Selected users' },
            ]}
          />
          <p className="mt-2 text-xs text-zinc-500">
            {KIOSK_HINT[config.kiosk_mode]}
            {config.kiosk_mode_from_env && ' Set by --simple-chat until you pick a mode here.'}
          </p>
        </div>
        <SettingRow
          title="New users start in kiosk mode"
          hint={'Marks accounts created from now on (added, invited, signed up or approved) — they count under "Selected users".'}
        >
          <Switch
            on={config.kiosk_new_users}
            disabled={busy === 'kiosk-new'}
            label="New users start in kiosk mode"
            onToggle={() => save('kiosk-new', { kiosk_new_users: !config.kiosk_new_users })}
          />
        </SettingRow>
      </Card>}

      {accounts && config.public_agents_on && <Card
        icon={Globe}
        title="Creators"
        hint="Who besides admins may make agents public. A creator's page names them and this deck, stays off the sign-in page, and can't use a visitor's Chrome or open windows outside its sandbox unless you trust them on the Users page."
        bodyClassName="divide-y divide-zinc-800/80 px-5 py-4"
      >
        <div className="pb-4">
          <Segmented
            value={config.creators_mode}
            label="Creators"
            onChange={(m) => { if (m !== config.creators_mode) save('creators', { creators_mode: m }) }}
            options={[
              { value: 'off', label: 'Admins only' },
              { value: 'all', label: 'Everyone' },
              { value: 'selected', label: 'Selected users' },
            ]}
          />
          <p className="mt-2 text-xs text-zinc-500">
            {CREATORS_HINT[config.creators_mode]} Creators who aren’t admins work in Studio: their own agents, pages and usage. Someone who stops being a creator keeps their pages, paused until they are one again.
          </p>
        </div>
        <SettingRow
          title="New users are creators"
          hint={'Marks accounts created from now on (added, invited, signed up or approved) — they count under "Selected users".'}
        >
          <Switch
            on={config.creators_new_users}
            disabled={busy === 'creators-new'}
            label="New users are creators"
            onToggle={() => save('creators-new', { creators_new_users: !config.creators_new_users })}
          />
        </SettingRow>
        <SettingRow
          title="Creators may open the full Captain"
          hint="Off, creators stay in Studio: their agents, their pages and a chat with each agent. On, Studio also has “Open full Captain”, the deck’s usual layout, with a way back."
        >
          <Switch
            on={config.creators_full_captain}
            disabled={busy === 'creators-captain'}
            label="Creators may open the full Captain"
            onToggle={() => save('creators-captain', { creators_full_captain: !config.creators_full_captain })}
          />
        </SettingRow>
        <div className="py-4 last:pb-0">
          <div className="text-sm font-medium text-zinc-200">Addresses kept for the deck</div>
          <div className="mt-0.5 text-xs text-zinc-500">
            A creator's page address can't use these words, nor admin, official, support, login, captain and similar, nor the deck's name. Comma separated; admins' pages aren't held to them.
          </div>
          <form
            className="mt-3 flex gap-2"
            onSubmit={async (e) => {
              e.preventDefault()
              const next = await save('reserved', { creators_reserved: reserved })
              if (next) setReserved(next.creators_reserved)
            }}
          >
            <input value={reserved} onChange={(e) => setReserved(e.target.value)} maxLength={4000} placeholder="acme, acme-bank" className={inputCls} />
            <Button type="submit" icon={Save} busy={busy === 'reserved'} disabled={reserved.trim() === config.creators_reserved}>Save</Button>
          </form>
        </div>
        <BreakerRow config={config} value={breaker} onChange={setBreaker} busy={busy === 'breaker'}
          onSave={async (n) => {
            const next = await save('breaker', { creators_visitor_tokens_per_day: n })
            if (next) setBreaker(next.creators_visitor_tokens_per_day ? String(next.creators_visitor_tokens_per_day) : '')
          }} />
        <div className="py-4 last:pb-0" data-testid="creators-retention">
          <div className="text-sm font-medium text-zinc-200">Delete visitors’ conversations after</div>
          <div className="mt-0.5 text-xs text-zinc-500">
            On every public page, yours too. Creators may choose a shorter time in Studio. Only conversations go this way; visitors can delete all their data themselves from their menu.
          </div>
          <div role="radiogroup" aria-label="Delete visitors’ conversations after" className="mt-3 flex flex-wrap gap-1.5">
            {RETENTION_CHOICES.map((d) => {
              const on = d === (config.creators_retention_days || 0)
              return (
                <button key={d} type="button" role="radio" aria-checked={on} disabled={busy === 'retention'}
                  onClick={() => { if (!on) void save('retention', { creators_retention_days: d }) }}
                  className={`rounded-lg border px-3 py-1.5 text-sm font-medium transition-colors disabled:opacity-60 ${
                    on ? 'border-violet-500/50 bg-violet-500/15 text-violet-700 dark:text-violet-200'
                      : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200'}`}>
                  {retentionLabel(d)}
                </button>
              )
            })}
          </div>
        </div>
        <TermsRow config={config} value={terms} onChange={setTerms} busy={busy === 'terms'}
          onSave={async (text) => {
            const next = await save('terms', { creators_terms: text })
            if (next) setTerms(next.creators_terms || '')
          }} />
      </Card>}

      <Card icon={Boxes} title="Agents" bodyClassName="divide-y divide-zinc-800/80 px-5 py-4">
        <SettingRow
          title="Docker containers"
          hint="Let people start agents as Docker containers. Off: agents run as processes on this machine only."
        >
          <Switch
            on={config.docker_spawn_enabled}
            disabled={busy === 'docker'}
            label="Docker containers"
            onToggle={() => save('docker', { docker_spawn_enabled: !config.docker_spawn_enabled })}
          />
        </SettingRow>
        <SettingRow title={IDLE_AGENTS_TITLE} hint={IDLE_AGENTS_HINT}>
          <IdleAgentsSetting
            minutes={config.agent_idle_stop_minutes}
            busy={busy === 'idle'}
            onSave={(m) => save('idle', { agent_idle_stop_minutes: m })}
          />
        </SettingRow>
        {accounts && <SettingRow title={IDLE_PAUSE_TITLE} hint={IDLE_PAUSE_HINT}>
          <IdlePauseSetting
            days={config.scheduled_idle_pause_days}
            busy={busy === 'idle-pause'}
            onSave={(d) => save('idle-pause', { scheduled_idle_pause_days: d })}
          />
        </SettingRow>}
      </Card>

      <ApprovalsPolicyCard />

      <Card icon={Wrench} title={CUSTOM_TOOLS_TITLE} hint={sandboxLine(toolStatus?.sandbox)} bodyClassName="divide-y divide-zinc-800/80 px-5 py-4">
        <SettingRow title="On for this deck" hint={CUSTOM_TOOLS_HINT}>
          <Switch
            on={config.external_tools_enabled}
            disabled={busy === 'xtools'}
            label={CUSTOM_TOOLS_TITLE}
            onToggle={() => save('xtools', { external_tools_enabled: !config.external_tools_enabled })}
          />
        </SettingRow>
        {accounts && <SettingRow title={EVERYBODY_APPROVAL_TITLE} hint={EVERYBODY_APPROVAL_HINT}>
          <Switch
            on={config.external_tools_everybody_approval}
            disabled={busy === 'xtools-approval'}
            label={EVERYBODY_APPROVAL_TITLE}
            onToggle={() => save('xtools-approval', { external_tools_everybody_approval: !config.external_tools_everybody_approval })}
          />
        </SettingRow>}
        <SettingRow title={SANDBOX_TITLE} hint={SANDBOX_HINT}>
          <Switch
            on={config.external_tools_require_sandbox}
            disabled={busy === 'xtools-sandbox'}
            label={SANDBOX_TITLE}
            onToggle={() => save('xtools-sandbox', { external_tools_require_sandbox: !config.external_tools_require_sandbox })}
          />
        </SettingRow>
      </Card>

      {/* First Mate: the same switches as "This deck" on its page — loads on its own. */}
      <FirstMateDeckCard />

      {/* Bat: steps at the same time, a worker turn's ceiling, the quiet that ends a step. */}
      <BatDeckCard />

      <TrustedModelCard />

      <NamePackCard />

      <Card icon={Archive} title="Agent files"
        hint="Agents exported from this deck are signed. Choose which other decks' files people here may import.">
        <AgentFilesSigning />
      </Card>

      {/* What every user's agents know about the company — loads on its own. */}
      <DeckProfileDefaults />

      {/* Course: the horizons each level uses and the limits. */}
      <DeckCourseSettings />
    </Page>
  )
}
