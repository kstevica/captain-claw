import { useAuthStore } from '../../stores/authStore'
import { useUIStore } from '../../stores/uiStore'

// What the Admin and Users pages share: the deck's settings (kiosk lock,
// waitlist, branding — Admin → Settings), its plans (Admin → Plans), the way
// onto the Users page and the search its lists share.

export function adminHeaders(): Record<string, string> {
  const { token } = useAuthStore.getState()
  return {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  }
}

// Kiosk (simple-chat) lock for the deck: nobody, every non-admin, or the users
// marked on the Users page. Admins are never locked.
export type KioskMode = 'off' | 'all' | 'selected'

// Creators mode (creators.py): who besides admins may make agents public.
export type CreatorsMode = 'off' | 'all' | 'selected'

export interface SystemConfig {
  docker_spawn_enabled: boolean
  kiosk_mode: KioskMode
  kiosk_new_users: boolean
  creators_mode: CreatorsMode
  // New accounts (added, invited, signed up or approved) start as creators.
  creators_new_users: boolean
  // More page addresses kept for the deck, comma separated.
  creators_reserved: string
  // The deck breaker: AI tokens every non-admin creator's visitors may spend
  // together a day on the deck's keys (0 = off), and what they spent today
  // (read only, not stored).
  creators_visitor_tokens_per_day: number
  creators_visitor_tokens_today?: number
  // Creators who aren't admins work in Studio; on, they may also open the full Captain.
  creators_full_captain: boolean
  // Creators who aren't admins may let search engines find their pages (admins always may).
  creators_search: boolean
  // Deck-wide caps on creators who aren't admins, all of them together
  // (creator_caps.py; 0 = no cap): their own AI tokens a day, their agents'
  // training tokens a day and their agents on the deck. Today's counts are read
  // only (the agents only while there's a cap).
  creators_own_tokens_per_day: number
  creators_training_tokens_per_day: number
  creators_max_agents: number
  creators_own_tokens_today?: number
  creators_training_tokens_today?: number
  creators_agents_now?: number
  // Visitors' conversations on every public page go after this many days
  // (30, 90, 365; 0 = never). Creators may choose a shorter time in Studio.
  creators_retention_days: number
  // The deck's terms for creators (stored apart; changed text is a new version):
  // the text (blank saves the default again), and, read only, its version,
  // whether an admin wrote it and when.
  creators_terms?: string
  creators_terms_version?: number
  creators_terms_custom?: boolean
  creators_terms_at?: string
  // The deck runs public agents (FD_PUBLIC_AGENTS); not stored, read only.
  public_agents_on?: boolean
  // The mode is the `--simple-chat` default — no admin has picked one yet.
  kiosk_mode_from_env?: boolean
  // Sign-up (signup.py): anyone may make an account. Read only: whether
  // FD_REGISTRATION_OPEN still decides (no admin has chosen) and whether
  // FD_REGISTRATION_DISABLED keeps it closed whatever this says.
  registration_open: boolean
  registration_open_from_env?: boolean
  registration_forced_closed?: boolean
  // The most accounts people may make themselves in a UTC day (0 = no cap),
  // and how many today (read only; emails waiting to be confirmed count).
  signup_daily_cap: number
  signup_today?: number
  // Refuse well-known throwaway-mail services, and these domains (comma or
  // line separated, each with its subdomains).
  signup_block_disposable: boolean
  signup_blocked_domains: string
  // New accounts confirm their email first: a link sent from the Gmail or
  // Outlook of the admin who turned it on (read only: their name).
  signup_verify_email: boolean
  signup_verify_via: '' | 'google' | 'microsoft'
  signup_verify_sender_name?: string
  // While self-registration is closed, sign-up takes waitlist applications.
  waitlist_enabled: boolean
  // Blank: applicants join under the instance name (waitlistName).
  waitlist_cohort: string
  // Branding: the panels' title and the sign-in page (the logo: BrandingCard).
  instance_name: string
  instance_description: string
  // "Powered by Captain" (captain-claw.com · GitHub) in the sign-in page's footer.
  show_powered_by: boolean
  // A process agent idle this many minutes is put to sleep (0 = never).
  agent_idle_stop_minutes: number
  // The memory guard: an agent past this many MB is restarted (0 = automatic, -1 = off).
  agent_memory_limit_mb: number
  // Read only: what automatic comes to on this server; whether FD_AGENT_MEMORY_LIMIT_MB decides.
  agent_memory_auto_mb?: number
  agent_memory_from_env?: boolean
  // A person away this many days (no sign-in, no message to their agents) has
  // their scheduled tasks paused (0 = never; decks with accounts).
  scheduled_idle_pause_days: number
  // Custom tools (customTools.ts): on for this deck, and whether a tool shared
  // with everybody waits for an admin.
  external_tools_enabled: boolean
  external_tools_everybody_approval: boolean
  // Only run custom tools inside the OS sandbox (Linux, Landlock).
  external_tools_require_sandbox: boolean
  // The model relay (llm_relay.py): one LiteLLM for the deck's agents.
  llm_relay_enabled: boolean
  // Read only: the relay as it runs now; whether FD_LLM_RELAY decides for the
  // deck, and which way; why it can't run here ('' when it can).
  llm_relay_status?: ModelRelayStatus
  llm_relay_from_env?: boolean
  llm_relay_env_on?: boolean | null
  llm_relay_unavailable?: string
}

export interface ModelRelayStatus {
  running: boolean
  pid?: number | null
  port?: number | null
  error?: string | null
}

export const CONFIG_DEFAULTS: SystemConfig = {
  docker_spawn_enabled: true, kiosk_mode: 'off', kiosk_new_users: false,
  creators_mode: 'off', creators_new_users: false, creators_reserved: '', creators_visitor_tokens_per_day: 0,
  creators_full_captain: false, creators_search: false, creators_retention_days: 0,
  creators_own_tokens_per_day: 0, creators_training_tokens_per_day: 0, creators_max_agents: 0,
  registration_open: false, signup_daily_cap: 100, signup_block_disposable: true, signup_blocked_domains: '',
  signup_verify_email: false, signup_verify_via: '',
  waitlist_enabled: true, waitlist_cohort: '',
  instance_name: 'Captain', instance_description: 'Agent Management Console',
  show_powered_by: true, agent_idle_stop_minutes: 0, agent_memory_limit_mb: 0, scheduled_idle_pause_days: 7,
  external_tools_enabled: false, external_tools_everybody_approval: true, external_tools_require_sandbox: false,
  llm_relay_enabled: false,
}

// What applicants join: the waitlist name an admin set, else the instance name.
export function waitlistName(cfg: SystemConfig): string {
  return cfg.waitlist_cohort || cfg.instance_name || 'Captain'
}

export function kioskModeNote(mode: KioskMode): string | null {
  if (mode === 'all') return 'Kiosk mode is on for everyone (Admin console → Settings → Kiosk mode), so this user is locked either way.'
  if (mode === 'off') return 'Kiosk mode is off (Admin console → Settings → Kiosk mode); this takes effect under "Selected users".'
  return null
}

// Creators: who may make public agents besides admins (creators.py).
export function creatorsOffered(cfg: SystemConfig): boolean {
  return cfg.public_agents_on === true && cfg.creators_mode !== 'off'
}

export function creatorsModeNote(mode: CreatorsMode): string | null {
  if (mode === 'all') return 'Creators mode is on for everyone (Settings → Creators), so they can publish either way.'
  if (mode === 'off') return 'Creators mode is off (Settings → Creators): only admins publish until you pick a mode.'
  return null
}

// The waitlist's "Make them a creator" box starts ticked while only marked
// people publish, or when new accounts are creators anyway.
export function approveAsCreator(cfg: SystemConfig): boolean {
  return cfg.creators_mode === 'selected' || cfg.creators_new_users
}

function metaFlag(metadata: string | undefined, key: string): boolean {
  try { return JSON.parse(metadata || '{}')[key] === true } catch { return false }
}

export const userCreatorFlag = (metadata?: string) => metaFlag(metadata, 'creator')
export const userTrustedFlag = (metadata?: string) => metaFlag(metadata, 'creator_trusted')

/** An admin suspended them as a creator (creators.py SUSPENDED): their public
 *  pages are paused and they can't publish, whatever the creators mode says. */
export interface CreatorSuspension { reason: string; at: string; by: string }

export function userSuspension(metadata?: string): CreatorSuspension | null {
  try {
    const s = JSON.parse(metadata || '{}').creator_suspended
    return s && typeof s === 'object'
      ? { reason: String(s.reason || ''), at: String(s.at || ''), by: String(s.by || '') }
      : null
  } catch { return null }
}

export function creatorEffective(role: string, flag: boolean, mode: CreatorsMode): boolean {
  return role === 'admin' || mode === 'all' || (mode === 'selected' && flag)
}

export async function fetchConfig(): Promise<SystemConfig> {
  const res = await fetch('/fd/admin/config', {
    headers: adminHeaders(), credentials: 'include',
  })
  if (!res.ok) return { ...CONFIG_DEFAULTS }
  return { ...CONFIG_DEFAULTS, ...(await res.json()) }
}

export async function saveConfig(cfg: Partial<SystemConfig>): Promise<SystemConfig> {
  const res = await fetch('/fd/admin/config', {
    method: 'PUT', headers: adminHeaders(), credentials: 'include',
    body: JSON.stringify(cfg),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Failed to save config')
  }
  return { ...CONFIG_DEFAULTS, ...(await res.json()) }
}

export interface PlanLimits {
  max_agents: number
  max_storage_mb: number
  requests_per_minute: number
  spawns_per_hour: number
  messages_per_day: number  // 0 = unlimited
  tokens_per_day: number    // 0 = unlimited
  // Public pages a creator runs at once (creators.py; admins: no limit).
  max_public_agents?: number
  // Their visitors' replies at once, all their pages together (public_line.py;
  // admins: the line's per_owner). 0 = no limit of their own.
  replies_at_once?: number
  // What their visitors may spend a day, all their pages together (usage_quota's
  // visitor pot, apart from their own allowance; admins: no limit). 0 = unlimited.
  visitor_messages_per_day?: number
  visitor_tokens_per_day?: number
  // What teaching their agents may spend a day — exams, practice, reading their
  // documents, drafting lessons (usage_quota's training allowance, apart from
  // their own; admins: no limit). 0 = unlimited.
  training_tokens_per_day?: number
}

export async function fetchPlans(): Promise<Record<string, PlanLimits>> {
  const res = await fetch('/fd/admin/plans', {
    headers: adminHeaders(), credentials: 'include',
  })
  if (!res.ok) throw new Error('Failed to fetch plans')
  const data = await res.json()
  return data.plans
}

// ── The Users page ──

export type UsersTab = 'users' | 'invitations' | 'waitlist'

export const USERS_TAB_KEY = 'fd:users-tab'

// Open the Users page on a given tab (Admin → Settings links to the waitlist).
export function openUsersTab(tab: UsersTab) {
  try { sessionStorage.setItem(USERS_TAB_KEY, tab) } catch { /* storage blocked */ }
  useUIStore.getState().setView('users')
}

// Every word must appear somewhere in the item's text.
export function matchesQuery(query: string, ...fields: (string | null | undefined)[]): boolean {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (words.length === 0) return true
  const hay = fields.filter(Boolean).join(' ').toLowerCase()
  return words.every((w) => hay.includes(w))
}
