// ── The deck's public agents, as its sign-in page shows them: anyone can open
// one without an account (its own page at /a/<address>). Flight Deck lists
// those whose owner left "Show on the sign-in page" on and that can chat now
// (GET /fd/public/agents, public_agent_routes.listed_agents): only what each
// page shows anyone anyway.

export interface ListedAgent {
  slug: string
  path: string
  title: string
  tagline: string
  accent: string
  status: 'open' | 'asleep'
  /** New visitors get a code of their own: they start at once. */
  auto: boolean
  /** The page's welcome as one short plain line ('' when it has none). */
  greeting: string
  /** Up to three first questions the owner suggests. */
  starters: string[]
  /** The picture its owner gave it: an emoji, or an image's public URL
   *  (absent or null: its initials). */
  picture?: { emoji: string } | { image: string } | null
}

const HEX = /^#[0-9a-f]{6}$/i
const FALLBACK_ACCENT = '#7c5cff'

export function accentOf(a: ListedAgent): string {
  return HEX.test(a.accent) ? a.accent : FALLBACK_ACCENT
}

/** White on the colour when it reads well, else near-black (a yellow). */
export function inkOn(hex: string): string {
  const ch = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  })
  const lum = 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
  return 1.05 / (lum + 0.05) >= 3 ? '#ffffff' : '#111114'
}

/** The agent's page with a question waiting in its message box. */
export function askLink(a: ListedAgent, question: string): string {
  return `${a.path}#ask=${encodeURIComponent(question)}`
}

/** The picture: an emoji, or an image on the deck's own public pages. */
function pictureOf(raw: unknown): ListedAgent['picture'] {
  if (!raw || typeof raw !== 'object') return null
  const p = raw as { emoji?: unknown; image?: unknown }
  if (typeof p.emoji === 'string' && p.emoji.trim()) return { emoji: p.emoji.trim().slice(0, 16) }
  if (typeof p.image === 'string' && p.image.startsWith('/fd/public/a/')) return { image: p.image }
  return null
}

function clean(raw: unknown): ListedAgent | null {
  if (!raw || typeof raw !== 'object') return null
  const a = raw as Record<string, unknown>
  if (typeof a.path !== 'string' || !a.path.startsWith('/a/') || typeof a.title !== 'string') return null
  return {
    slug: String(a.slug || ''),
    path: a.path,
    title: a.title,
    tagline: typeof a.tagline === 'string' ? a.tagline : '',
    accent: typeof a.accent === 'string' ? a.accent : '',
    status: a.status === 'open' ? 'open' : 'asleep',
    auto: a.auto === true,
    greeting: typeof a.greeting === 'string' ? a.greeting : '',
    starters: Array.isArray(a.starters) ? a.starters.filter((s): s is string => typeof s === 'string' && !!s.trim()).slice(0, 3) : [],
    picture: pictureOf(a.picture),
  }
}

/** The listed agents; [] when there are none, public agents are off, or Flight Deck didn't answer in time. */
export async function fetchListed(timeoutMs = 2500): Promise<ListedAgent[]> {
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(), timeoutMs)
  try {
    const r = await fetch('/fd/public/agents', { credentials: 'same-origin', cache: 'no-store', signal: ctl.signal })
    if (!r.ok) return []
    const body = (await r.json()) as { agents?: unknown }
    return Array.isArray(body.agents) ? body.agents.map(clean).filter((a): a is ListedAgent => a !== null) : []
  } catch {
    return []
  } finally {
    clearTimeout(timer)
  }
}
