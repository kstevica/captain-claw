// The pages this browser is signed in on, and when (only their addresses):
// a creator's page (/u/<handle>) reads them so a visitor who moves between
// one creator's agents stays one visitor, with one code. Their sessions stay
// in each page's own cookie; nothing here opens anything by itself.

const KEY = 'pub.visits'
const KEEP = 24

type Visits = Record<string, number>

function read(): Visits {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '{}') as unknown
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
    const out: Visits = {}
    for (const [slug, at] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof at === 'number' && Number.isFinite(at)) out[slug] = at
    }
    return out
  } catch {
    return {}
  }
}

function write(v: Visits): void {
  const kept = Object.entries(v).sort((a, b) => b[1] - a[1]).slice(0, KEEP)
  try { localStorage.setItem(KEY, JSON.stringify(Object.fromEntries(kept))) } catch { /* private mode */ }
}

/** Signed in on this page now. */
export function noteVisit(slug: string): void {
  if (!slug) return
  write({ ...read(), [slug]: Date.now() })
}

/** Not signed in on this page any more. */
export function forgetVisit(slug: string): void {
  const v = read()
  if (!(slug in v)) return
  delete v[slug]
  write(v)
}

/** Of these pages, the ones this browser was signed in on, most recent first. */
export function recentVisits(slugs: string[]): string[] {
  const v = read()
  return slugs.filter((s) => s in v).sort((a, b) => v[b] - v[a])
}
