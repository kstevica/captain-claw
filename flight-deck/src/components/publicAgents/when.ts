// Dates on the Public side: a code's expiry (chosen as "in 30 days" or a
// date), and when a visitor was last seen.

export type ExpiryChoice = 'never' | '1' | '7' | '30' | '90' | 'date'

export const EXPIRY_CHOICES: { value: ExpiryChoice; label: string }[] = [
  { value: 'never', label: 'Never' },
  { value: '1', label: '1 day' },
  { value: '7', label: '7 days' },
  { value: '30', label: '30 days' },
  { value: '90', label: '90 days' },
  { value: 'date', label: 'On a date' },
]

/** The ISO expiry for a choice ('' for never). A date ends at its local midnight. */
export function expiryIso(choice: ExpiryChoice, date: string): string {
  if (choice === 'never') return ''
  if (choice === 'date') {
    if (!date) return ''
    const d = new Date(`${date}T23:59:00`)
    return Number.isNaN(d.getTime()) ? '' : d.toISOString()
  }
  return new Date(Date.now() + Number(choice) * 86_400_000).toISOString()
}

/** yyyy-mm-dd (local) for a date input. */
export function dateValue(iso: string): string {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`
}

export function tomorrowValue(): string {
  return dateValue(new Date(Date.now() + 86_400_000).toISOString())
}

export function shortDate(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const sameYear = d.getFullYear() === new Date().getFullYear()
  return d.toLocaleDateString(undefined, sameYear ? { day: 'numeric', month: 'short' } : { day: 'numeric', month: 'short', year: 'numeric' })
}

/** "2 h ago", "yesterday", "12 Mar". */
export function seen(iso: string): string {
  if (!iso) return ''
  const t = new Date(iso).getTime()
  if (Number.isNaN(t)) return ''
  const s = Math.max(0, Math.round((Date.now() - t) / 1000))
  if (s < 90) return 'just now'
  if (s < 3600) return `${Math.round(s / 60)} min ago`
  if (s < 86_400) return `${Math.round(s / 3600)} h ago`
  if (s < 172_800) return 'yesterday'
  if (s < 7 * 86_400) return `${Math.round(s / 86_400)} days ago`
  return shortDate(iso)
}

/** "5k", "1.2M" for token counts. */
export function compact(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n >= 10_000_000 ? 0 : 1).replace(/\.0$/, '')}M`
  if (n >= 1000) return `${(n / 1000).toFixed(n >= 10_000 ? 0 : 1).replace(/\.0$/, '')}k`
  return String(n)
}

/** The owner's time zone, for days and hours counted on the deck. */
export function zoneName(): string {
  try { return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC' } catch { return 'UTC' }
}
