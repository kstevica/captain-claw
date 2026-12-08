import { useEffect, useState } from 'react'
import { FileCheck2, Loader2, ShieldCheck } from 'lucide-react'
import { Button, Dialog, Field, Notice } from '../console/parts'
import { CreatorTermsDialog } from './CreatorTermsDialog'
import { getCreatorProfile, getCreatorTerms, setCreatorProfile, type CreatorTerms, type Retention } from '../../services/studio'

// ── Studio: visitors' data (creators mode C7, plan §5.8) ─────────────
//
// How long the creator's pages keep their visitors' conversations (never
// longer than the deck allows), what visitors can delete themselves, and the
// deck's terms they accepted.

function daysLabel(days: number): string {
  if (!days) return 'No limit'
  return days === 365 ? '1 year' : `${days} days`
}

function when(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'long', year: 'numeric' })
  } catch {
    return iso
  }
}

export function VisitorsDataDialog({ onClose }: { onClose: () => void }) {
  const [retention, setRetention] = useState<Retention | null>(null)
  const [terms, setTerms] = useState<CreatorTerms | null>(null)
  const [picked, setPicked] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)
  const [busy, setBusy] = useState(false)
  const [reading, setReading] = useState(false)

  useEffect(() => {
    getCreatorProfile().then((p) => setRetention(p.retention ?? null))
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
    getCreatorTerms().then(setTerms).catch(() => setTerms(null))
  }, [])

  const value = picked ?? retention?.days ?? 0
  const dirty = !!retention && value !== retention.days
  const save = async () => {
    setBusy(true); setError(''); setSaved(false)
    try {
      const p = await setCreatorProfile({ retention_days: value })
      setRetention(p.retention ?? null)
      setPicked(null)
      setSaved(true)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const top = retention?.deck_max || 0
  const footer = (
    <>
      <Button variant="ghost" onClick={onClose} disabled={busy}>{dirty ? 'Cancel' : 'Close'}</Button>
      {dirty && <Button variant="primary" busy={busy} onClick={() => void save()} data-testid="save-retention">Save</Button>}
    </>
  )
  return (
    <>
      <Dialog title="Visitors’ data" icon={ShieldCheck} onClose={onClose} footer={footer} keepOpen={busy}>
        {!retention && !error && (
          <div className="flex items-center gap-2 py-6 text-sm text-zinc-500"><Loader2 className="h-4 w-4 animate-spin" />Loading…</div>
        )}
        {error && <Notice tone="red">{error}</Notice>}
        {retention && (
          <div className="space-y-5" data-testid="visitors-data">
            <Field label="Delete visitors’ conversations after"
              hint={top
                ? `This deck deletes them after ${daysLabel(top).toLowerCase()} at most. You can choose a shorter time.`
                : 'Conversations older than this are deleted on all your public pages, a few times a day.'}>
              <div role="radiogroup" aria-label="Delete visitors’ conversations after" className="flex flex-wrap gap-1.5">
                {retention.choices.map((d) => {
                  const on = d === value
                  return (
                    <button key={d} type="button" role="radio" aria-checked={on} data-testid={`retention-${d}`}
                      onClick={() => { setPicked(d); setSaved(false) }}
                      className={`rounded-lg border px-3 py-1.5 text-sm font-medium transition-colors ${
                        on ? 'border-violet-500/50 bg-violet-500/15 text-violet-700 dark:text-violet-200'
                          : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200'}`}>
                      {d ? daysLabel(d) : top ? `${daysLabel(top)} (the deck’s)` : 'Never'}
                    </button>
                  )
                })}
              </div>
            </Field>
            {!!top && retention.days > top && !dirty && (
              <Notice tone="amber">You chose {daysLabel(retention.days).toLowerCase()}, longer than this deck allows, so {daysLabel(top).toLowerCase()} holds.</Notice>
            )}
            {saved && <Notice tone="emerald">Saved. Visitors’ conversations go after {daysLabel(retention.effective).toLowerCase()}.</Notice>}
            <div className="space-y-1.5 rounded-xl border border-zinc-800 bg-zinc-900/50 px-4 py-3 text-[13px] leading-relaxed text-zinc-400">
              <p>Only conversations are deleted this way. Visitors’ files, tables and memory notes stay until they or you delete them.</p>
              <p>Visitors can delete all their data at any time from their menu: their conversations, files, tables, memory notes and scheduled tasks, on every agent their code opens. You get a note when they do.</p>
            </div>
            {terms && (
              <div className="flex items-center gap-3 border-t border-zinc-800 pt-4">
                <FileCheck2 className="h-4 w-4 shrink-0 text-zinc-500" />
                <div className="min-w-0 flex-1 text-sm">
                  <div className="font-medium text-zinc-200">Terms for creators</div>
                  <div className="text-[12px] text-zinc-500" data-testid="terms-status">
                    {terms.needed
                      ? terms.accepted ? 'They changed: accept the new version before your next page goes public.'
                        : 'Accept them before your first page goes public.'
                      : terms.accepted ? `You accepted version ${terms.accepted.version} on ${when(terms.accepted.at)}.` : 'Admins set them.'}
                  </div>
                </div>
                <Button variant="secondary" onClick={() => setReading(true)}>Read</Button>
              </div>
            )}
          </div>
        )}
      </Dialog>
      {reading && (
        <CreatorTermsDialog onClose={() => { setReading(false); getCreatorTerms().then(setTerms).catch(() => undefined) }} />
      )}
    </>
  )
}
