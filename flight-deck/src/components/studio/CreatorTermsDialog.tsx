import { useCallback, useEffect, useState } from 'react'
import { FileCheck2, Loader2 } from 'lucide-react'
import { Button, Dialog, Notice } from '../console/parts'
import { acceptCreatorTerms, getCreatorTerms, TermsChanged, type CreatorTerms } from '../../services/studio'

// ── The deck's terms for creators (creators mode C7, plan §5.8) ──────
//
// A creator who isn't an admin accepts them before their first page goes
// public, and again after an admin changes them, before the next. Shown when
// publishing asks for them (onAccepted: publish once accepted), and from
// Studio's "Visitors' data" to read them again.

function when(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'long', year: 'numeric' })
  } catch {
    return iso
  }
}

export function CreatorTermsDialog({ onClose, onAccepted }: {
  onClose: () => void
  /** Publishing waits for them: called once they accept (the dialog closes first). */
  onAccepted?: () => void
}) {
  const [terms, setTerms] = useState<CreatorTerms | null>(null)
  const [error, setError] = useState('')
  const [changed, setChanged] = useState('')
  const [busy, setBusy] = useState(false)

  const load = useCallback(() => {
    getCreatorTerms().then(setTerms).catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
  }, [])
  useEffect(load, [load])

  const accept = async () => {
    if (!terms) return
    setBusy(true); setError(''); setChanged('')
    try {
      await acceptCreatorTerms(terms.version)
      onClose()
      onAccepted?.()
    } catch (e) {
      if (e instanceof TermsChanged) {
        setTerms(e.terms)
        setChanged(e.message)
      } else {
        setError(e instanceof Error ? e.message : String(e))
      }
    } finally {
      setBusy(false)
    }
  }

  const mustAccept = !!terms?.needed
  const footer = terms && (mustAccept ? (
    <>
      <Button variant="ghost" onClick={onClose} disabled={busy}>Not now</Button>
      <Button variant="primary" icon={FileCheck2} busy={busy} onClick={() => void accept()} data-testid="accept-terms">
        {onAccepted ? 'Accept and publish' : 'Accept'}
      </Button>
    </>
  ) : (
    <Button variant="primary" onClick={() => { onClose(); onAccepted?.() }}>{onAccepted ? 'Continue' : 'Close'}</Button>
  ))

  return (
    <Dialog title="Terms for creators" icon={FileCheck2} wide onClose={onClose} footer={footer} keepOpen={busy}>
      {!terms && !error && (
        <div className="flex items-center gap-2 py-6 text-sm text-zinc-500"><Loader2 className="h-4 w-4 animate-spin" />Loading the terms…</div>
      )}
      {error && <Notice tone="red">{error}</Notice>}
      {terms && (
        <div className="space-y-3" data-testid="creator-terms">
          {changed && <Notice tone="amber">{changed}</Notice>}
          {mustAccept ? (
            <p className="text-sm leading-relaxed text-zinc-300">
              {terms.accepted
                ? 'The deck’s terms for creators changed since you accepted them. Read the new version and accept it before you make a page public again. Pages that are public now stay up.'
                : 'Read and accept the deck’s terms for creators before your first page goes public.'}
            </p>
          ) : terms.accepted && (
            <p className="text-sm text-zinc-400">You accepted these terms on {when(terms.accepted.at)}.</p>
          )}
          <div tabIndex={0} aria-label="The terms"
            className="max-h-[52dvh] overflow-y-auto whitespace-pre-wrap rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-3 text-[13px] leading-relaxed text-zinc-300">
            {terms.text}
          </div>
          <p className="text-[11px] text-zinc-500">
            Version {terms.version}{terms.updated_at ? `, changed on ${when(terms.updated_at)}` : ''}
          </p>
        </div>
      )}
    </Dialog>
  )
}
