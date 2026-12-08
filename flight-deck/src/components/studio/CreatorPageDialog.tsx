import { useRef, useState } from 'react'
import { ExternalLink, ImagePlus, Loader2, Pencil, QrCode, UserRound, X } from 'lucide-react'
import { Button, Dialog, Field, Notice, inputCls } from '../console/parts'
import { AGENT_EMOJIS } from '../agents/AgentPicture'
import { CopyButton } from '../publicAgents/bits'
import { QrDialog } from '../publicAgents/QrCode'
import { slugProblem } from '../publicAgents/address'
import { squareDataUrl } from '../../services/agentAvatars'
import { pageUrl } from '../../services/publicAgents'
import { creatorPictureUrl, setCreatorProfile, type CreatorProfile, type ProfileChange } from '../../services/studio'
import { updateProfile } from '../../stores/authStore'
import { initials } from '../../utils/initials'

// ── Studio: the creator's own page, /u/<handle> (creators mode C5) ───
//
// One address for all their public agents: their name, picture and a line
// about them, then each listed page that's open now. The card sits over
// their agents in Studio; the dialog sets the address, name, line and picture.

const BIO_MAX = 160

function day(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'long' })
  } catch {
    return iso
  }
}

function Face({ p, preview, size = 'md' }: { p: CreatorProfile; preview?: string; size?: 'sm' | 'md' }) {
  const box = size === 'sm' ? 'h-9 w-9 rounded-[11px] text-sm' : 'h-14 w-14 rounded-2xl text-xl'
  const url = preview || creatorPictureUrl(p)
  return (
    <span aria-hidden="true" className={`flex ${box} shrink-0 items-center justify-center overflow-hidden bg-violet-500/15 font-semibold text-violet-700 dark:text-violet-300`}>
      {'emoji' in p.picture ? <span className={size === 'sm' ? 'text-lg' : 'text-[28px]'}>{p.picture.emoji}</span>
        : url ? <img src={url} alt="" className="h-full w-full object-cover" />
          : initials(p.name || 'You')}
    </span>
  )
}

/** Over the agent list: the page's address, or an invitation to make one. */
export function CreatorPageCard({ page, onEdit }: { page: CreatorProfile; onEdit: () => void }) {
  if (!page.handle) {
    return (
      <button type="button" onClick={onEdit} data-testid="creator-page-setup"
        className="flex w-full items-center gap-3 rounded-xl border border-dashed border-zinc-700 px-3 py-2.5 text-left transition-colors hover:border-violet-500/60 hover:bg-violet-500/5">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-[11px] bg-zinc-800 text-zinc-400"><UserRound className="h-4 w-4" /></span>
        <span className="min-w-0">
          <span className="block text-sm font-medium text-zinc-100">Make your page</span>
          <span className="block text-[11px] leading-snug text-zinc-500">One link for all your public agents</span>
        </span>
      </button>
    )
  }
  return (
    <div className="flex items-center gap-3 rounded-xl bg-zinc-900 px-3 py-2.5 ring-1 ring-zinc-800" data-testid="creator-page-card">
      <Face p={page} size="sm" />
      <div className="min-w-0 flex-1">
        <div className="text-[11px] font-medium text-zinc-500">Your page</div>
        <a href={page.path} target="_blank" rel="noreferrer"
          className="flex min-w-0 items-center gap-1 font-mono text-[13px] text-zinc-200 hover:text-violet-600 hover:underline dark:hover:text-violet-300">
          <span className="truncate">{page.path}</span><ExternalLink className="h-3 w-3 shrink-0" />
        </a>
      </div>
      <CopyButton text={pageUrl(page.path)} compact title="Copy your page’s link" />
      <button type="button" onClick={onEdit} aria-label="Edit your page" title="Edit your page" data-testid="creator-page-edit"
        className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
        <Pencil className="h-3.5 w-3.5" />
      </button>
    </div>
  )
}

export function CreatorPageDialog({ page, onClose, onSaved }: {
  page: CreatorProfile
  onClose: () => void
  onSaved: (p: CreatorProfile) => void
}) {
  const [handle, setHandle] = useState(page.handle)
  const [name, setName] = useState(page.name)
  const [bio, setBio] = useState(page.bio)
  // undefined: as it is; else the picture to save (data URL for an upload).
  const [picture, setPicture] = useState<ProfileChange['picture']>(undefined)
  const [preview, setPreview] = useState('')
  const [uploading, setUploading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [saved, setSaved] = useState<CreatorProfile | null>(null)
  const [qr, setQr] = useState(false)
  const fileRef = useRef<HTMLInputElement | null>(null)

  const cleanHandle = handle.trim().toLowerCase()
  const problem = cleanHandle ? slugProblem(cleanHandle) : ''
  const changing = cleanHandle !== page.handle
  const blocked = changing && !!page.handle && !!page.next_change
  const shown: CreatorProfile = saved ?? {
    ...page, name,
    picture: picture === undefined ? page.picture
      : 'emoji' in (picture || {}) ? picture as { emoji: string } : picture && 'image' in picture ? { image: 'new' } : {},
  }

  const upload = async (file: File | undefined) => {
    if (!file || uploading) return
    setUploading(true)
    setErr('')
    try {
      const dataUrl = await squareDataUrl(file)
      setPicture({ image: dataUrl })
      setPreview(dataUrl)
    } catch (e) {
      setErr(`Couldn’t use that picture: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const save = async () => {
    if (problem || blocked || busy) return
    setBusy(true)
    setErr('')
    try {
      const trimmed = name.trim()
      if (trimmed && trimmed !== page.name) await updateProfile({ display_name: trimmed })
      const change: ProfileChange = {}
      if (changing) change.handle = cleanHandle
      if (bio.trim() !== page.bio) change.bio = bio.trim()
      if (picture !== undefined) change.picture = picture
      const next = await setCreatorProfile(change)
      setSaved(next)
      onSaved(next)
      if (!next.handle) onClose()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Couldn’t save your page')
    } finally {
      setBusy(false)
    }
  }

  if (saved?.handle) {
    const link = pageUrl(saved.path)
    return (
      <Dialog title="Your page" icon={UserRound} onClose={onClose}
        footer={<Button variant="primary" onClick={onClose}>Done</Button>}>
        <div className="flex flex-col items-center text-center" data-testid="creator-page-saved">
          <Face p={saved} preview={preview} />
          <p className="mt-3 text-sm font-semibold text-zinc-100">{saved.name}</p>
          {saved.bio && <p className="mt-0.5 text-xs text-zinc-500">{saved.bio}</p>}
          <div className="mt-5 flex w-full items-center gap-2 rounded-xl bg-zinc-900 px-3 py-2 ring-1 ring-zinc-800">
            <span className="min-w-0 flex-1 truncate text-left font-mono text-[13px] text-zinc-200">{link}</span>
            <CopyButton text={link} compact />
          </div>
          <div className="mt-3 flex flex-wrap justify-center gap-2">
            <Button icon={QrCode} onClick={() => setQr(true)}>QR code</Button>
            <Button icon={ExternalLink} onClick={() => window.open(saved.path, '_blank', 'noopener')}>Open your page</Button>
          </div>
          <p className="mt-4 text-[11px] leading-relaxed text-zinc-500">
            It shows each of your public agents that’s set to show on your page, while it’s open to visitors.
          </p>
        </div>
        {qr && <QrDialog text={link} title="Your page" hint="Visitors scan this to open your page." filename={`${saved.handle}-qr`} onClose={() => setQr(false)} />}
      </Dialog>
    )
  }

  return (
    <Dialog title="Your page" icon={UserRound} onClose={onClose} keepOpen={busy}
      footer={<>
        <Button variant="ghost" onClick={onClose}>Cancel</Button>
        <Button variant="primary" busy={busy} disabled={!!problem || blocked || (!cleanHandle && !page.handle)} onClick={() => void save()} data-testid="creator-page-save">
          {page.handle ? 'Save' : 'Make my page'}
        </Button>
      </>}>
      <div className="space-y-5">
        <p className="text-sm leading-relaxed text-zinc-400">
          One link for all your public agents: your name, picture and a line about you, then each agent you show there.
        </p>
        <Field label="Address"
          hint={<>
            Lowercase letters, digits and dashes. You can change it {page.changes.max} times in {page.changes.days} days;
            {' '}an old address stays yours for {page.changes.hold_days} days and leads to the new one.
          </>}>
          <div className={`flex items-center overflow-hidden rounded-lg border bg-zinc-950 ${problem ? 'border-red-500/70' : 'border-zinc-700 focus-within:border-violet-500'}`}>
            <span className="select-none whitespace-nowrap pl-3 font-mono text-sm text-zinc-500">{window.location.host}/u/</span>
            <input value={handle} onChange={(e) => setHandle(e.target.value.toLowerCase())} maxLength={48} autoFocus
              placeholder="your-name" aria-label="Your page’s address" data-testid="creator-handle"
              className="min-w-0 flex-1 bg-transparent py-2 pr-3 font-mono text-sm text-zinc-100 outline-none placeholder:text-zinc-600" />
          </div>
          {problem && <p className="mt-1.5 text-[11px] text-red-600 dark:text-red-400">{problem}</p>}
        </Field>
        {blocked && page.next_change && (
          <Notice tone="amber">You’ve changed the address {page.changes.max} times lately. You can change it again on {day(page.next_change)}.</Notice>
        )}
        {page.held.length > 0 && (
          <p className="-mt-2 text-[11px] leading-relaxed text-zinc-500">
            Still yours: {page.held.map((h, i) => (
              <span key={h.handle}>{i > 0 && ', '}<button type="button" onClick={() => setHandle(h.handle)} className="font-mono text-zinc-300 underline-offset-2 hover:underline">/u/{h.handle}</button> until {day(h.until)}</span>
            ))}.
          </p>
        )}
        <Field label="Name" hint="Your name on the deck: on your page and on each page’s “Made by” line.">
          <input value={name} onChange={(e) => setName(e.target.value)} maxLength={60} className={inputCls} />
        </Field>
        <Field label="About you" hint={`${bio.trim().length} / ${BIO_MAX}`}>
          <input value={bio} onChange={(e) => setBio(e.target.value)} maxLength={BIO_MAX} placeholder="One line visitors read under your name"
            className={inputCls} data-testid="creator-bio" />
        </Field>
        <div>
          <span className="mb-1.5 block text-xs font-medium text-zinc-400">Picture</span>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1"><Face p={shown} preview={preview} size="sm" /></span>
            {AGENT_EMOJIS.slice(0, 12).map((e) => {
              const on = 'emoji' in shown.picture && shown.picture.emoji === e.emoji
              return (
                <button key={e.emoji} type="button" onClick={() => { setPicture({ emoji: e.emoji }); setPreview('') }}
                  aria-label={e.label} aria-pressed={on} title={e.label}
                  className={`flex h-9 w-9 items-center justify-center rounded-lg border text-lg transition-colors ${on
                    ? 'border-violet-500 bg-violet-500/10' : 'border-zinc-800 hover:border-zinc-600 hover:bg-zinc-800'}`}>
                  {e.emoji}
                </button>
              )
            })}
            <button type="button" onClick={() => fileRef.current?.click()} disabled={uploading}
              className="flex h-9 items-center gap-1.5 rounded-lg border border-zinc-800 px-2.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 hover:bg-zinc-800 disabled:opacity-60">
              {uploading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ImagePlus className="h-3.5 w-3.5" />}Upload
            </button>
            {('emoji' in shown.picture || 'image' in shown.picture) && (
              <button type="button" onClick={() => { setPicture({}); setPreview('') }} title="Your initials instead"
                className="flex h-9 items-center gap-1 rounded-lg px-2 text-xs text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
                <X className="h-3.5 w-3.5" />Remove
              </button>
            )}
            <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => void upload(e.target.files?.[0])} />
          </div>
        </div>
        {page.handle && !cleanHandle && (
          <Notice tone="amber">With no address, your page goes away. /u/{page.handle} stays yours for {page.changes.hold_days} days.</Notice>
        )}
        {err && <Notice tone="red">{err}</Notice>}
      </div>
    </Dialog>
  )
}
