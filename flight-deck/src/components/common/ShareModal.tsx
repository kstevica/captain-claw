import { useEffect, useState, useCallback } from 'react'
import { X, Users, Trash2, Loader2, Check, Search, Eye, Pencil, Globe, LayoutGrid, ChevronRight } from 'lucide-react'
import {
  listShareUsers,
  listResourceShares,
  createShare,
  deleteShare,
  setShareEveryone,
  type ResourceType,
  type Permission,
  type ShareUser,
  type ResourceShare,
} from '../../services/shares'
import { ownerGoogleBadgeTitle } from '../../utils/sharedAgent'
import { useSharedAgentStore } from '../../stores/sharedAgentStore'
import { PublicPanel } from '../publicAgents/PublicPanel'
import { AppsView } from '../publicAgents/AppsView'
import { SwitchTrack } from './SwitchTrack'

/** What turning "Everyone on this deck" off does, before it is done. */
export function stopEveryoneConfirmText(added: number): string {
  return added === 1
    ? 'Stop sharing with everyone? The 1 person it added loses this agent. People you added yourself keep it.'
    : `Stop sharing with everyone? The ${added} people it added lose this agent. People you added yourself keep it.`
}

interface Props {
  resourceType: ResourceType
  resourceId: string
  resourceName: string
  /** Archetypes are use-only — hide the View/Edit toggle and force 'view'. */
  allowEdit?: boolean
  /** What sharing this resource means — shown under the header. */
  note?: string
  onClose: () => void
}

export function ShareModal({ resourceType, resourceId, resourceName, allowEdit = true, note, onClose }: Props) {
  const [users, setUsers] = useState<ShareUser[]>([])
  const [shares, setShares] = useState<ResourceShare[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('')
  const [permission, setPermission] = useState<Permission>('view')
  const [busyId, setBusyId] = useState<string | null>(null)
  // Agents only: shared with everyone on this deck. Its people are listed
  // folded away, since there can be one per account.
  const [everyone, setEveryone] = useState(false)
  const [everyoneBusy, setEveryoneBusy] = useState(false)
  const [showPeople, setShowPeople] = useState(false)
  // Agents, on a deck with public agents: an admin's or a creator's agent can
  // instead have a page of its own (Public). Team XOR public: while it is
  // public, the Team side says so and adds nobody. Someone who is no longer a
  // creator still sees a page they have, to take it down.
  const isAgent = resourceType === 'agent'
  const publicOffered = useSharedAgentStore((s) => s.publicAgents)
  const mayPublish = useSharedAgentStore((s) => s.mayPublish)
  const isPublic = useSharedAgentStore((s) => isAgent && !!s.mine[resourceId]?.public)
  const canPublic = isAgent && publicOffered && (mayPublish || isPublic)
  const [side, setSide] = useState<'team' | 'public'>(() => (canPublic && isPublic ? 'public' : 'team'))
  const onPublic = canPublic && side === 'public'
  // Apps for the people it is shared with (AppsView): process agents only,
  // since only those keep records for others.
  const appsOffered = isAgent && resourceId.startsWith('process:')
  const [appsOpen, setAppsOpen] = useState(false)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [u, s] = await Promise.all([listShareUsers(), listResourceShares(resourceType, resourceId)])
      setUsers(u)
      setShares(s.shares)
      setEveryone(s.everyone === true)
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load')
    } finally {
      setLoading(false)
    }
  }, [resourceType, resourceId])

  useEffect(() => { load() }, [load])
  // Escape closes it, like the dialogs it opens from. Capture phase, and the key
  // stops here: the folder or library under it must not close as well.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      // A dialog or menu of the Public side is open: Escape is its.
      if (document.querySelector('[data-share-layer]')) return
      e.stopImmediatePropagation()
      e.preventDefault()
      onClose()
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose])

  const sharedIds = new Set(shares.map((s) => s.grantee_id))

  const grant = async (granteeId: string, perm: Permission) => {
    setBusyId(granteeId)
    try {
      await createShare(resourceType, resourceId, granteeId, allowEdit ? perm : 'view')
      await load()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to share')
    } finally {
      setBusyId(null)
    }
  }

  const revoke = async (granteeId: string) => {
    setBusyId(granteeId)
    try {
      await deleteShare(resourceType, resourceId, granteeId)
      await load()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to revoke')
    } finally {
      setBusyId(null)
    }
  }

  const toggleEveryone = async () => {
    const on = !everyone
    if (!on) {
      const added = shares.filter((s) => s.via_all).length
      if (added > 0 && !window.confirm(stopEveryoneConfirmText(added))) return
    }
    setEveryoneBusy(true)
    try {
      await setShareEveryone(resourceType, resourceId, on)
      await load()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to change sharing')
    } finally {
      setEveryoneBusy(false)
    }
  }

  const q = filter.trim().toLowerCase()
  const candidates = users.filter(
    (u) =>
      !sharedIds.has(u.id) &&
      (!q || u.email.toLowerCase().includes(q) || (u.display_name || '').toLowerCase().includes(q)),
  )

  // A public agent's Public side is its console: the whole window, its own
  // header and close (Escape still closes it).
  if (onPublic && isPublic) {
    return (
      <div role="dialog" aria-modal="true" aria-label={`${resourceName}: public page`}
        className="fixed inset-0 z-[60] flex bg-zinc-950">
        <PublicPanel agentRef={resourceId} onClose={onClose} />
      </div>
    )
  }

  if (appsOpen) {
    return (
      <div role="dialog" aria-modal="true" aria-label={`${resourceName}: apps`}
        className="fixed inset-0 z-[60] flex flex-col bg-zinc-900">
        <div className="flex shrink-0 items-center gap-2 border-b border-zinc-800 px-4 py-3">
          <LayoutGrid className="h-4 w-4 text-violet-400" />
          <div className="min-w-0 flex-1">
            <div className="text-sm font-semibold text-zinc-100">Apps</div>
            <div className="truncate text-xs text-zinc-500">{resourceName} · for the people it’s shared with</div>
          </div>
          <button type="button" onClick={() => setAppsOpen(false)}
            className="rounded-lg border border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800">
            Back to sharing
          </button>
          <button onClick={onClose} aria-label="Close" title="Close" className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300">
            <X className="h-4 w-4" />
          </button>
        </div>
        <main className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
          <AppsView agentRef={resourceId} tick={0} audience="members" />
        </main>
      </div>
    )
  }

  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/60 p-4" onClick={onClose}>
      <div
        // A long note (an agent's owner note runs to several paragraphs) needs room to be read;
        // the Public side, room for its codes and a live preview of the page.
        className={`flex w-full flex-col overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900 shadow-2xl transition-[max-width] ${
          onPublic ? 'h-[92vh] max-w-5xl' : `max-h-[85vh] ${note ? 'max-w-2xl' : 'max-w-md'}`}`}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center gap-2 border-b border-zinc-800 px-4 py-3">
          <Users className="h-4 w-4 text-violet-400" />
          <div className="min-w-0 flex-1">
            <div className="text-sm font-semibold text-zinc-100">Share</div>
            <div className="truncate text-xs text-zinc-500">{resourceName}</div>
          </div>
          {canPublic && (
            <div role="tablist" aria-label="Who it’s for" className="flex shrink-0 rounded-lg border border-zinc-800 bg-zinc-950/60 p-0.5 text-xs">
              {([['team', 'Team', Users], ['public', 'Public', Globe]] as const).map(([value, label, Icon]) => (
                <button
                  key={value}
                  type="button"
                  role="tab"
                  aria-selected={side === value}
                  onClick={() => setSide(value)}
                  className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors ${
                    side === value ? 'bg-zinc-800 text-zinc-100 shadow-sm' : 'text-zinc-500 hover:text-zinc-200'}`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                  {value === 'public' && isPublic && <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" aria-label="(live)" />}
                </button>
              ))}
            </div>
          )}
          <button onClick={onClose} aria-label="Close" title="Close" className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300">
            <X className="h-4 w-4" />
          </button>
        </div>

        {onPublic ? (
          <div className="min-h-0 flex-1 overflow-y-auto">
            <PublicPanel agentRef={resourceId} />
          </div>
        ) : isAgent && isPublic ? (
          <div className="p-5">
            <div className="rounded-xl border border-sky-500/25 bg-sky-500/5 p-4">
              <div className="flex items-center gap-2 text-sm font-medium text-zinc-100">
                <Globe className="h-4 w-4 text-sky-600 dark:text-sky-400" /> It has a public page
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">
                An agent is shared either with people on this deck or through its public page, not both. To share it here, make it private first{canPublic ? ' (Public → Settings).' : '.'}
              </p>
              {canPublic && (
                <button type="button" onClick={() => setSide('public')}
                  className="mt-3 rounded-lg border border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800">
                  Open its public page settings
                </button>
              )}
            </div>
          </div>
        ) : (<>
        {note && (
          // Capped, so the people below keep room on a short screen.
          <div className="max-h-[50vh] shrink-0 overflow-y-auto whitespace-pre-line border-b border-amber-500/25 bg-amber-500/10 px-5 py-3 text-xs leading-relaxed text-amber-800 dark:text-amber-200">
            {note}
          </div>
        )}

        {error && (
          <div className="border-b border-red-900/50 bg-red-950/20 px-4 py-2 text-xs text-red-400">{error}</div>
        )}

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {resourceType === 'agent' && (
            <div className="flex items-start gap-2.5 rounded-md border border-zinc-800 px-2.5 py-2">
              <button
                type="button"
                role="switch"
                aria-checked={everyone}
                aria-label="Everyone on this deck"
                onClick={toggleEveryone}
                disabled={everyoneBusy || loading}
                className="mt-0.5 flex shrink-0 rounded-full disabled:cursor-wait disabled:opacity-60"
              >
                <SwitchTrack on={everyone} />
              </button>
              <div className="min-w-0 flex-1">
                <div className="text-sm text-zinc-200">Everyone on this deck</div>
                <div className="text-[11px] text-zinc-500">
                  {everyone
                    ? 'Everyone here can chat with it, and so can everyone who joins later.'
                    : 'Let everyone here chat with it, and everyone who joins later.'}
                </div>
              </div>
              {everyoneBusy && <Loader2 className="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin text-zinc-500" />}
            </div>
          )}

          {appsOffered && (
            <button type="button" onClick={() => setAppsOpen(true)}
              className="flex w-full items-center gap-2.5 rounded-md border border-zinc-800 px-2.5 py-2 text-left hover:bg-zinc-800/50">
              <LayoutGrid className="h-4 w-4 shrink-0 text-violet-400" />
              <span className="min-w-0 flex-1">
                <span className="block text-sm text-zinc-200">Apps</span>
                <span className="block text-[11px] text-zinc-500">Small web apps for the people it’s shared with, and what they save in them</span>
              </span>
              <ChevronRight className="h-4 w-4 shrink-0 text-zinc-500" />
            </button>
          )}

          {/* Current shares */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                Shared with ({shares.length})
              </span>
              {everyone && shares.length > 0 && (
                <button
                  type="button"
                  onClick={() => setShowPeople((v) => !v)}
                  aria-expanded={showPeople}
                  className="rounded px-1.5 py-0.5 text-[11px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                >
                  {showPeople ? 'Hide people' : 'Show people'}
                </button>
              )}
            </div>
            {shares.length === 0 ? (
              <p className="text-xs text-zinc-600">
                {everyone ? 'Nobody else is on this deck yet.' : 'Not shared with anyone yet.'}
              </p>
            ) : everyone && !showPeople ? (
              <p className="text-xs text-zinc-500">
                Everyone on this deck can chat with it.
              </p>
            ) : (
              <div className="space-y-1">
                {shares.map((s) => (
                  <div key={s.grantee_id} className="flex items-center gap-2 rounded-md border border-zinc-800 px-2.5 py-1.5">
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm text-zinc-200">{s.grantee_name || s.grantee_email}</div>
                      <div className="truncate text-[11px] text-zinc-500">{s.grantee_email}</div>
                    </div>
                    {resourceType === 'agent' && s.google_enabled && (
                      <span
                        className="shrink-0 rounded border border-sky-500/25 bg-sky-500/15 px-1 py-0.5 text-[9px] font-medium text-sky-700 dark:text-sky-300"
                        title={ownerGoogleBadgeTitle(s.grantee_name || s.grantee_email)}
                      >
                        Google on
                      </span>
                    )}
                    {!allowEdit && resourceType === 'agent' && (
                      <span className="shrink-0 text-[11px] text-zinc-500">Can chat</span>
                    )}
                    {allowEdit && (
                      <select
                        value={s.permission}
                        onChange={(e) => grant(s.grantee_id, e.target.value as Permission)}
                        disabled={busyId === s.grantee_id}
                        className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-xs text-zinc-300 focus:border-violet-500/50 focus:outline-none"
                      >
                        <option value="view">View</option>
                        <option value="edit">Edit</option>
                      </select>
                    )}
                    <button
                      onClick={() => revoke(s.grantee_id)}
                      disabled={busyId === s.grantee_id}
                      className="rounded p-1 text-zinc-500 hover:bg-red-950/40 hover:text-red-400"
                      title="Revoke"
                    >
                      {busyId === s.grantee_id ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Trash2 className="h-3.5 w-3.5" />}
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Add people */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">Add people</span>
              {allowEdit && (
                <div className="flex overflow-hidden rounded-md border border-zinc-700 text-[11px]">
                  <button
                    onClick={() => setPermission('view')}
                    className={`flex items-center gap-1 px-2 py-0.5 ${permission === 'view' ? 'bg-violet-600 text-white' : 'text-zinc-400 hover:bg-zinc-800'}`}
                  >
                    <Eye className="h-3 w-3" /> View
                  </button>
                  <button
                    onClick={() => setPermission('edit')}
                    className={`flex items-center gap-1 px-2 py-0.5 ${permission === 'edit' ? 'bg-violet-600 text-white' : 'text-zinc-400 hover:bg-zinc-800'}`}
                  >
                    <Pencil className="h-3 w-3" /> Edit
                  </button>
                </div>
              )}
            </div>
            <div className="relative mb-2">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-600" />
              <input
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                placeholder="Search people by name or email…"
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 py-1.5 pl-8 pr-2.5 text-xs text-zinc-200 placeholder-zinc-600 focus:border-violet-500/50 focus:outline-none"
              />
            </div>
            {loading ? (
              <div className="flex justify-center py-6"><Loader2 className="h-5 w-5 animate-spin text-zinc-600" /></div>
            ) : candidates.length === 0 ? (
              <p className="py-3 text-center text-xs text-zinc-600">
                {users.length === 0
                  ? 'No other users to share with.'
                  : everyone && !q ? 'Everyone here already has it.' : 'No matching people.'}
              </p>
            ) : (
              <div className="max-h-56 space-y-1 overflow-y-auto">
                {candidates.map((u) => (
                  <button
                    key={u.id}
                    onClick={() => grant(u.id, permission)}
                    disabled={busyId === u.id}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left hover:bg-zinc-800/60 disabled:opacity-50"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm text-zinc-200">{u.display_name || u.email}</div>
                      <div className="truncate text-[11px] text-zinc-500">{u.email}</div>
                    </div>
                    {busyId === u.id
                      ? <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-500" />
                      : <Check className="h-3.5 w-3.5 text-zinc-600" />}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
        </>)}
      </div>
    </div>
  )
}
