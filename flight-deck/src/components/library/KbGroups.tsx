import { useEffect, useState } from 'react'
import {
  AlertTriangle, ArrowLeft, BookMarked, Bot, Layers, Link2, ListChecks, Loader2, Minus, Pencil, Plus, Sparkles, Trash2,
  Unlink, X,
} from 'lucide-react'
import { kbGroupsApi, type KbGroup, type KnowledgeBase } from '../../services/knowledgeBases'
import { useProcessStore } from '../../stores/processStore'
import { fmtBytes } from '../layout/agentSetup'
import { KbSuggestionsDialog } from './KbSuggestions'
import { libraryIconBtn as iconBtn } from './libraryParts'
import { ago, message, plural, quietBtn } from './kbText'

// ── Groups of knowledge bases (Library → Knowledge bases) ─────────────
//
// A group is a person's named set of knowledge bases — “Legal”: contracts,
// policies, case law. Attached to an agent, the agent searches every base in
// it, as the group is at the time: a base added later reaches it at its next
// reply, one taken out leaves it. Deleting a group leaves its bases. A data
// room's copy is never in a group; a base shared with the person counts while
// the share holds. An agent searches at most ``max_bases`` bases, attached
// and through groups together.

/** The groups row on the list: each group, and New group. */
export function GroupsRow({ groups, phone, onOpen, onNew }: {
  groups: KbGroup[]
  phone: boolean
  onOpen: (id: string) => void
  onNew: () => void
}) {
  return (
    <section className="px-4 pt-4 wide:px-5">
      <div className="mb-2 flex items-center gap-2">
        <p className="fd-section-label flex items-center gap-1.5"><Layers className="h-3.5 w-3.5" /> Groups</p>
        {groups.length === 0 && !phone && (
          <span className="truncate text-xs text-zinc-500">— several knowledge bases attached to an agent as one</span>
        )}
      </div>
      <ul className="flex flex-wrap gap-2">
        {groups.map((g) => (
          <li key={g.id}>
            <button onClick={() => onOpen(g.id)}
              title={g.bases.map((b) => b.name).join(', ') || 'No knowledge bases in it yet'}
              className="group flex max-w-[20rem] items-center gap-2.5 rounded-2xl border border-zinc-800 bg-zinc-900/40 py-2 pl-2 pr-3.5 text-left transition-all hover:-translate-y-0.5 hover:border-violet-500/40 hover:shadow-md">
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 transition-colors group-hover:bg-violet-600 group-hover:text-white dark:text-violet-400">
                <Layers className="h-4 w-4" />
              </span>
              <span className="min-w-0">
                <span className="block truncate text-sm font-semibold text-zinc-100">{g.name}</span>
                <span className="block truncate text-[11px] text-zinc-500">
                  {[plural(g.bases.length, 'knowledge base'), g.users ? `used by ${plural(g.users, 'agent')}` : ''].filter(Boolean).join(' · ')}
                </span>
              </span>
            </button>
          </li>
        ))}
        <li>
          <button onClick={onNew}
            className="flex h-full min-h-[3rem] items-center gap-1.5 rounded-2xl border border-dashed border-zinc-700 px-3.5 text-sm text-zinc-400 transition-colors hover:border-violet-500/50 hover:text-zinc-100">
            <Plus className="h-4 w-4" /> New group
          </button>
        </li>
      </ul>
    </section>
  )
}

/** One group's page: its knowledge bases (add, take out) and the agents it is attached to. */
export function GroupPage({ id, bases, maxBases, phone, onBack, onClose, onChanged, onDeleted, onOpenBase, onRename }: {
  id: string
  /** The person's knowledge bases, to add from. */
  bases: KnowledgeBase[]
  maxBases: number
  phone: boolean
  onBack: () => void
  onClose: () => void
  onChanged: (group: KbGroup) => void
  onDeleted: () => void
  onOpenBase: (id: string) => void
  onRename: () => void
}) {
  const processes = useProcessStore((s) => s.processes)
  const [group, setGroup] = useState<KbGroup | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  // Just attached: which of its bases suggest how to work, offered together. ``review``: one of them, open.
  const [offer, setOffer] = useState<{ slug: string; name: string; bases: { id: string; name: string; count: number }[] } | null>(null)
  const [review, setReview] = useState<{ kb: { id: string; name: string }; agent: { slug: string; name: string } } | null>(null)

  useEffect(() => {
    let live = true
    kbGroupsApi.get(id)
      .then((g) => { if (live) { setGroup(g); setError('') } })
      .catch((e) => { if (live) setError(message(e)) })
    return () => { live = false }
  }, [id])

  const changed = (g: KbGroup) => { setGroup(g); onChanged(g) }
  const run = async (key: string, work: () => Promise<void>) => {
    setBusy(key)
    setError('')
    try {
      await work()
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy('')
    }
  }

  const remove = async () => {
    if (!group) return
    const users = group.users
    if (!confirm(`Delete the group “${group.name}”? Its knowledge bases stay as they are`
      + `${users ? `; the ${plural(users, 'agent')} it is attached to stop searching them through it` : ''}.`)) return
    await run('delete', async () => { await kbGroupsApi.remove(id); onDeleted() })
  }

  const inIt = new Set((group?.bases ?? []).map((b) => b.id))
  // Its owner's bases and those shared with them; a data room's copy is never in a group.
  const addable = bases.filter((b) => !inIt.has(b.id) && !b.room)
  const attached = group?.agents ?? []
  const on = new Set(attached.map((a) => a.slug))
  const others = processes.filter((p) => !on.has(p.slug) && p.role !== 'worker').sort((a, b) => a.name.localeCompare(b.name))

  return (
    <>
      <div className="flex items-center gap-2 border-b border-zinc-800 px-3 py-3 wide:gap-3 wide:px-5">
        <button onClick={onBack} className={iconBtn} aria-label="All knowledge bases" title="All knowledge bases"><ArrowLeft className="h-4 w-4" /></button>
        <span className="hidden h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-500/15 text-violet-600 sm:flex dark:text-violet-400">
          <Layers className="h-[18px] w-[18px]" />
        </span>
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-base font-semibold text-zinc-100">{group?.name ?? '…'}</h2>
          <p className="truncate text-xs text-zinc-500">
            {group ? ['Group', plural(group.bases.length, 'knowledge base'), plural(group.docs, 'document'),
              group.users ? `used by ${plural(group.users, 'agent')}` : 'not attached yet'].join(' · ') : 'Group of knowledge bases'}
          </p>
        </div>
        <button onClick={onRename} disabled={!group} className={iconBtn} aria-label="Rename" title="Rename"><Pencil className="h-4 w-4" /></button>
        <button onClick={() => void remove()} disabled={!group || !!busy} className={`${iconBtn} hover:text-red-500`} aria-label="Delete group" title="Delete the group — its knowledge bases stay">
          {busy === 'delete' ? <Loader2 className="h-4 w-4 animate-spin" /> : <Trash2 className="h-4 w-4" />}
        </button>
        <button onClick={onClose} className={iconBtn} aria-label="Close" title="Close (Esc)"><X className="h-4 w-4" /></button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {!group && !error ? (
          <div className="flex h-full min-h-[16rem] items-center justify-center"><Loader2 className="h-6 w-6 animate-spin text-zinc-500" /></div>
        ) : (
          <div className="mx-auto grid max-w-5xl gap-6 px-4 py-5 lg:grid-cols-2 wide:px-6">
            {error && (
              <p role="alert" className="flex items-start gap-2 rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 lg:col-span-2 dark:text-red-300">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />{error}
              </p>
            )}
            {offer && (
              <div className="lg:col-span-2">
                <GroupSuggestOffer agentName={offer.name} bases={offer.bases}
                  onReview={(b) => setReview({ kb: b, agent: { slug: offer.slug, name: offer.name } })}
                  onDismiss={() => setOffer(null)} />
              </div>
            )}
            {group && (
              <>
                <section>
                  <p className="fd-section-label mb-2">Knowledge bases in it</p>
                  {group.bases.length === 0 ? (
                    <p className="rounded-2xl border border-dashed border-zinc-800 px-4 py-5 text-center text-sm text-zinc-500">
                      Nothing in it yet. Add knowledge bases below.
                    </p>
                  ) : (
                    <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800 bg-zinc-900/40">
                      {group.bases.map((b) => (
                        <li key={b.id} className="flex items-center gap-3 px-4 py-2.5">
                          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-400"><BookMarked className="h-4 w-4" /></span>
                          <button onClick={() => onOpenBase(b.id)} className="min-w-0 flex-1 text-left">
                            <span className="block truncate text-sm font-medium text-zinc-100 hover:underline">{b.name}</span>
                            <span className="block truncate text-[11px] text-zinc-500">
                              {[b.access && b.access !== 'owner' ? `${b.owner_name || 'Someone'}'s, shared with you` : '',
                                plural(b.docs, 'document'), b.bytes ? fmtBytes(b.bytes) : ''].filter(Boolean).join(' · ')}
                            </span>
                          </button>
                          <button onClick={() => void run(b.id, async () => changed((await kbGroupsApi.removeBase(id, b.id)).group))}
                            disabled={!!busy} className={quietBtn} title={`Take ${b.name} out — agents searching the group stop searching it from their next reply`}>
                            {busy === b.id ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Minus className="h-3.5 w-3.5" />}
                            <span className="hidden sm:inline">Take out</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                  {addable.length > 0 && (
                    <>
                      <p className="fd-section-label mt-5 mb-2">Add</p>
                      <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800">
                        {addable.map((b) => (
                          <li key={b.id} className="flex items-center gap-3 px-4 py-2">
                            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-zinc-800 text-zinc-400"><BookMarked className="h-4 w-4" /></span>
                            <span className="min-w-0 flex-1">
                              <span className="block truncate text-sm text-zinc-200">{b.name}</span>
                              <span className="block truncate text-[11px] text-zinc-500">
                                {[b.access && b.access !== 'owner' ? `${b.owner_name || 'Someone'}'s` : '', plural(b.docs, 'document'),
                                  `updated ${ago(b.updated)}`].filter(Boolean).join(' · ')}
                              </span>
                            </span>
                            <button onClick={() => void run(b.id, async () => changed((await kbGroupsApi.addBase(id, b.id)).group))}
                              disabled={!!busy} className={quietBtn}>
                              {busy === b.id ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />} Add
                            </button>
                          </li>
                        ))}
                      </ul>
                    </>
                  )}
                </section>
                <section>
                  <p className="fd-section-label mb-2">Attached to</p>
                  {attached.length === 0 ? (
                    <p className="rounded-2xl border border-dashed border-zinc-800 px-4 py-5 text-center text-sm text-zinc-500">
                      No agent searches it yet. Attach it to one below.
                    </p>
                  ) : (
                    <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800 bg-zinc-900/40">
                      {attached.map((a) => (
                        <li key={a.slug} className="flex items-center gap-3 px-4 py-2.5">
                          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-violet-500/10 text-violet-600 dark:text-violet-400"><Bot className="h-4 w-4" /></span>
                          <span className="min-w-0 flex-1">
                            <span className="block truncate text-sm font-medium text-zinc-100">{a.name}</span>
                            <span className="block text-[11px] text-zinc-500">Attached {ago(a.attached_at)} · searches every base in it</span>
                          </span>
                          <button onClick={() => void run(a.slug, async () => {
                            changed((await kbGroupsApi.detach(id, a.slug)).group)
                            if (offer?.slug === a.slug) setOffer(null)
                          })} disabled={!!busy} className={quietBtn} title={`${a.name} stops searching the group from its next reply`}>
                            {busy === a.slug ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Unlink className="h-3.5 w-3.5" />} Detach
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                  <p className="fd-section-label mt-5 mb-2">Your other agents</p>
                  {others.length === 0 ? (
                    <p className="text-xs text-zinc-500">{processes.length ? 'All your agents search it.' : 'You have no agents yet.'}</p>
                  ) : (
                    <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800">
                      {others.map((p) => (
                        <li key={p.slug} className="flex items-center gap-3 px-4 py-2">
                          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-zinc-800 text-zinc-400"><Bot className="h-4 w-4" /></span>
                          <span className="min-w-0 flex-1 truncate text-sm text-zinc-200">{p.name}</span>
                          <button onClick={() => void run(p.slug, async () => {
                            const res = await kbGroupsApi.attach(id, p.slug)
                            changed(res.group)
                            if (res.attached && res.suggestions.length) setOffer({ slug: p.slug, name: p.name, bases: res.suggestions })
                          })} disabled={!!busy} className={quietBtn}>
                            {busy === p.slug ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Link2 className="h-3.5 w-3.5" />} Attach
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </section>
                <p className="text-[11px] leading-relaxed text-zinc-500 lg:col-span-2">
                  An agent searches the group as it is at the time: a knowledge base added to it reaches the agent from its
                  next reply, one taken out leaves it. An agent searches at most {maxBases} knowledge bases, attached and
                  through groups together. {phone ? '' : 'Deleting the group leaves its knowledge bases as they are.'}
                </p>
              </>
            )}
          </div>
        )}
      </div>
      {review && <KbSuggestionsDialog kb={review.kb} agent={review.agent} onClose={() => setReview(null)} />}
    </>
  )
}

/** Right after a group is attached: which of its bases suggest how to work — each reviewed on its own. */
export function GroupSuggestOffer({ agentName, bases, onReview, onDismiss }: {
  agentName: string
  bases: { id: string; name: string; count: number }[]
  onReview: (base: { id: string; name: string }) => void
  onDismiss: () => void
}) {
  const one = bases.length === 1
  return (
    <div role="status" className="rounded-2xl border border-violet-500/30 bg-violet-500/[0.07] px-3.5 py-3">
      <div className="flex items-start gap-2.5">
        <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-violet-600 dark:text-violet-400" />
        <p className="min-w-0 flex-1 text-xs leading-relaxed text-zinc-300">
          {one ? <><span className="font-medium text-zinc-100">{bases[0].name}</span>, in this group, also suggests</>
            : <>{plural(bases.length, 'knowledge base')} in this group also suggest</>} how to work — rules, skills,
          templates — found in {one ? 'its' : 'their'} documents. None is given to {agentName} until you pick them.
        </p>
        <button onClick={onDismiss} className="h-7 shrink-0 rounded-full px-2.5 text-xs text-zinc-400 transition-colors hover:bg-zinc-800/60 hover:text-zinc-100">Not now</button>
      </div>
      <ul className="mt-2 flex flex-wrap gap-2 pl-6">
        {bases.map((b) => (
          <li key={b.id}>
            <button onClick={() => onReview(b)}
              className="inline-flex h-8 items-center gap-1.5 rounded-full bg-violet-600 px-3.5 text-xs font-medium text-white transition-colors hover:bg-violet-500">
              <ListChecks className="h-3.5 w-3.5" /> {b.name} · {plural(b.count, 'suggestion')}
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}
