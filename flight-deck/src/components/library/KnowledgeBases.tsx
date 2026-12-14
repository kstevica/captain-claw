import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  AlertTriangle, ArrowLeft, BookMarked, Bot, Check, FilePlus2, FolderLock, Layers, Lightbulb, Link2, Loader2, LogOut,
  Pencil, Plus, RefreshCw, Share2, Sparkles, Table2, Trash2, Unlink, Users, X,
} from 'lucide-react'
import {
  groupReached, kbApi, kbGroupsApi, kbSource, suggestedTotal, type KbGroup, type KbGroupBase, type KbRoomCopy, type KnowledgeBase,
} from '../../services/knowledgeBases'
import { roomsApi, type RoomSummary } from '../../services/roomsApi'
import { leaveShare } from '../../services/shares'
import { ShareModal } from '../common/ShareModal'
import { useProcessStore } from '../../stores/processStore'
import { AgentSetupDialog } from '../layout/AgentSetupDialog'
import { KbPicker } from '../layout/SetupPickers'
import { fmtBytes } from '../layout/agentSetup'
import { ShareAsKbDialog } from './KbFromAgent'
import { KbFromRoomDialog } from './KbFromRoom'
import { GroupPage, GroupsRow } from './KbGroups'
import { KbSuggestionsDialog, SuggestOffer } from './KbSuggestions'
import { KnowledgeBrowser } from './KnowledgeBrowser'
import { libraryIconBtn as iconBtn } from './libraryParts'
import { Chip, NameDialog } from './kbParts'
import { ago, message, plural, primaryBtn, quietBtn } from './kbText'

// ── Library → Knowledge bases ─────────────────────────────────────────
//
// Documents read once and kept by the person — a data room, the firm's
// policies — searched by every agent they attach them to (/fd/kb). The list,
// then one knowledge base's page:
//
//   documents — the knowledge browser on it (how much of each was read, its
//               sections, facts and glossary, search), and Add documents:
//               the setup dialog reading into it (AgentSetupDialog, ``kb``);
//   agents    — the agents it is attached to, detached with a click, and the
//               person's other agents to attach it to;
//   more      — its spreadsheets' tables, what it keeps as suggestions (how
//               to work, found in its documents), and the model that read it.
//
// Rename and Delete are on its page; deleting says how many agents use it.
// Share gives other people on the deck one of the person's knowledge bases:
// to view (search it, attach it to their own agents) or to edit (also add
// documents to it). Theirs show in the list marked with whose they are, and
// they can leave one.
// From a data room: a base holding one of the person's rooms as Claude reads
// it (KbFromRoom) — tokens for every name; agents' answers get the names back
// in the chat, for the room's owner. Its page says so, and copies it again.
//
// Groups (KbGroups): a person's named sets of knowledge bases, each attached
// to an agent as one — it searches every base in the group as it is at the
// time. A base's page says which groups hold it and the agents reaching it
// through them.
//
// AgentBases is the other way in: an agent's Materials list the knowledge
// bases and groups attached to it, each detached with a click, and attach more.

type Tab = 'documents' | 'agents' | 'more'

export function KnowledgeBasesPage({ phone = false, onClose }: { phone?: boolean; onClose: () => void }) {
  const [bases, setBases] = useState<KnowledgeBase[] | null>(null)
  const [maxDocs, setMaxDocs] = useState(0)
  const [error, setError] = useState('')
  const [openId, setOpenId] = useState<string | null>(null)
  const [naming, setNaming] = useState<'new' | 'rename' | 'group' | 'regroup' | null>(null)
  // The person's groups, and one open.
  const [groups, setGroups] = useState<KbGroup[]>([])
  const [maxBases, setMaxBases] = useState(12)
  const [groupId, setGroupId] = useState<string | null>(null)
  // A base opened from a group shared with them: not in their list (it goes with the group), read on its page.
  const [visiting, setVisiting] = useState<KnowledgeBase | null>(null)
  // The setup dialog, reading documents into one.
  const [reading, setReading] = useState<{ id: string; name: string; addOnly?: boolean } | null>(null)
  const [tick, setTick] = useState(0)
  // The person's data rooms (none, or not theirs to open under act-as: no "From a data room").
  const [rooms, setRooms] = useState<RoomSummary[]>([])
  const [fromRoom, setFromRoom] = useState(false)
  // What the last copy from a room did, said on that base's page.
  const [copied, setCopied] = useState<{ id: string; text: string } | null>(null)

  const reload = useCallback(() => setTick((n) => n + 1), [])
  useEffect(() => {
    let live = true
    kbApi.list()
      .then((r) => { if (live) { setBases(r.bases); setMaxDocs(r.max_docs); setError('') } })
      .catch((e) => { if (live) setError(message(e)) })
    kbGroupsApi.list()
      .then((r) => { if (live) { setGroups(r.groups); setMaxBases(r.max_bases) } })
      .catch(() => { if (live) setGroups([]) })
    return () => { live = false }
  }, [tick])
  useEffect(() => {
    let live = true
    roomsApi.list().then((r) => { if (live) setRooms(r.rooms) }).catch(() => { if (live) setRooms([]) })
    return () => { live = false }
  }, [])

  // Escape: the dialog over it first (they close themselves), then its page, then this.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || reading || naming || fromRoom) return
      if (openId) setOpenId(null)
      else if (groupId) setGroupId(null)
      else onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [reading, naming, fromRoom, openId, groupId, onClose])

  const opened = bases?.find((b) => b.id === openId) ?? (visiting?.id === openId ? visiting : null)
  const openBase = (b: KbGroupBase) => {
    if (!bases?.some((x) => x.id === b.id)) {
      setVisiting({ id: b.id, name: b.name, created: 0, updated: 0, version: 0, docs: b.docs ?? 0, facts: 0,
        bytes: b.bytes ?? 0, users: 0, access: b.access, owner_name: b.owner_name })
    }
    setOpenId(b.id)
  }
  const group = groups.find((g) => g.id === groupId) ?? null
  const groupChanged = (g: KbGroup) => setGroups((prev) => prev.map((x) => (x.id === g.id ? g : x)))

  const madeFromRoom = (res: KbRoomCopy) => {
    setFromRoom(false)
    setBases((prev) => [res.kb, ...(prev ?? [])])
    setCopied({ id: res.kb.id, text: copySummary(res) })
    setOpenId(res.kb.id)
  }

  const made = async (name: string) => {
    const kb = await kbApi.create(name)
    setNaming(null)
    setBases((prev) => [kb, ...(prev ?? [])])
    setOpenId(kb.id)
    setReading({ id: kb.id, name: kb.name })
  }

  return (
    <div className="relative flex h-full flex-col bg-zinc-950">
      {openId && opened ? (
        <BasePage key={openId} base={opened} phone={phone} tick={tick} onBack={() => setOpenId(null)} onClose={onClose}
          copied={copied?.id === opened.id ? copied.text : ''} onCopied={(res) => setCopied({ id: res.kb.id, text: copySummary(res) })}
          onRename={() => setNaming('rename')}
          onRead={() => setReading({ id: opened.id, name: opened.name, addOnly: (opened.access ?? 'owner') !== 'owner' })}
          onChanged={(kb) => {
            setBases((prev) => (prev ?? []).map((b) => (b.id === kb.id ? { ...b, ...kb } : b)))
            setVisiting((prev) => (prev?.id === kb.id ? { ...prev, ...kb } : prev))
          }}
          onDeleted={() => { setOpenId(null); reload() }} />
      ) : groupId ? (
        <GroupPage key={groupId} id={groupId} bases={bases ?? []} maxBases={maxBases} phone={phone}
          onBack={() => { setGroupId(null); reload() }} onClose={onClose} onChanged={groupChanged}
          onDeleted={() => { setGroupId(null); reload() }} onOpenBase={openBase} onRename={() => setNaming('regroup')} />
      ) : (
        <>
          <div className="flex items-center gap-3 border-b border-zinc-800 px-4 py-3 wide:px-5">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-500/15 text-violet-600 dark:text-violet-400">
              <BookMarked className="h-[18px] w-[18px]" />
            </span>
            <div className="min-w-0 flex-1">
              <h2 className="truncate text-base font-semibold text-zinc-100">Knowledge bases</h2>
              {!phone && <p className="truncate text-xs text-zinc-500">Documents read once, searched by every agent you attach them to.</p>}
            </div>
            {rooms.length > 0 && (
              <button onClick={() => setFromRoom(true)} className={quietBtn}
                title="A knowledge base holding one of your data rooms as Claude reads it — tokens, never names">
                <FolderLock className="h-4 w-4" />{!phone && ' From a data room'}
              </button>
            )}
            {bases && bases.length > 0 && (
              <button onClick={() => setNaming('new')} className={primaryBtn}>
                <Plus className="h-4 w-4" /> {phone ? 'New' : 'New knowledge base'}
              </button>
            )}
            <button onClick={onClose} className={iconBtn} aria-label="Close" title="Close (Esc)"><X className="h-4 w-4" /></button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">
            {error ? (
              <Centered>
                <AlertTriangle className="h-6 w-6 text-amber-500" />
                <p className="max-w-sm text-sm text-zinc-400">{error}</p>
                <button onClick={reload} className={quietBtn}>Try again</button>
              </Centered>
            ) : bases === null ? (
              <Centered><Loader2 className="h-6 w-6 animate-spin text-zinc-500" /></Centered>
            ) : bases.length === 0 && groups.length === 0 ? (
              <Intro maxDocs={maxDocs} onNew={() => setNaming('new')} />
            ) : (
              <>
                <GroupsRow groups={groups} phone={phone} onOpen={setGroupId} onNew={() => setNaming('group')} />
                {/* A group shared with them, and no base of their own yet: the groups, then how to make one. */}
                {bases.length === 0 ? <Intro maxDocs={maxDocs} onNew={() => setNaming('new')} /> : (
                  <>
                    {(groups.length > 0 || bases.length > 1) && <p className="fd-section-label px-4 pt-5 wide:px-5">Knowledge bases</p>}
                    <ul className="grid grid-cols-1 gap-3 p-4 sm:grid-cols-2 xl:grid-cols-3 wide:p-5">
                      {bases.map((b) => <BaseCard key={b.id} base={b} onOpen={() => setOpenId(b.id)} />)}
                    </ul>
                  </>
                )}
              </>
            )}
          </div>
        </>
      )}

      {(naming === 'group' || naming === 'regroup') && (
        <NameDialog
          title={naming === 'group' ? 'New group' : 'Rename the group'}
          initial={naming === 'regroup' ? group?.name ?? '' : ''}
          action={naming === 'group' ? 'Make it' : 'Rename'} placeholder="e.g. Legal"
          hint={naming === 'group'
            ? 'Several knowledge bases attached to an agent as one — “Legal”: contracts, policies, case law. You add them next.'
            : 'Agents it is attached to see the new name from their next reply.'}
          onClose={() => setNaming(null)}
          onSubmit={async (name) => {
            if (naming === 'group') {
              const g = await kbGroupsApi.create(name)
              setGroups((prev) => [...prev, g].sort((a, b) => a.name.localeCompare(b.name)))
              setGroupId(g.id)
            } else {
              groupChanged(await kbGroupsApi.rename(groupId!, name))
            }
            setNaming(null)
          }} />
      )}
      {(naming === 'new' || naming === 'rename') && (
        <NameDialog
          title={naming === 'new' ? 'New knowledge base' : 'Rename it'}
          initial={naming === 'rename' ? opened?.name ?? '' : ''}
          action={naming === 'new' ? 'Make it and add documents' : 'Rename'}
          hint={naming === 'new' ? 'A name your agents will see it by — a client, a deal, a team: “Falcon data room”, “HR policies”.' : 'Agents it is attached to see the new name from their next reply.'}
          onClose={() => setNaming(null)}
          onSubmit={async (name) => {
            if (naming === 'new') return made(name)
            const kb = await kbApi.rename(opened!.id, name)
            setBases((prev) => (prev ?? []).map((b) => (b.id === kb.id ? { ...b, ...kb } : b)))
            setNaming(null)
          }} />
      )}
      {fromRoom && <KbFromRoomDialog rooms={rooms} onClose={() => setFromRoom(false)} onDone={madeFromRoom} />}
      {reading && (
        <AgentSetupDialog agent={{ slug: '', name: reading.name }} kb={reading.id} addOnly={reading.addOnly}
          onClose={() => { setReading(null); reload() }} />
      )}
    </div>
  )
}

// ── The list ──────────────────────────────────────────────────────────

function BaseCard({ base, onOpen }: { base: KnowledgeBase; onOpen: () => void }) {
  return (
    <li>
      <button onClick={onOpen}
        className="group flex h-full w-full flex-col gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4 text-left transition-all hover:-translate-y-0.5 hover:border-violet-500/40 hover:shadow-md">
        <span className="flex items-start gap-3">
          <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 transition-colors group-hover:bg-violet-600 group-hover:text-white dark:text-violet-400">
            <BookMarked className="h-[18px] w-[18px]" />
          </span>
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[15px] font-semibold text-zinc-100">{base.name}</span>
            <span className="block truncate text-xs text-zinc-500">
              {[plural(base.docs, 'document'), base.bytes ? fmtBytes(base.bytes) : ''].filter(Boolean).join(' · ')}
            </span>
          </span>
        </span>
        <span className="mt-auto flex flex-wrap items-center gap-1.5 text-[11px]">
          {shared(base) && (
            <Chip icon={<Users className="h-3 w-3" />} tone="on">{sharedLabel(base)}</Chip>
          )}
          {base.room && <Chip icon={<FolderLock className="h-3 w-3" />}>Data room · tokens</Chip>}
          {base.facts > 0 && <Chip icon={<Lightbulb className="h-3 w-3" />}>{plural(base.facts, 'fact')}</Chip>}
          <Chip icon={<Bot className="h-3 w-3" />} tone={base.users ? 'on' : 'off'}>
            {base.users ? `Used by ${plural(base.users, 'agent')}` : 'Not attached yet'}
          </Chip>
          <span className="ml-auto text-zinc-500">Updated {ago(base.updated)}</span>
        </span>
      </button>
    </li>
  )
}

/** Shared with the caller, not theirs. */
const shared = (b: KnowledgeBase) => !!b.access && b.access !== 'owner'
const sharedLabel = (b: KnowledgeBase) => `${b.owner_name || 'Shared'} · ${b.access === 'edit' ? 'can add' : 'can view'}`

function Intro({ maxDocs, onNew }: { maxDocs: number; onNew: () => void }) {
  const points: { icon: typeof BookMarked; title: string; text: string }[] = [
    { icon: FilePlus2, title: 'Read once', text: `Add documents — up to ${maxDocs ? maxDocs.toLocaleString() : 'thousands of'} — and your model reads them a single time. Every one stays whole and searchable.` },
    { icon: Link2, title: 'Attach to agents', text: 'Each agent you attach it to searches it with its own documents. Each passage says where it is from.' },
    { icon: Layers, title: 'Kept in one place', text: 'Add or read more of it here, and every agent sees it from its next reply. Detach it, and it stops.' },
  ]
  return (
    <div className="mx-auto flex max-w-2xl flex-col items-center px-5 py-12 text-center">
      <span className="fd-empty-mark"><BookMarked className="h-6 w-6" /></span>
      <p className="fd-empty-title mt-4 text-lg">One set of documents, many agents</p>
      <p className="fd-empty-text mt-1 max-w-md text-sm leading-relaxed">
        A knowledge base keeps documents — a data room, your policies, a client’s files — for every agent that needs them.
      </p>
      <ul className="mt-7 grid w-full gap-2.5 text-left sm:grid-cols-3">
        {points.map(({ icon: Icon, title, text }) => (
          <li key={title} className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-500/10 text-violet-600 dark:text-violet-400"><Icon className="h-4 w-4" /></span>
            <p className="mt-2.5 text-sm font-medium text-zinc-100">{title}</p>
            <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">{text}</p>
          </li>
        ))}
      </ul>
      <button onClick={onNew} className={`${primaryBtn} mt-7 h-10 px-5`}><Plus className="h-4 w-4" /> New knowledge base</button>
    </div>
  )
}

// ── One knowledge base ────────────────────────────────────────────────

function BasePage({ base, phone, tick, copied, onCopied, onBack, onClose, onRename, onRead, onChanged, onDeleted }: {
  base: KnowledgeBase
  phone: boolean
  /** What copying it from its data room just did. */
  copied: string
  onCopied: (res: KbRoomCopy) => void
  /** The list was read again (after a read into it): read this one again too. */
  tick: number
  onBack: () => void
  onClose: () => void
  onRename: () => void
  onRead: () => void
  onChanged: (kb: KnowledgeBase) => void
  onDeleted: () => void
}) {
  const [full, setFull] = useState<KnowledgeBase | null>(null)
  const [tab, setTab] = useState<Tab>('documents')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [sharing, setSharing] = useState(false)
  const source = useMemo(() => kbSource(base.id), [base.id])

  useEffect(() => {
    let live = true
    kbApi.get(base.id)
      .then((kb) => { if (live) { setFull(kb); setError('') } })
      .catch((e) => { if (live) setError(message(e)) })
    return () => { live = false }
  }, [base.id, base.version, tick])

  const kb = full ?? base
  const access = kb.access ?? 'owner'
  const owner = access === 'owner'
  // Reaches them through a group shared with them: it goes with the group — not left, nor attached on its own.
  const viaGroup = kb.via_group ?? null
  // A data room's copy holds the room's tokens only: nothing is added to it but by copying the room again.
  const adds = access !== 'view' && !kb.room
  const changed = (next: KnowledgeBase) => { setFull(next); onChanged(next) }

  const remove = async () => {
    const users = kb.users
    const what = `Delete “${kb.name}”? Its ${plural(kb.docs, 'document')}, facts and tables go`
      + `${users ? `, and the ${plural(users, 'agent')} it is attached to stop searching it` : ''}. This can't be undone.`
    if (!confirm(what)) return
    setBusy(true)
    try {
      await kbApi.remove(kb.id)
      onDeleted()
    } catch (e) {
      setError(message(e))
      setBusy(false)
    }
  }

  // Shared with them: they take it off their list, and their agents stop searching it.
  const leave = async () => {
    const mine = kb.agents?.length ?? 0
    if (!confirm(`Leave “${kb.name}”? It goes from your knowledge bases${mine ? `, and your ${plural(mine, 'agent')} stop searching it` : ''}. ${kb.owner_name || 'Its owner'} can share it with you again.`)) return
    setBusy(true)
    try {
      await leaveShare('kb', kb.id, kb.owner_id ?? '')
      onDeleted()
    } catch (e) {
      setError(message(e))
      setBusy(false)
    }
  }

  const tabs: { id: Tab; label: string; count?: number }[] = [
    { id: 'documents', label: 'Documents', count: kb.docs },
    { id: 'agents', label: 'Agents', count: kb.agents ? kb.agents.length + (kb.through_groups?.length ?? 0) : kb.users },
    { id: 'more', label: phone ? 'More' : 'Tables & suggestions' },
  ]

  return (
    <>
      <div className="flex items-center gap-2 border-b border-zinc-800 px-3 py-3 wide:gap-3 wide:px-5">
        <button onClick={onBack} className={iconBtn} aria-label="All knowledge bases" title="All knowledge bases"><ArrowLeft className="h-4 w-4" /></button>
        <span className="hidden h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-500/15 text-violet-600 sm:flex dark:text-violet-400">
          <BookMarked className="h-[18px] w-[18px]" />
        </span>
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-base font-semibold text-zinc-100">{kb.name}</h2>
          <p className="truncate text-xs text-zinc-500">
            {[owner ? '' : viaGroup ? `${kb.owner_name || 'Someone'}'s, through the group “${viaGroup.name}”`
              : `${kb.owner_name || 'Someone'}'s, shared with you`, kb.room ? `data room ${kb.room.codename}` : '',
              plural(kb.docs, 'document'),
              kb.facts ? plural(kb.facts, 'fact') : '', kb.bytes ? fmtBytes(kb.bytes) : '', `updated ${ago(kb.updated)}`]
              .filter(Boolean).join(' · ')}
          </p>
        </div>
        {adds && (
          <button onClick={onRead} className={primaryBtn} title="Add documents, or read more of the ones it keeps">
            <FilePlus2 className="h-4 w-4" />{!phone && ' Add documents'}
          </button>
        )}
        {owner ? (
          <>
            <button onClick={() => setSharing(true)} className={iconBtn} aria-label="Share" title="Share with people on this deck"><Users className="h-4 w-4" /></button>
            <button onClick={onRename} className={iconBtn} aria-label="Rename" title="Rename"><Pencil className="h-4 w-4" /></button>
            <button onClick={() => void remove()} disabled={busy} className={`${iconBtn} hover:text-red-500`} aria-label="Delete" title="Delete">
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Trash2 className="h-4 w-4" />}
            </button>
          </>
        ) : viaGroup ? null : (
          <button onClick={() => void leave()} disabled={busy} className={quietBtn} title="Take it off your knowledge bases">
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <LogOut className="h-4 w-4" />}{!phone && ' Leave'}
          </button>
        )}
        <button onClick={onClose} className={iconBtn} aria-label="Close" title="Close (Esc)"><X className="h-4 w-4" /></button>
      </div>
      <div role="tablist" aria-label={kb.name} className="flex shrink-0 gap-1 overflow-x-auto border-b border-zinc-800 px-3 pt-2 wide:px-4">
        {tabs.map((t) => {
          const on = tab === t.id
          return (
            <button key={t.id} role="tab" aria-selected={on} onClick={() => setTab(t.id)}
              className={`-mb-px flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2 text-sm transition-colors ${on
                ? 'border-violet-500 font-medium text-zinc-100' : 'border-transparent text-zinc-500 hover:text-zinc-300'}`}>
              {t.label}
              {t.count ? <span className="rounded-full bg-zinc-800 px-1.5 text-[10px] tabular-nums text-zinc-400">{t.count}</span> : null}
            </button>
          )
        })}
      </div>
      {kb.room && <RoomBar kb={kb} owner={owner} copied={copied} onCopied={(res) => { changed(res.kb); onCopied(res) }} />}
      {error && <p role="alert" className="mx-4 mt-3 rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{error}</p>}
      <div className="min-h-0 flex-1 overflow-hidden">
        {tab === 'documents' && (
          <KnowledgeBrowser key={kb.version} agent={{ slug: `kb:${kb.id}`, name: kb.name }} source={source} phone={phone} embedded
            onClose={() => {}} onSetup={adds ? onRead : undefined} />
        )}
        {tab === 'agents' && <div className="h-full overflow-y-auto"><Agents kb={kb} onChanged={changed} /></div>}
        {tab === 'more' && <div className="h-full overflow-y-auto"><More kb={kb} /></div>}
      </div>
      {sharing && (
        <ShareModal resourceType="kb" resourceId={kb.id} resourceName={kb.name} onClose={() => setSharing(false)}
          note="View: they search it and attach it to their own agents. Edit: they can also add documents to it. Only you rename, replace or delete it — and stopping a share detaches their agents." />
      )}
    </>
  )
}

/** A data room's copy: what it is, what agents see, and — its owner — Copy again. */
function RoomBar({ kb, owner, copied, onCopied }: {
  kb: KnowledgeBase
  owner: boolean
  copied: string
  onCopied: (res: KbRoomCopy) => void
}) {
  const room = kb.room!
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const again = async () => {
    if (!confirm(`Copy ${room.codename} again, as the room is now? What ${kb.name} holds is replaced — documents, `
      + 'facts, terms and tables; the agents it is attached to keep searching it.')) return
    setBusy(true)
    setError('')
    try {
      onCopied(await kbApi.copyRoom(kb.id))
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="shrink-0 border-b border-zinc-800 bg-fuchsia-500/[0.05] px-4 py-2.5 wide:px-5">
      <div className="flex items-start gap-3">
        <FolderLock className="mt-0.5 h-4 w-4 shrink-0 text-fuchsia-600 dark:text-fuchsia-400" />
        <p className="min-w-0 flex-1 text-xs leading-relaxed text-zinc-400">
          <span className="font-medium text-zinc-200">Data room {room.codename}, as Claude reads it</span>
          {' — '}{plural(room.files, 'file')}{room.copied ? `, copied ${ago(room.copied)}` : ''}
          {room.held.length > 0 && (
            <span className="text-amber-700 dark:text-amber-300" title={room.held.join('\n')}>
              {`, ${room.held.length} held back: ${room.held.length === 1 ? 'it still carries' : 'they still carry'} a real value`}
            </span>
          )}
          . Agents see tokens like ⟦ORG_7⟧, never names; {owner
            ? <>in a chat, <span className="font-medium text-zinc-300">Real names</span> shows you their answers with the names — here, to you alone.</>
            : <>only the room's owner sees the names.</>}
          {copied && <span className="mt-1 block text-zinc-300">{copied}</span>}
          {error && <span role="alert" className="mt-1 block text-red-700 dark:text-red-300">{error}</span>}
        </p>
        {owner && (
          <button onClick={() => void again()} disabled={busy} className={quietBtn}
            title={`Copy ${room.codename} again, as it is now — after a new run, or tokens joined as one party`}>
            {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">Copy again</span>
          </button>
        )}
      </div>
    </div>
  )
}

/** What copying a data room did, for the person. */
function copySummary(res: KbRoomCopy): string {
  const held = res.held.length
    ? ` ${plural(res.held.length, 'file')} held back — still carrying a real value: ${res.held.slice(0, 3).join(', ')}${res.held.length > 3 ? ', …' : ''}.`
    : ''
  const tables = res.tables_made ? `, ${plural(res.tables_made, 'table')} made` : ''
  return `${plural(res.copied, 'file')} copied${tables}.${held}${res.warnings.length ? ` ${res.warnings.join(' ')}` : ''}`
}

/** The agents it is attached to, and the person's others to attach it to. */
function Agents({ kb, onChanged }: { kb: KnowledgeBase; onChanged: (kb: KnowledgeBase) => void }) {
  const processes = useProcessStore((s) => s.processes)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  // Just attached, and it suggests how to work: offered for that agent. ``review``: the list, open.
  const [offer, setOffer] = useState<{ slug: string; name: string } | null>(null)
  const [review, setReview] = useState<{ slug: string; name: string } | null>(null)
  const suggests = suggestedTotal(kb.suggestions) > 0
  const attached = kb.agents ?? []
  // Their agents that search it through one of their groups (detached from it there).
  const through = kb.through_groups ?? []
  const on = new Set([...attached, ...through].map((a) => a.slug))
  // Not a run's passing worker: it's gone when the run ends.
  const others = processes.filter((p) => !on.has(p.slug) && p.role !== 'worker')
    .sort((a, b) => a.name.localeCompare(b.name))

  const act = async (slug: string, attach: boolean) => {
    setBusy(slug)
    setError('')
    try {
      const res = attach ? await kbApi.attach(kb.id, slug) : await kbApi.detach(kb.id, slug)
      onChanged(res.kb)
      if (attach && 'attached' in res && res.attached && suggestedTotal(res.kb.suggestions) > 0) {
        setOffer({ slug, name: res.kb.agents?.find((a) => a.slug === slug)?.name ?? slug })
      } else if (!attach && offer?.slug === slug) {
        setOffer(null)
      }
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy('')
    }
  }

  return (
    <div className="mx-auto max-w-3xl px-4 py-5 wide:px-6">
      {error && <p role="alert" className="mb-3 rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">{error}</p>}
      {offer && kb.suggestions && (
        <div className="mb-4">
          <SuggestOffer kbName={kb.name} agentName={offer.name} suggestions={kb.suggestions}
            onReview={() => { setReview(offer); setOffer(null) }} onDismiss={() => setOffer(null)} />
        </div>
      )}
      <p className="fd-section-label mb-2">Attached to</p>
      {attached.length === 0 ? (
        <p className="rounded-2xl border border-dashed border-zinc-800 px-4 py-5 text-center text-sm text-zinc-500">
          {through.length ? 'No agent has it attached on its own.' : 'No agent searches it yet. Attach it to one below.'}
        </p>
      ) : (
        <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800 bg-zinc-900/40">
          {attached.map((a) => (
            <li key={a.slug} className="flex items-center gap-3 px-4 py-2.5">
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-violet-500/10 text-violet-600 dark:text-violet-400"><Bot className="h-4 w-4" /></span>
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-medium text-zinc-100">{a.name}</span>
                <span className="block text-[11px] text-zinc-500">Attached {ago(a.attached_at)} · searches it with its own documents</span>
              </span>
              {suggests && (
                <button onClick={() => setReview({ slug: a.slug, name: a.name })} className={quietBtn}
                  title={`Rules, skills and templates ${kb.name} suggests — pick the ones ${a.name} should go by`}>
                  <Sparkles className="h-3.5 w-3.5" /><span className="hidden sm:inline">Suggestions</span>
                </button>
              )}
              <button onClick={() => void act(a.slug, false)} disabled={!!busy} className={quietBtn} title={`${a.name} stops searching it from its next reply`}>
                {busy === a.slug ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Unlink className="h-3.5 w-3.5" />} Detach
              </button>
            </li>
          ))}
        </ul>
      )}
      {(through.length > 0 || (kb.groups?.length ?? 0) > 0) && (
        <>
          <p className="fd-section-label mt-6 mb-2 flex items-center gap-1.5"><Layers className="h-3.5 w-3.5" /> Through groups</p>
          {(kb.groups?.length ?? 0) > 0 && (
            <p className="mb-2 text-xs text-zinc-500">
              In {kb.groups!.map((g) => `“${g.name}”`).join(', ')} — {through.length
                ? 'the agents below search it with the rest of the group.' : 'no agent has the group attached yet.'}
            </p>
          )}
          {through.length > 0 && (
            <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800 bg-zinc-900/40">
              {through.map((a) => (
                <li key={a.slug} className="flex items-center gap-3 px-4 py-2.5">
                  <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-violet-500/10 text-violet-600 dark:text-violet-400"><Bot className="h-4 w-4" /></span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-sm font-medium text-zinc-100">{a.name}</span>
                    <span className="block truncate text-[11px] text-zinc-500">
                      Through {a.groups.map((g) => `“${g.name}”`).join(', ')}
                    </span>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
      <p className="fd-section-label mt-6 mb-2">Your other agents</p>
      {kb.via_group ? (
        <p className="rounded-2xl border border-dashed border-zinc-800 px-4 py-4 text-sm text-zinc-500">
          It reaches you through the group “{kb.via_group.name}”, shared with you: attach the group to an agent, and it
          searches this with the rest of the group.
        </p>
      ) : others.length === 0 ? (
        <p className="text-xs text-zinc-500">{processes.length ? 'All your agents search it.' : 'You have no agents yet.'}</p>
      ) : (
        <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800">
          {others.map((p) => (
            <li key={p.slug} className="flex items-center gap-3 px-4 py-2">
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-zinc-800 text-zinc-400"><Bot className="h-4 w-4" /></span>
              <span className="min-w-0 flex-1 truncate text-sm text-zinc-200">{p.name}</span>
              <button onClick={() => void act(p.slug, true)} disabled={!!busy} className={quietBtn}>
                {busy === p.slug ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Link2 className="h-3.5 w-3.5" />} Attach
              </button>
            </li>
          ))}
        </ul>
      )}
      {(kb.others ?? 0) > 0 && (
        <p className="mt-4 flex items-center gap-1.5 text-xs text-zinc-500">
          <Users className="h-3.5 w-3.5 shrink-0" />
          {(kb.access ?? 'owner') === 'owner'
            ? `${plural(kb.others ?? 0, 'agent')} of people you shared it with search it too.`
            : `${plural(kb.others ?? 0, 'other agent')} search it too: its owner's, and others it is shared with.`}
        </p>
      )}
      <p className="mt-4 text-[11px] leading-relaxed text-zinc-500">
        An agent searches what is attached to it from its next reply — its facts come with the messages they bear on — and stops the moment it is detached. Its own documents and setup stay as they are.
      </p>
      {review && <KbSuggestionsDialog kb={kb} agent={review} onClose={() => setReview(null)} />}
    </div>
  )
}

/** Its tables, what it keeps as suggestions, and who read it. */
function More({ kb }: { kb: KnowledgeBase }) {
  const tables = kb.tables ?? []
  const s = kb.suggestions
  const suggested: [string, number][] = s ? [
    ['rule', s.rules], ['skill', s.intents], ['ask-you-first item', s.escalation], ['template', s.templates],
  ] : []
  const anySuggested = suggested.some(([, n]) => n > 0)
  return (
    <div className="mx-auto max-w-3xl space-y-6 px-4 py-5 wide:px-6">
      <section>
        <p className="fd-section-label mb-2 flex items-center gap-1.5"><Table2 className="h-3.5 w-3.5" /> Tables</p>
        {tables.length === 0 ? (
          <p className="text-xs text-zinc-500">None — its spreadsheets’ sheets become tables here.</p>
        ) : (
          <ul className="divide-y divide-zinc-800 rounded-2xl border border-zinc-800">
            {tables.map((t) => (
              <li key={t.name} className="flex items-center gap-3 px-4 py-2 text-sm">
                <Table2 className="h-4 w-4 shrink-0 text-cyan-600 dark:text-cyan-400" />
                <span className="min-w-0 flex-1 truncate font-mono text-xs text-zinc-200" title={`kb:${t.name}`}>
                  <span className="text-zinc-500">kb:</span>{t.name}
                </span>
                <span className="hidden min-w-0 truncate text-xs text-zinc-500 sm:block">{t.doc}{t.sheet ? ` › ${t.sheet}` : ''}</span>
                <span className="shrink-0 text-xs tabular-nums text-zinc-500">{plural(t.rows, 'row')}</span>
              </li>
            ))}
          </ul>
        )}
        {tables.length > 0 && (
          <p className="mt-2 text-xs leading-relaxed text-zinc-500">
            The agents it is attached to query these with their datastore, by these names — for exact values
            such as prices and codes. They read them only: nothing an agent does changes them.
          </p>
        )}
      </section>
      <section>
        <p className="fd-section-label mb-2 flex items-center gap-1.5"><Check className="h-3.5 w-3.5" /> Suggestions</p>
        <p className="text-xs leading-relaxed text-zinc-500">
          {anySuggested
            ? <>Found in its documents: {suggested.filter(([, n]) => n > 0).map(([w, n]) => plural(n, w)).join(', ')}. They are kept with it for the agents you attach it to — none is given to an agent on its own: pick them for one under Agents → Suggestions.</>
            : 'How to work — rules, skills, templates — found in its documents is kept here as suggestions. None yet.'}
        </p>
      </section>
      <section>
        <p className="fd-section-label mb-2">Read by</p>
        <p className="text-xs text-zinc-500">{kb.model ? `${kb.model}, the last time documents were read into it.` : 'Nothing read into it yet.'}</p>
      </section>
    </div>
  )
}

// ── An agent's knowledge bases (its Materials) ────────────────────────

/** The knowledge bases attached to an agent, as a row of chips: detach one, or attach more
 *  (KbPicker, over the panel this sits in — which must be ``relative``). */
export function AgentBases({ agent, onShared }: {
  agent: { slug: string; name: string }
  /** Its knowledge moved into a knowledge base ("Share as a knowledge base"): its own documents are gone. */
  onShared?: () => void
}) {
  const [bases, setBases] = useState<KnowledgeBase[] | null>(null)
  const [groups, setGroups] = useState<KbGroup[]>([])
  // Past the most an agent searches (a group shared with the person grew): the ones it doesn't.
  const [leftOut, setLeftOut] = useState<string[]>([])
  const [picking, setPicking] = useState(false)
  const [sharing, setSharing] = useState(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let live = true
    kbApi.forAgent(agent.slug)
      .then((r) => { if (live) { setBases(r.bases); setGroups(r.groups ?? []); setLeftOut(r.left_out ?? []); setError('') } })
      .catch((e) => { if (live) setError(message(e)) })
    return () => { live = false }
  }, [agent.slug, tick])

  const detach = async (b: { id: string }, group = false) => {
    setBusy(b.id)
    try {
      if (group) {
        await kbGroupsApi.detach(b.id, agent.slug)
        setGroups((prev) => prev.filter((x) => x.id !== b.id))
      } else {
        await kbApi.detach(b.id, agent.slug)
        setBases((prev) => (prev ?? []).filter((x) => x.id !== b.id))
      }
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy('')
    }
  }

  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-zinc-800 px-4 py-2 wide:px-5">
        <span className="mr-1 flex items-center gap-1.5 text-xs text-zinc-500"><BookMarked className="h-3.5 w-3.5" /> Knowledge bases</span>
        {bases === null && !error && <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-500" />}
        {bases?.length === 0 && groups.length === 0 && <span className="text-xs text-zinc-600">none attached</span>}
        {groups.map((g) => (
          <span key={g.id} className="inline-flex max-w-[16rem] items-center gap-1 rounded-full border border-violet-500/30 py-0.5 pl-2 pr-1 text-xs text-violet-700 dark:text-violet-300"
            title={`The group ${g.name}${g.access === 'view' ? `, ${g.owner_name || 'someone'}'s` : ''}: ${groupReached(g).map((b) => b.name).join(', ') || 'nothing in it yet'} — ${agent.name} searches every knowledge base in it${g.access === 'view' ? ' shared with you' : ''}`}>
            <Layers className="h-3 w-3 shrink-0" />
            <span className="truncate">{g.name}</span>
            <span className="shrink-0 text-[10px] text-violet-600/70 dark:text-violet-300/60">{groupReached(g).length}</span>
            <button onClick={() => void detach(g, true)} disabled={!!busy} aria-label={`Detach the group ${g.name}`} title={`Detach the group — ${agent.name} stops searching its knowledge bases through it`}
              className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full hover:bg-violet-500/20 disabled:opacity-50">
              {busy === g.id ? <Loader2 className="h-3 w-3 animate-spin" /> : <X className="h-3 w-3" />}
            </button>
          </span>
        ))}
        {bases?.map((b) => (
          <span key={b.id} className="inline-flex max-w-[16rem] items-center gap-1 rounded-full bg-violet-500/10 py-0.5 pl-2.5 pr-1 text-xs text-violet-700 dark:text-violet-300"
            title={`${b.name} — ${plural(b.docs, 'document')}${shared(b) ? `, ${b.owner_name || 'someone'}'s` : ''}; ${agent.name} searches it with its own`}>
            <span className="truncate">{b.name}</span>
            <span className="shrink-0 text-[10px] text-violet-600/70 dark:text-violet-300/60">{b.docs}</span>
            <button onClick={() => void detach(b)} disabled={!!busy} aria-label={`Detach ${b.name}`} title={`Detach — ${agent.name} stops searching it`}
              className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full hover:bg-violet-500/20 disabled:opacity-50">
              {busy === b.id ? <Loader2 className="h-3 w-3 animate-spin" /> : <X className="h-3 w-3" />}
            </button>
          </span>
        ))}
        <button onClick={() => setPicking(true)}
          className="inline-flex items-center gap-1 rounded-full border border-dashed border-zinc-700 px-2.5 py-0.5 text-xs text-zinc-400 transition-colors hover:border-violet-500/50 hover:text-zinc-100">
          <Plus className="h-3 w-3" /> Attach
        </button>
        {leftOut.length > 0 && (
          <span className="inline-flex items-center gap-1 text-xs text-amber-700 dark:text-amber-300"
            title={`${agent.name} reaches more knowledge bases than it searches. Not searched: ${leftOut.join(', ')}. Detach some to choose which.`}>
            <AlertTriangle className="h-3 w-3 shrink-0" /> {plural(leftOut.length, 'knowledge base')} not searched
          </span>
        )}
        {error && <span role="alert" className="text-xs text-red-600 dark:text-red-400">{error}</span>}
        <button onClick={() => setSharing(true)}
          title={`Move ${agent.name}'s documents into a knowledge base, attached back to it — for other agents too`}
          className="ml-auto inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs text-zinc-400 transition-colors hover:bg-zinc-800/60 hover:text-zinc-100">
          <Share2 className="h-3 w-3" /> Share as a knowledge base
        </button>
      </div>
      {picking && <KbPicker agent={agent} onBack={() => { setPicking(false); setTick((n) => n + 1) }} />}
      {sharing && (
        <ShareAsKbDialog agent={agent} onClose={() => setSharing(false)}
          onDone={() => { setTick((n) => n + 1); onShared?.() }} />
      )}
    </>
  )
}

// ── Small parts ───────────────────────────────────────────────────────

function Centered({ children }: { children: ReactNode }) {
  return <div className="flex h-full min-h-[16rem] flex-col items-center justify-center gap-3 px-6 text-center">{children}</div>
}
