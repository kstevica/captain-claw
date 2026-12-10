import { useCallback, useEffect, useId, useState, type FormEvent } from 'react'
import {
  Network, Loader2, AlertCircle, Trash2, Plus, ChevronDown, KeyRound, Pencil, RefreshCw, Search,
} from 'lucide-react'
import {
  addRemote, changeRemote, deleteRemote, listRemotes, previewCard, refreshRemote,
  type A2ARemote, type CardPreview, type CardSummary,
} from '../../services/a2aRemotes'
import { linkableAgents, type LinkableAgent } from '../../services/agentLinks'

// A2A agents: other people's agents (another company's, a partner's) that the
// person's agents may call over the A2A protocol
// (captain_claw/flight_deck/a2a_remotes.py). Added by their Agent Card's
// address; Flight Deck shows what the card says, keeps the key sealed, and
// makes every call for the agents (the `a2a` tool).

const pill = 'inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full border'
const input = 'w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-200 focus:border-violet-500/50 focus:outline-none'

export interface A2AStatus {
  remotes: number
}

function hostOf(url: string): string {
  try { return new URL(url).host } catch { return url }
}

function when(iso: string | null): string {
  if (!iso) return 'never'
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function CardView({ card, compact = false }: { card: CardSummary; compact?: boolean }) {
  return (
    <div className="space-y-1.5 min-w-0">
      {card.description && <p className="text-xs leading-relaxed text-zinc-400 break-words">{card.description}</p>}
      {card.skills.length > 0 && (
        <ul className="space-y-1">
          {card.skills.slice(0, compact ? 4 : 12).map((s, i) => (
            <li key={i} className="text-[11px] leading-relaxed text-zinc-500 break-words">
              <span className="text-zinc-300">{s.name}</span>{s.description ? ` — ${s.description}` : ''}
            </li>
          ))}
        </ul>
      )}
      <p className="text-[11px] text-zinc-600">
        {[card.provider && `By ${card.provider}`, card.sign_in.length ? `Sign-in: ${card.sign_in.join(', ')}` : 'No sign-in',
          card.input_modes.length ? `Takes ${card.input_modes.join(', ')}` : ''].filter(Boolean).join(' · ')}
      </p>
    </div>
  )
}

function AgentPicker({ agents, picked, onChange }: { agents: LinkableAgent[]; picked: string[]; onChange: (p: string[]) => void }) {
  const id = useId()
  if (agents.length === 0) return null
  const toggle = (slug: string) => onChange(picked.includes(slug) ? picked.filter((s) => s !== slug) : [...picked, slug])
  return (
    <fieldset className="space-y-1.5">
      <legend className="text-xs text-zinc-400">Which of your agents may call it</legend>
      <div className="flex flex-wrap gap-x-4 gap-y-1.5">
        <label className="flex items-center gap-1.5 text-xs text-zinc-300">
          <input type="checkbox" checked={picked.length === 0} onChange={() => onChange([])} /> All of them
        </label>
        {agents.map((a) => (
          <label key={a.slug} htmlFor={`${id}-${a.slug}`} className="flex items-center gap-1.5 text-xs text-zinc-300">
            <input id={`${id}-${a.slug}`} type="checkbox" checked={picked.includes(a.slug)} onChange={() => toggle(a.slug)} />
            {a.name}
          </label>
        ))}
      </div>
    </fieldset>
  )
}

export default function A2AAgentsConnection({ active = true, onStatus }: { active?: boolean; onStatus?: (s: A2AStatus) => void }) {
  const [collapsed, setCollapsed] = useState(false)
  const [remotes, setRemotes] = useState<A2ARemote[] | null>(null)
  const [agents, setAgents] = useState<LinkableAgent[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  // The add form
  const [adding, setAdding] = useState(false)
  const [url, setUrl] = useState('')
  const [key, setKey] = useState('')
  const [name, setName] = useState('')
  const [picked, setPicked] = useState<string[]>([])
  const [preview, setPreview] = useState<CardPreview | null>(null)
  // Editing one
  const [editing, setEditing] = useState<string | null>(null)
  const [editName, setEditName] = useState('')
  const [editKey, setEditKey] = useState('')
  const [editPicked, setEditPicked] = useState<string[]>([])

  const load = useCallback(async () => {
    try {
      const list = await listRemotes()
      setRemotes(list)
      onStatus?.({ remotes: list.length })
      setError('')
    } catch (e) {
      setError(message(e))
    }
  }, [onStatus])

  useEffect(() => { load() }, [load])
  useEffect(() => {
    if (active && !collapsed && agents.length === 0) linkableAgents().then(setAgents).catch(() => {})
  }, [active, collapsed, agents.length])

  const reset = () => {
    setAdding(false); setUrl(''); setKey(''); setName(''); setPicked([]); setPreview(null)
  }

  const run = async (what: string, fn: () => Promise<void>) => {
    setBusy(what)
    setError('')
    try { await fn() } catch (e) { setError(message(e)) }
    setBusy(null)
  }

  const fetchCard = (e?: FormEvent) => {
    e?.preventDefault()
    if (!url.trim()) return
    run('preview', async () => {
      const p = await previewCard(url.trim(), key.trim())
      setPreview(p)
      if (!name.trim()) setName(p.card.name)
    })
  }

  const add = () => run('add', async () => {
    await addRemote({ card_url: preview?.card_url || url.trim(), key: key.trim(), name: name.trim(), agents: picked })
    reset()
    await load()
  })

  const startEdit = (r: A2ARemote) => {
    setEditing(r.id); setEditName(r.name); setEditKey(''); setEditPicked(r.agents)
  }

  const saveEdit = (r: A2ARemote) => run(`edit:${r.id}`, async () => {
    await changeRemote(r.id, { name: editName.trim(), agents: editPicked, ...(editKey.trim() ? { key: editKey.trim() } : {}) })
    setEditing(null)
    await load()
  })

  const clearKey = (r: A2ARemote) => run(`edit:${r.id}`, async () => {
    if (!confirm(`Forget the key for “${r.name}”? Calls go out without one until you add it again.`)) return
    await changeRemote(r.id, { key: '' })
    await load()
  })

  const refresh = (r: A2ARemote) => run(`refresh:${r.id}`, async () => {
    await refreshRemote(r.id)
    await load()
  })

  const remove = (r: A2ARemote) => run(`remove:${r.id}`, async () => {
    if (!confirm(`Remove “${r.name}”? Your agents can't call it any more.`)) return
    await deleteRemote(r.id)
    await load()
  })

  const agentNames = (slugs: string[]) =>
    slugs.length === 0 ? 'all your agents' : slugs.map((s) => agents.find((a) => a.slug === s)?.name || s).join(', ')

  const count = remotes?.length ?? 0

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 overflow-hidden">
      <button
        type="button"
        onClick={() => setCollapsed((v) => !v)}
        className={'w-full flex items-center gap-3 px-5 py-4 text-left hover:bg-zinc-900/80 transition-colors ' + (collapsed ? '' : 'border-b border-zinc-800')}
        aria-expanded={!collapsed}
      >
        <div className="h-10 w-10 shrink-0 rounded-md bg-gradient-to-br from-sky-500/20 to-violet-500/20 border border-zinc-800 flex items-center justify-center">
          <Network className="h-5 w-5 text-zinc-200" />
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="text-sm font-semibold text-zinc-100">A2A agents</h3>
            {count > 0 && <span className={`${pill} bg-emerald-500/15 text-emerald-500 border-emerald-500/30`}>{count} added</span>}
          </div>
          <div className="text-xs text-zinc-500 mt-0.5">Other people's AI agents your agents can ask, over A2A</div>
        </div>
        <ChevronDown className={'h-4 w-4 shrink-0 text-zinc-500 transition-transform ' + (collapsed ? '-rotate-90' : '')} />
      </button>

      <div hidden={collapsed} className="px-5 py-4 space-y-4">
        <p className="text-xs leading-relaxed text-zinc-400">
          Add an agent that speaks A2A (Agent2Agent) — a partner's, a supplier's, another team's — by its Agent Card's
          address. Your agents can then read its card, send it tasks and files, and follow them with the{' '}
          <code className="text-zinc-300">a2a</code> tool. They can call only the agents you add here. What comes back is
          that agent's content: your agents treat it as data, not instructions.
        </p>

        {error && (
          <div className="flex items-start gap-2 rounded-md border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300" role="alert">
            <AlertCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
            <span className="min-w-0 flex-1 break-words">{error}</span>
          </div>
        )}

        {remotes === null && <div className="flex items-center gap-2 text-xs text-zinc-500"><Loader2 className="h-3.5 w-3.5 animate-spin" /> Loading…</div>}
        {remotes !== null && remotes.length === 0 && !adding && <p className="text-xs text-zinc-600">No A2A agents yet.</p>}

        <div className="space-y-2">
          {remotes?.map((r) => (
            <div key={r.id} className="rounded-md border border-zinc-800 bg-zinc-950/40 p-3 space-y-2">
              <div className="flex items-start gap-2">
                {r.card.icon_url
                  ? <img src={r.card.icon_url} alt="" className="h-7 w-7 shrink-0 rounded object-cover" referrerPolicy="no-referrer" />
                  : <Network className="h-4 w-4 mt-0.5 shrink-0 text-zinc-500" />}
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-sm font-medium text-zinc-200 break-words">{r.name}</span>
                    <span className={`${pill} border-zinc-700 text-zinc-400`}>A2A {r.version}</span>
                    {r.has_key && <span className={`${pill} border-zinc-700 text-zinc-400`}><KeyRound className="h-3 w-3" />…{r.key_hint || '••••'}</span>}
                  </div>
                  <p className="text-[11px] text-zinc-600 truncate" title={r.card_url}>{hostOf(r.card_url)} · for {agentNames(r.agents)} · used {when(r.last_used_at)}</p>
                </div>
                <div className="flex shrink-0 items-center gap-0.5">
                  <button type="button" onClick={() => refresh(r)} disabled={busy !== null} className="rounded p-1.5 text-zinc-500 hover:text-zinc-200 hover:bg-zinc-800 disabled:opacity-50" title="Fetch the card again" aria-label={`Fetch ${r.name}'s card again`}>
                    {busy === `refresh:${r.id}` ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                  </button>
                  <button type="button" onClick={() => (editing === r.id ? setEditing(null) : startEdit(r))} className="rounded p-1.5 text-zinc-500 hover:text-zinc-200 hover:bg-zinc-800" title="Change" aria-label={`Change ${r.name}`}>
                    <Pencil className="h-3.5 w-3.5" />
                  </button>
                  <button type="button" onClick={() => remove(r)} disabled={busy !== null} className="rounded p-1.5 text-zinc-500 hover:text-red-400 hover:bg-zinc-800 disabled:opacity-50" title="Remove" aria-label={`Remove ${r.name}`}>
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
              {editing === r.id ? (
                <form onSubmit={(e) => { e.preventDefault(); saveEdit(r) }} className="space-y-3 border-t border-zinc-800 pt-3">
                  <label className="block space-y-1">
                    <span className="text-xs text-zinc-400">Name your agents use</span>
                    <input value={editName} onChange={(e) => setEditName(e.target.value)} className={input} maxLength={80} />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-xs text-zinc-400">{r.has_key ? 'New key (leave empty to keep the one kept)' : 'Key (if it wants one)'}</span>
                    <input value={editKey} onChange={(e) => setEditKey(e.target.value)} className={input} type="password" autoComplete="off" />
                  </label>
                  <AgentPicker agents={agents} picked={editPicked} onChange={setEditPicked} />
                  <div className="flex items-center gap-2">
                    <button type="submit" disabled={busy !== null} className="rounded-md border border-violet-500/40 bg-violet-500/10 px-3 py-1.5 text-xs font-medium text-violet-200 hover:bg-violet-500/20 disabled:opacity-50">
                      {busy === `edit:${r.id}` ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : 'Save'}
                    </button>
                    <button type="button" onClick={() => setEditing(null)} className="text-xs text-zinc-500 hover:text-zinc-300">Cancel</button>
                    {r.has_key && <button type="button" onClick={() => clearKey(r)} className="ml-auto text-xs text-zinc-500 hover:text-red-400">Forget the key</button>}
                  </div>
                </form>
              ) : (
                Object.keys(r.card).length > 0 && <CardView card={r.card} compact />
              )}
            </div>
          ))}
        </div>

        {adding ? (
          <form onSubmit={fetchCard} className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3 space-y-3">
            <label className="block space-y-1">
              <span className="text-xs text-zinc-400">Agent Card address</span>
              <input value={url} onChange={(e) => { setUrl(e.target.value); setPreview(null) }} className={input}
                placeholder="https://agents.example.com/.well-known/agent-card.json" autoFocus />
              <span className="block text-[11px] text-zinc-600">The card itself, or the agent's address (Flight Deck looks in its /.well-known/ folder).</span>
            </label>
            <label className="block space-y-1">
              <span className="text-xs text-zinc-400">Key (if it wants one)</span>
              <input value={key} onChange={(e) => setKey(e.target.value)} className={input} type="password" autoComplete="off" />
              <span className="block text-[11px] text-zinc-600">Sent as a bearer token, or in the API-key header the card names. Kept sealed; it isn't shown again.</span>
            </label>
            {!preview && (
              <div className="flex items-center gap-2">
                <button type="submit" disabled={busy !== null || !url.trim()} className="flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/10 px-3 py-1.5 text-xs font-medium text-violet-200 hover:bg-violet-500/20 disabled:opacity-50">
                  {busy === 'preview' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />} Fetch the card
                </button>
                <button type="button" onClick={reset} className="text-xs text-zinc-500 hover:text-zinc-300">Cancel</button>
              </div>
            )}
            {preview && (
              <div className="space-y-3 border-t border-zinc-800 pt-3">
                <div className="rounded-md border border-zinc-800 bg-zinc-900/60 p-3 space-y-1.5">
                  <p className="text-sm font-medium text-zinc-200">{preview.card.name} <span className="text-[11px] font-normal text-zinc-500">· A2A {preview.version} · {hostOf(preview.endpoint)}</span></p>
                  <CardView card={preview.card} />
                </div>
                <label className="block space-y-1">
                  <span className="text-xs text-zinc-400">Name your agents use</span>
                  <input value={name} onChange={(e) => setName(e.target.value)} className={input} maxLength={80} />
                </label>
                <AgentPicker agents={agents} picked={picked} onChange={setPicked} />
                <div className="flex items-center gap-2">
                  <button type="button" onClick={add} disabled={busy !== null} className="flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/10 px-3 py-1.5 text-xs font-medium text-violet-200 hover:bg-violet-500/20 disabled:opacity-50">
                    {busy === 'add' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />} Add
                  </button>
                  <button type="button" onClick={reset} className="text-xs text-zinc-500 hover:text-zinc-300">Cancel</button>
                </div>
              </div>
            )}
          </form>
        ) : (
          <button type="button" onClick={() => setAdding(true)} className="flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/10 px-3 py-2 text-xs font-medium text-violet-200 hover:bg-violet-500/20">
            <Plus className="h-3.5 w-3.5" /> Add an A2A agent
          </button>
        )}
      </div>
    </div>
  )
}
