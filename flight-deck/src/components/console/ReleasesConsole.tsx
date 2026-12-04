import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  Bot, Check, ChevronDown, ChevronRight, Copy, FileUp, History, Info, PackageCheck, RefreshCw, RotateCcw, ShieldCheck,
  Trash2, Upload,
} from 'lucide-react'
import { AgentFilesSigning } from '../layout/AgentBackupsDialog'
import {
  installRelease, makeCurrent, releasesOverview, removeVersion,
  type InstallResult, type PointResult, type ReleaseVersion, type ReleasesOverview, type ServedAgentReleases,
} from '../../services/serving'
import { Page, PageHeader, Card, Button, Notice, Pill, Dialog, Sheet, EmptyState, Switch, Field, inputCls } from './parts'
import { unixAgo } from './format'

// Releases, on a serving deck (serving_releases.py): each served agent's
// versions, made from releases exported and signed on the dev deck. An admin
// installs one, makes it current — users running now move at their first
// quiet moment, the rest as they start — rolls back by making an older one
// current, and removes versions no one runs. Releases come only from decks
// this one trusts: the card at the bottom.

const AGENT_RE = /^[a-z0-9][a-z0-9-]{0,63}$/   // serving_deck._AGENT_RE

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))
const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`
const when = (sec: number | null | undefined) => (sec ? new Date(sec * 1000).toLocaleString() : '')

// What a template holds (build_template's parts), in words.
const PART: Record<string, string> = {
  personality: 'personality', cognitive_mode: 'how it thinks', mrav_mode: 'small-model mode', nano_mode: 'nano mode',
  instructions: 'instructions', lessons: 'lessons', skills: 'skills', reflections: 'reflection',
  knowledge: 'documents', insights: 'insights', playbooks: 'playbooks',
}

function contentsWords(contents: Record<string, number> | null | undefined): string {
  return Object.entries(contents || {})
    .filter(([, n]) => n > 0)
    .map(([k, n]) => (n > 1 || ['skills', 'knowledge', 'insights', 'playbooks'].includes(k) ? `${PART[k] ?? k} ${n}` : PART[k] ?? k))
    .join(' · ')
}

/** "3 running now move at their first quiet moment; 2 move when they next start." */
function moveWords(running: number, notRunning: number): string {
  const parts = [
    running ? `${plural(running, 'user')} running now move${running === 1 ? 's' : ''} at their first quiet moment` : '',
    notRunning ? `${plural(notRunning, 'user')} asleep or stopped move${notRunning === 1 ? 's' : ''} when they next start` : '',
  ].filter(Boolean)
  return parts.length ? `${parts.join('; ')}.` : 'No user runs another version.'
}

type Confirm = { kind: 'current' | 'remove'; agent: ServedAgentReleases; v: ReleaseVersion }

export function ReleasesConsole() {
  const [data, setData] = useState<ReleasesOverview | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [done, setDone] = useState<ReactNode>(null)
  const [installing, setInstalling] = useState(false)
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const [details, setDetails] = useState<{ agent: string; v: ReleaseVersion } | null>(null)
  const [busy, setBusy] = useState(false)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setData(await releasesOverview())
      setError('')
    } catch (e) {
      setError(message(e))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const run = async (go: () => Promise<ReactNode>) => {
    setBusy(true)
    setError('')
    setDone(null)
    try {
      setDone(await go())
      setConfirm(null)
      await load()
    } catch (e) {
      setError(message(e))
      setConfirm(null)
    } finally {
      setBusy(false)
    }
  }

  const pointed = (r: PointResult) => r.changed
    ? `${r.agent} now runs ${r.current}${r.previous ? ` (was ${r.previous})` : ''}. ${moveWords(r.running, r.not_running)}`
    : `${r.current} already was the current version of ${r.agent}.`

  const agents = data?.agents ?? []
  return (
    <Page>
      <PageHeader
        icon={PackageCheck}
        title="Releases"
        description={<>
          Each agent this deck serves runs one version, made from a release exported and signed on the dev deck.
          Install a release, then make it current: users running now move at their first quiet moment, the rest
          when they next start. Rolling back is making an older version current.
        </>}
        actions={<>
          <Button icon={RefreshCw} busy={loading && !!data} onClick={() => void load()}>Refresh</Button>
          <Button variant="primary" icon={Upload} onClick={() => setInstalling(true)}>Install a release</Button>
        </>}
      />

      {data && (
        <p className="text-xs text-zinc-500">
          This deck runs Captain {data.deck.captain_version || 'of an unknown version'}. A release made on a newer
          Captain can't be made current until the deck is updated.
        </p>
      )}
      {error && <Notice tone="red">{error}</Notice>}
      {done && !error && <Notice tone="emerald">{done}</Notice>}
      {!data && loading && <p className="text-sm text-zinc-500">Loading…</p>}

      {data && agents.length === 0 && (
        <EmptyState icon={PackageCheck} title="No releases yet">
          Export the agent on the dev deck with who it is, its onboarding and what it learned — nothing else — then
          install the file here. This deck takes files signed by itself or a deck it trusts (below).
        </EmptyState>
      )}

      {agents.map((a) => (
        <AgentReleases
          key={a.agent}
          entry={a}
          onCurrent={(v) => setConfirm({ kind: 'current', agent: a, v })}
          onRemove={(v) => setConfirm({ kind: 'remove', agent: a, v })}
          onDetails={(v) => setDetails({ agent: a.agent, v })}
        />
      ))}

      <Card icon={ShieldCheck} title="Trusted decks"
        hint="A release must be signed by this deck or one it trusts. Add the dev deck's fingerprint (its Settings → Agent files) here.">
        <AgentFilesSigning />
      </Card>

      {installing && (
        <InstallSheet
          agents={agents}
          onClose={() => setInstalling(false)}
          onInstalled={(r) => {
            setInstalling(false)
            setError('')
            setDone(<InstalledNote result={r} pointed={pointed} />)
            void load()
          }}
        />
      )}

      {confirm && <ConfirmDialog confirm={confirm} busy={busy} onClose={() => setConfirm(null)}
        onConfirm={() => void run(async () => {
          const { kind, agent, v } = confirm
          if (kind === 'current') return pointed(await makeCurrent(agent.agent, v.version))
          const r = await removeVersion(agent.agent, v.version)
          return `Removed ${r.removed}.${r.moved ? ` ${plural(r.moved, 'user')} recorded on it now ${r.moved === 1 ? 'is' : 'are'} on ${agent.current}.` : ''}`
        })} />}

      {details && <DetailsSheet agent={details.agent} v={details.v} onClose={() => setDetails(null)} />}
    </Page>
  )
}

function InstalledNote({ result: r, pointed }: { result: InstallResult; pointed: (p: PointResult) => string }) {
  const [copied, setCopied] = useState(false)
  return (
    <div className="space-y-1">
      <p>{r.installed ? `Installed ${r.version} of ${r.agent}.` : `${r.version} of ${r.agent} was already here: nothing changed.`}
        {r.pointed && ('error' in r.pointed
          ? ` It isn't current: ${r.pointed.error}`
          : ` ${pointed(r.pointed)}`)}</p>
      <p className="flex flex-wrap items-center gap-2 text-xs">
        Its sha256, for installing the very same file on the next deck:
        <code className="break-all">{r.sha256}</code>
        <button className="rounded p-1 hover:bg-emerald-500/10" aria-label="Copy the sha256"
          onClick={() => { void navigator.clipboard?.writeText(r.sha256); setCopied(true); setTimeout(() => setCopied(false), 1500) }}>
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
        </button>
      </p>
    </div>
  )
}

function AgentReleases({ entry, onCurrent, onRemove, onDetails }: {
  entry: ServedAgentReleases
  onCurrent: (v: ReleaseVersion) => void
  onRemove: (v: ReleaseVersion) => void
  onDetails: (v: ReleaseVersion) => void
}) {
  const [allHistory, setAllHistory] = useState(false)
  const { agent, current, versions, history } = entry
  const users = versions.reduce((n, v) => n + v.users, 0)
  const running = versions.reduce((n, v) => n + v.running, 0)
  const currentAt = versions.findIndex((v) => v.current)
  const shownHistory = allHistory ? history : history.slice(0, 3)

  return (
    <Card
      icon={Bot}
      title={agent}
      hint={current
        ? `Current: ${current} · ${plural(users, 'user')}, ${running} running`
        : 'No current version: make one current, or new users can\'t start'}
      bodyClassName="p-0"
    >
      <ul className="divide-y divide-zinc-800/80">
        {versions.map((v, i) => {
          // Installed before the current one: making it current is a rollback.
          const older = currentAt >= 0 && i > currentAt
          return (
            <li key={v.version} className="flex flex-col gap-3 px-5 py-4 wide:flex-row wide:items-center">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <button onClick={() => onDetails(v)} className="font-mono text-sm text-zinc-100 hover:text-violet-600 dark:hover:text-violet-300"
                    title="What it is: its file, who signed it, what it holds">{v.version}</button>
                  {v.current && <Pill tone="emerald" icon={Check}>Current</Pill>}
                  {v.package && <Pill tone="zinc">{v.package.name || 'Package'} v{v.package.version}</Pill>}
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-zinc-500">
                  {[
                    v.made ? `made ${unixAgo(v.made)}` : '',
                    v.captain_version ? `on Captain ${v.captain_version}` : '',
                    v.signed_by ? `signed by ${v.signed_by.own ? 'this deck' : v.signed_by.deck || 'a trusted deck'}` : 'placed by hand',
                    v.installed_at ? `installed ${unixAgo(v.installed_at)}` : '',
                  ].filter(Boolean).join(' · ')}
                </p>
              </div>
              <div className="shrink-0 text-xs tabular-nums text-zinc-400 wide:w-36 wide:text-right">
                {plural(v.users, 'user')}{v.running ? <span className="text-emerald-600 dark:text-emerald-400"> · {v.running} running</span> : ''}
              </div>
              <div className="flex shrink-0 flex-wrap gap-2 wide:w-72 wide:flex-nowrap wide:justify-end">
                {!v.current && (
                  <Button icon={older ? RotateCcw : Check} onClick={() => onCurrent(v)}>
                    {older ? 'Roll back to this' : 'Make current'}
                  </Button>
                )}
                <Button variant="ghost" icon={Info} onClick={() => onDetails(v)} aria-label={`What ${v.version} is`} title="Details" />
                {!v.current && (
                  <Button variant="danger" icon={Trash2} disabled={v.running > 0 || !current} onClick={() => onRemove(v)}
                    aria-label={`Remove ${v.version}`}
                    title={v.running > 0 ? `${plural(v.running, 'user')} still run it; they move at their first quiet moment`
                      : !current ? 'Make a version current first' : 'Remove it'} />
                )}
              </div>
            </li>
          )
        })}
      </ul>
      {history.length > 0 && (
        <div className="border-t border-zinc-800/80 px-5 py-4">
          <h3 className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-zinc-400"><History className="h-3.5 w-3.5" />Changes</h3>
          <ul className="space-y-1">
            {shownHistory.map((h) => (
              <li key={`${h.at}-${h.to}`} className="text-xs text-zinc-500">
                <span className="text-zinc-300">{h.by_name || 'An admin'}</span> made <span className="font-mono">{h.to}</span> current
                {h.from ? <> (was <span className="font-mono">{h.from}</span>)</> : ''} · {unixAgo(h.at)}
              </li>
            ))}
          </ul>
          {history.length > 3 && (
            <button onClick={() => setAllHistory((x) => !x)} aria-expanded={allHistory}
              className="mt-2 flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-300">
              {allHistory ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
              {allHistory ? 'Fewer' : `All ${history.length} changes`}
            </button>
          )}
        </div>
      )}
    </Card>
  )
}

function ConfirmDialog({ confirm, busy, onClose, onConfirm }: {
  confirm: Confirm; busy: boolean; onClose: () => void; onConfirm: () => void
}) {
  const { kind, agent, v } = confirm
  const others = agent.versions.filter((x) => x.version !== v.version)
  const running = others.reduce((n, x) => n + x.running, 0)
  const notRunning = others.reduce((n, x) => n + x.users - x.running, 0)
  const at = agent.versions.findIndex((x) => x.version === v.version)
  const currentAt = agent.versions.findIndex((x) => x.current)
  const rollback = currentAt >= 0 && at > currentAt

  if (kind === 'remove') {
    const asleep = v.users - v.running
    return (
      <Dialog title={`Remove ${v.version}?`} icon={Trash2} onClose={onClose}
        footer={<>
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="danger" icon={Trash2} busy={busy} onClick={onConfirm}>Remove</Button>
        </>}>
        <div className="space-y-2 text-sm text-zinc-400">
          <p>Its files leave this deck.{asleep ? ` ${plural(asleep, 'user')} recorded on it, none running, move to ${agent.current}.` : ''}</p>
          <p>Installing the same file with the same profile again brings it back as the same version.</p>
        </div>
      </Dialog>
    )
  }
  return (
    <Dialog title={rollback ? `Roll ${agent.agent} back to ${v.version}?` : `Make ${v.version} current?`}
      icon={rollback ? RotateCcw : PackageCheck} onClose={onClose}
      footer={<>
        <Button variant="ghost" onClick={onClose}>Cancel</Button>
        <Button variant="primary" icon={rollback ? RotateCcw : Check} busy={busy} onClick={onConfirm}>
          {rollback ? 'Roll back' : 'Make current'}
        </Button>
      </>}>
      <div className="space-y-2 text-sm text-zinc-400">
        <p>Every user of {agent.agent} moves to {v.version}, and new users start on it. {moveWords(running, notRunning)}</p>
        {v.captain_version && <p className="text-xs text-zinc-500">It was made on Captain {v.captain_version}.</p>}
      </div>
    </Dialog>
  )
}

function DetailsSheet({ agent, v, onClose }: { agent: string; v: ReleaseVersion; onClose: () => void }) {
  const [copied, setCopied] = useState(false)
  const rows: [string, ReactNode][] = [
    ['Version', <span className="font-mono">{v.version}</span>],
    ['File', v.sha256 ? (
      <span className="flex items-start gap-1">
        <code className="min-w-0 break-all text-xs">{v.sha256}</code>
        <button className="shrink-0 rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200" aria-label="Copy the sha256"
          onClick={() => { void navigator.clipboard?.writeText(v.sha256); setCopied(true); setTimeout(() => setCopied(false), 1500) }}>
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
        </button>
      </span>) : 'Placed by hand: no file recorded'],
    ['Package', v.package ? `${v.package.name || v.package.id} v${v.package.version}` : ''],
    ['Made', [when(v.made), v.captain_version ? `on Captain ${v.captain_version}` : ''].filter(Boolean).join(', ')],
    ['Signed by', v.signed_by ? (
      <span>{v.signed_by.own ? 'This deck' : v.signed_by.deck || 'A trusted deck'}
        {v.signed_by.fingerprint && <code className="mt-0.5 block break-all text-xs text-zinc-500">{v.signed_by.fingerprint}</code>}</span>) : ''],
    ['Installed', when(v.installed_at)],
    ['Users', `${plural(v.users, 'user')}, ${v.running} running`],
    ['Holds', contentsWords(v.contents)],
  ]
  return (
    <Sheet title={v.version} subtitle={`A version of ${agent}`} icon={PackageCheck} onClose={onClose}
      footer={<Button onClick={onClose}>Close</Button>}>
      <dl className="space-y-3 text-sm">
        {rows.filter(([, val]) => val).map(([k, val]) => (
          <div key={k}>
            <dt className="text-xs font-medium text-zinc-500">{k}</dt>
            <dd className="mt-0.5 text-zinc-200">{val}</dd>
          </div>
        ))}
        <div>
          <dt className="text-xs font-medium text-zinc-500">Serving profile</dt>
          <dd className="mt-1">
            {v.serving && Object.keys(v.serving).length
              ? <pre className="overflow-x-auto rounded-xl bg-zinc-900 p-3 text-xs text-zinc-300">{JSON.stringify(v.serving, null, 2)}</pre>
              : <span className="text-zinc-500">None: the defaults</span>}
          </dd>
        </div>
      </dl>
    </Sheet>
  )
}

function InstallSheet({ agents, onClose, onInstalled }: {
  agents: ServedAgentReleases[]
  onClose: () => void
  onInstalled: (r: InstallResult) => void
}) {
  const [file, setFile] = useState<File | null>(null)
  const [agent, setAgent] = useState(agents.length === 1 ? agents[0].agent : '')
  const known = agents.find((a) => a.agent === agent.trim())
  // A new agent, or one with nothing current, needs a current version before anyone starts.
  const [current, setCurrent] = useState<boolean | null>(null)
  const makeCurrentOn = current ?? (!known || !known.current)
  const [more, setMore] = useState(false)
  const [profile, setProfile] = useState('')
  const [sha, setSha] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  const carried = useMemo(() => {
    const v = known?.versions.find((x) => x.current)
    return v?.serving && Object.keys(v.serving).length ? JSON.stringify(v.serving, null, 2) : ''
  }, [known])
  const nameOk = AGENT_RE.test(agent.trim())
  const profileOk = (() => {
    if (!profile.trim()) return true
    try { const p = JSON.parse(profile); return !!p && typeof p === 'object' && !Array.isArray(p) } catch { return false }
  })()
  const shaOk = !sha.trim() || /^[0-9a-fA-F]{64}$/.test(sha.trim())

  const install = async () => {
    if (!file) return
    setBusy(true)
    setErr('')
    try {
      onInstalled(await installRelease(file, agent.trim(), { serving: profile, expectSha256: sha, makeCurrent: makeCurrentOn }))
    } catch (e) {
      setErr(message(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Sheet title="Install a release" subtitle="A .captain file exported and signed on the dev deck" icon={Upload} onClose={onClose} wide
      footer={<>
        <Button variant="ghost" onClick={onClose}>Cancel</Button>
        <Button variant="primary" icon={Upload} busy={busy} disabled={!file || !nameOk || !profileOk || !shaOk} onClick={() => void install()}>
          Install
        </Button>
      </>}>
      <div className="space-y-5">
        <Field label="The release">
          <label className="flex cursor-pointer items-center gap-3 rounded-xl border border-dashed border-zinc-700 px-4 py-4 hover:border-violet-500/50">
            <FileUp className="h-5 w-5 shrink-0 text-zinc-500" />
            <span className="min-w-0 flex-1 truncate text-sm text-zinc-300">
              {file ? `${file.name} · ${(file.size / 1048576).toFixed(1)} MB` : 'Choose a .captain file'}
            </span>
            <input type="file" accept=".captain" className="hidden" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          </label>
        </Field>

        <Field label="Agent" hint={agent.trim() && !nameOk
          ? 'Lowercase letters, digits and dashes, starting with a letter or digit.'
          : known ? `A new version of ${known.agent}.` : agent.trim() ? `A new agent on this deck: ${agent.trim()}.` : 'The agent it is a version of. A new name makes a new agent here.'}>
          <input value={agent} onChange={(e) => setAgent(e.target.value.toLowerCase())} list="fd-serving-agents"
            placeholder="e.g. helper" maxLength={64} className={inputCls} />
          <datalist id="fd-serving-agents">{agents.map((a) => <option key={a.agent} value={a.agent} />)}</datalist>
        </Field>

        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="text-sm text-zinc-200">Make it current</div>
            <p className="text-xs text-zinc-500">
              {known?.current
                ? `Every user moves to it from ${known.current}. Leave it off to try it on staging first.`
                : 'New users start on it. Without a current version no one can start.'}
            </p>
          </div>
          <Switch on={makeCurrentOn} label="Make it current" onChange={setCurrent} />
        </div>

        <div>
          <button onClick={() => setMore((x) => !x)} aria-expanded={more}
            className="flex items-center gap-1.5 text-xs font-semibold text-zinc-400 hover:text-zinc-200">
            {more ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            Serving profile and file check
          </button>
          {more && (
            <div className="mt-3 space-y-4">
              <Field label="Serving profile (JSON)" hint={profile.trim() && !profileOk
                ? 'Not a JSON object, such as {"tools": ["web_search"]}.'
                : 'Which tools users get, and whether their agents propose lessons. Empty keeps the current version\'s. A new profile makes a new version.'}>
                <textarea value={profile} onChange={(e) => setProfile(e.target.value)} rows={6} spellCheck={false}
                  placeholder={carried || '{"tools": ["web_search"], "lesson_proposals": true}'}
                  className={`${inputCls} resize-y font-mono text-xs`} />
              </Field>
              <Field label="Expected sha256" hint={sha.trim() && !shaOk
                ? '64 hex digits.'
                : 'The sha256 the release had where you checked it (staging), so this deck installs the very same file.'}>
                <input value={sha} onChange={(e) => setSha(e.target.value)} spellCheck={false} placeholder="Optional"
                  className={`${inputCls} font-mono text-xs`} />
              </Field>
            </div>
          )}
        </div>

        {err && <Notice tone="red">{err}</Notice>}
      </div>
    </Sheet>
  )
}
