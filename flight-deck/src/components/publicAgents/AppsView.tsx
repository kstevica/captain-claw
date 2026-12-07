// Apps (agent_apps.py): small web apps the owner makes for the people who use
// the agent — its public page's visitors, or the people it is shared with.
// Three screens: the list; the editor (Describe it — Code's pipeline builds the
// app, AppBuildPanel follows it — or a quick draft from the agent's model, paste
// or upload HTML, or pick an HTML file the agent made; the record fields; a live
// preview whose records stay in memory); and everyone's records ("Entries", CSV).

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft, ChevronDown, ChevronUp, ChevronsUpDown, Code2, Download, FileCode2, FolderOpen, Hammer, LayoutGrid, ListChecks, Loader2,
  Play, Plus, Search, Sparkles, Table2, Trash2, Upload, X,
} from 'lucide-react'
import {
  FIELD_TYPES, agentHtmlFiles, appBuild, appEntries, checkAppHtml, createAgentApp, deleteAgentApp, downloadEntries, downloadSkill, entryValues, generateApp,
  getAgentApp, listAgentApps, previewApp, readAgentHtml, readManifest, startAppBuild, updateAgentApp,
  type AgentApp, type AgentHtmlFile, type AppDraft, type AppField, type AppsState, type BuildCheck, type Entries,
  type EntriesView,
  type Manifest,
} from '../../services/agentApps'
import { FRAME_SANDBOX, attachBridge, frameSrc, newNonce, previewHandlers } from '../../utils/appBridge'
import { AppBuildPanel, CheckFindings, EarlierBuilds, useAppBuild } from './AppBuildPanel'
import { Button, EmptyState, Field, Notice, Segmented, Switch, inputCls } from '../console/parts'
import { CopyButton } from './bits'
import { CodeEditor } from '../agents/CodeEditor'
import { AppIconPicker } from './AppIconPicker'
import { FilterButton, FilterChips, FilterPopover } from '../library/ColumnFilterUI'
import { filterKindOf, useColumnFilters, type ColumnFilter, type FilterKind } from '../library/columnFilters'

type Audience = 'visitors' | 'members'
type Screen = { kind: 'list' } | { kind: 'edit'; id: string } | { kind: 'new' } | { kind: 'entries'; app: AgentApp }

const WHO: Record<Audience, string> = {
  visitors: 'your page’s visitors',
  members: 'the people this agent is shared with',
}

export function AppsView({ agentRef, tick, audience }: { agentRef: string; tick: number; audience: Audience }) {
  const [st, setSt] = useState<AppsState | null>(null)
  const [error, setError] = useState('')
  const [screen, setScreen] = useState<Screen>({ kind: 'list' })
  const [fetchingSkill, setFetchingSkill] = useState(false)

  const load = useCallback(async () => {
    try {
      setSt(await listAgentApps(agentRef))
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load the apps')
    }
  }, [agentRef])
  useEffect(() => { void load() }, [load, tick])

  const back = () => { setScreen({ kind: 'list' }); void load() }

  if (screen.kind === 'new' || screen.kind === 'edit') {
    return (
      <AppEditor agentRef={agentRef} appId={screen.kind === 'edit' ? screen.id : ''} audience={audience}
        guide={st?.guide || ''} onDone={back} />
    )
  }
  if (screen.kind === 'entries') return <EntriesView app={screen.app} onBack={back} />

  const full = !!st && st.apps.length >= st.max
  return (
    <div className="mx-auto max-w-5xl space-y-5">
      {error && <Notice tone="red">{error}</Notice>}
      <div className="flex flex-wrap items-start gap-3">
        <p className="min-w-0 flex-1 text-sm leading-relaxed text-zinc-400">
          Small apps {WHO[audience]} open beside the chat: a form, a tracker, a calculator. What each person saves
          goes to the app’s table in the agent’s datastore: they see only their own records, you see everyone’s,
          and the agent can read theirs when they ask.
        </p>
        <div className="flex shrink-0 items-center gap-2">
          {st?.guide && (
            <CopyButton text={st.guide} label="Instructions for your agent" boxed
              title="What an app's HTML must do: paste it to your agent and ask it to build one" />
          )}
          {st?.process && (
            <Button icon={Download} busy={fetchingSkill}
              title={'A skill for Claude Code or another coding agent: the rules, a checker, a page to try an app '
                + 'on your computer, an example, and this agent’s apps as they are now. Unzip it into the agent’s '
                + 'skills folder (Claude Code: ~/.claude/skills), then ask it to build or change an app.'}
              onClick={async () => {
                setFetchingSkill(true)
                try { await downloadSkill(agentRef) } catch (e) {
                  setError(e instanceof Error ? e.message : 'Couldn’t download the skill')
                } finally { setFetchingSkill(false) }
              }}>
              Skill for coding agents
            </Button>
          )}
          <Button variant="primary" icon={Plus} disabled={!st || !st.process || full} onClick={() => setScreen({ kind: 'new' })}
            title={full ? `${st?.max} apps at most` : undefined}>
            New app
          </Button>
        </div>
      </div>
      {st && !st.process && (
        <Notice tone="amber">
          Apps keep their records in the agent’s datastore, which only an agent running as a process shares. This agent can’t have apps.
        </Notice>
      )}
      {!st ? (
        <div className="flex justify-center py-12"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>
      ) : st.apps.length === 0 ? (
        <EmptyState icon={LayoutGrid} title="No apps yet">
          Describe one and Captain builds it, or paste an HTML file. Each app gets its own table for what people save.
        </EmptyState>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2">
          {st.apps.map((a) => (
            <AppCard key={a.id} app={a} onEdit={() => setScreen({ kind: 'edit', id: a.id })}
              onEntries={() => setScreen({ kind: 'entries', app: a })}
              onToggle={async (on) => {
                try { await updateAgentApp(a.id, { enabled: on }); await load() } catch (e) {
                  setError(e instanceof Error ? e.message : 'Couldn’t change that')
                }
              }} />
          ))}
        </div>
      )}
    </div>
  )
}

function AppIcon({ icon, big }: { icon: string; big?: boolean }) {
  return (
    <span className={`flex shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-300 ${big ? 'h-11 w-11 text-2xl' : 'h-9 w-9 text-lg'}`}
      aria-hidden="true">
      {icon || <LayoutGrid className="h-[18px] w-[18px]" />}
    </span>
  )
}

function AppCard({ app, onEdit, onEntries, onToggle }: {
  app: AgentApp; onEdit: () => void; onEntries: () => void; onToggle: (on: boolean) => Promise<void>
}) {
  const [count, setCount] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => {
    let live = true
    appEntries(app.id, 0, 1).then((e) => { if (live) setCount(e.total) }, () => { if (live) setCount(null) })
    return () => { live = false }
  }, [app.id, app.version])
  return (
    <div className="flex flex-col rounded-2xl border border-zinc-800 bg-zinc-950/60 p-4">
      <div className="flex items-start gap-3">
        <AppIcon icon={app.icon} big />
        <div className="min-w-0 flex-1">
          <div className="truncate text-[15px] font-semibold text-zinc-100">{app.name}</div>
          <div className="mt-0.5 line-clamp-2 text-xs leading-relaxed text-zinc-500">{app.description || 'No description'}</div>
        </div>
        <Switch on={app.enabled} busy={busy} label={app.enabled ? 'Live' : 'Off'}
          onChange={(on) => { setBusy(true); void onToggle(on).finally(() => setBusy(false)) }} />
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-zinc-500">
        <span className={app.enabled ? 'text-emerald-700 dark:text-emerald-400' : ''}>{app.enabled ? 'Live' : 'Off'}</span>
        <span className="font-mono">{app.table_name}</span>
        <span>{app.columns.length} {app.columns.length === 1 ? 'field' : 'fields'}</span>
        {app.chat && <span>Can write in the chat</span>}
      </div>
      <div className="mt-3 flex gap-2 border-t border-zinc-800 pt-3">
        <Button icon={FileCode2} onClick={onEdit} className="flex-1">Edit</Button>
        <Button icon={Table2} onClick={onEntries} className="flex-1">
          Entries{count !== null && <span className="tabular-nums text-zinc-500">{count.toLocaleString()}</span>}
        </Button>
      </div>
    </div>
  )
}

// ── The editor ──

const EMPTY: AppDraft = { name: '', description: '', icon: '', html: '', table: '', columns: [], chat: true, enabled: true }

function draftOf(app: AgentApp): AppDraft {
  return {
    name: app.name, description: app.description, icon: app.icon, html: app.html || '',
    table: app.table_name, columns: app.columns, chat: app.chat, enabled: app.enabled,
  }
}

/** What an HTML file says about itself, over the form: a new app takes all of
 *  it; a saved one keeps its table and gains fields it lacks (records stay). */
function withManifest(d: AppDraft, m: Manifest, isNew: boolean): AppDraft {
  const out = { ...d }
  if (m.name) out.name = m.name
  if (m.description) out.description = m.description
  if (m.icon) out.icon = m.icon
  if (m.table && (isNew || !d.table)) out.table = m.table
  if (m.columns?.length) {
    if (isNew) out.columns = m.columns
    else {
      const have = new Set(d.columns.map((c) => c.name))
      out.columns = [...d.columns, ...m.columns.filter((c) => !have.has(c.name))]
    }
  }
  return out
}

type Source = 'describe' | 'html' | 'file'

/** The app check on the HTML it names (the draft's, when it was taken). */
type AppCheck = { html: string; state: 'running' | 'done' | 'failed'; result?: BuildCheck; error?: string }

function AppEditor({ agentRef, appId, audience, guide, onDone }: {
  agentRef: string; appId: string; audience: Audience; guide: string; onDone: () => void
}) {
  const isNew = !appId
  const [draft, setDraft] = useState<AppDraft | null>(isNew ? EMPTY : null)
  const [saved, setSaved] = useState<AppDraft | null>(isNew ? EMPTY : null)
  const [source, setSource] = useState<Source>('describe')
  const [describe, setDescribe] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [notes, setNotes] = useState<string[]>([])
  const [previewTick, setPreviewTick] = useState(0)
  const [buildId, setBuildId] = useState('')
  const [chk, setChk] = useState<AppCheck | null>(null)
  const chkSeq = useRef(0)

  useEffect(() => {
    if (isNew) return
    getAgentApp(appId).then(({ app }) => { setDraft(draftOf(app)); setSaved(draftOf(app)) },
      (e) => setError(e instanceof Error ? e.message : 'Couldn’t open the app'))
  }, [appId, isNew])

  const set = (patch: Partial<AppDraft>) => setDraft((d) => (d ? { ...d, ...patch } : d))
  const dirty = useMemo(() => JSON.stringify(draft) !== JSON.stringify(saved), [draft, saved])

  // Pasted, uploaded, edited, picked or drafted HTML gets the app check that a
  // build runs; a build's own result is shown as it is.
  const runCheck = useCallback(async (html: string) => {
    const seq = ++chkSeq.current
    if (!html.trim()) { setChk(null); return }
    setChk({ html, state: 'running' })
    try {
      const result = await checkAppHtml(agentRef, html)
      if (seq === chkSeq.current) setChk({ html, state: 'done', result })
    } catch (e) {
      if (seq === chkSeq.current) setChk({ html, state: 'failed', error: e instanceof Error ? e.message : 'The check couldn’t run' })
    }
  }, [agentRef])

  const takeHtml = async (html: string, manifest?: Manifest, checked?: BuildCheck | null) => {
    const m = manifest ?? (await readManifest(html).then((r) => r.manifest).catch(() => ({})))
    setDraft((d) => (d ? withManifest({ ...d, html }, m, isNew) : d))
    setPreviewTick((t) => t + 1)
    if (checked) { chkSeq.current++; setChk({ html, state: 'done', result: checked }) }
    else void runCheck(html)
  }

  // A build that finishes while the editor follows it lands in the draft.
  const { build, error: buildError, follow } = useAppBuild(agentRef, buildId, (b) => {
    if (b.html) void takeHtml(b.html, b.manifest, b.check)
  })
  const building = build?.status === 'running'

  const startBuild = async () => {
    if (!draft || !describe.trim()) return
    setBusy('build')
    setError('')
    try {
      const { build: b } = await startAppBuild(agentRef, describe.trim(), draft.html, buildId)
      if (b.id === buildId) follow()
      else setBuildId(b.id)
      setDescribe('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t start the build')
    } finally {
      setBusy('')
    }
  }

  const pickBuild = async (id: string) => {
    setBuildId(id)
    try {
      const { build: b } = await appBuild(agentRef, id)
      if (b.status !== 'running' && b.html) await takeHtml(b.html, b.manifest, b.check)
    } catch { /* the panel says why */ }
  }

  const quickDraft = async () => {
    if (!draft || !describe.trim()) return
    setBusy('write')
    setError('')
    try {
      const out = await generateApp(agentRef, describe.trim(), draft.html)
      await takeHtml(out.html, out.manifest)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The agent couldn’t write it')
    } finally {
      setBusy('')
    }
  }

  const save = async () => {
    if (!draft) return
    const found = chk?.state === 'done' && chk.html === draft.html ? chk.result : undefined
    if (found && !found.ok && !window.confirm(
      `The app check found ${found.errors.length} fault${found.errors.length === 1 ? '' : 's'}: people may not be able to use the app as it is. Save anyway?`)) return
    setBusy('save')
    setError('')
    try {
      const out = isNew ? await createAgentApp(agentRef, draft) : await updateAgentApp(appId, draft)
      setNotes(out.notes)
      if (isNew || !out.notes.length) onDone()
      else { setDraft(draftOf(out.app)); setSaved(draftOf(out.app)) }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t save the app')
    } finally {
      setBusy('')
    }
  }

  const remove = async () => {
    if (!window.confirm('Delete this app? The records people saved stay in its table on the agent.')) return
    setBusy('delete')
    try { await deleteAgentApp(appId); onDone() } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t delete the app')
      setBusy('')
    }
  }

  if (!draft) {
    return error ? <Notice tone="red">{error}</Notice>
      : <div className="flex justify-center py-12"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>
  }
  return (
    <div className="mx-auto max-w-6xl">
      <button type="button" onClick={() => { if (!dirty || window.confirm('Leave without saving?')) onDone() }}
        className="mb-4 inline-flex items-center gap-1.5 text-sm text-zinc-400 hover:text-zinc-100">
        <ArrowLeft className="h-4 w-4" /> Apps
      </button>
      <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="min-w-0 space-y-6">
          <section className="space-y-3">
            <Segmented label="Where the app comes from" value={source} onChange={setSource} options={[
              { value: 'describe', label: <><Sparkles className="h-3.5 w-3.5" /> Describe it</> },
              { value: 'html', label: <><FileCode2 className="h-3.5 w-3.5" /> HTML</> },
              { value: 'file', label: <><FolderOpen className="h-3.5 w-3.5" /> Agent’s files</> },
            ]} />
            {source === 'describe' && (
              <div className="space-y-2">
                <textarea value={describe} onChange={(e) => setDescribe(e.target.value)} rows={5} maxLength={4000}
                  placeholder={draft.html
                    ? 'What should change? For example: add a weekly total, and a button that asks the agent for tips.'
                    : 'What should it do? For example: a workout log, one entry per day with the activity and minutes, a chart of the last 4 weeks, and a button that asks the agent for advice on my week.'}
                  className={`${inputCls} resize-y leading-relaxed`} />
                <div className="flex flex-wrap items-center gap-2">
                  <Button variant="primary" icon={Hammer} busy={busy === 'build'} disabled={!describe.trim() || !!busy || building}
                    onClick={() => void startBuild()}>
                    {draft.html ? 'Change it' : 'Build it'}
                  </Button>
                  <Button variant="ghost" icon={Sparkles} busy={busy === 'write'} disabled={!describe.trim() || !!busy || building}
                    onClick={() => void quickDraft()}
                    title="One answer from the agent’s own model: no plan, reviews or checks. It counts toward the agent’s usage.">
                    Quick draft
                  </Button>
                </div>
                <p className="text-xs leading-relaxed text-zinc-500">
                  {busy === 'write' ? 'The agent is writing a quick draft. This can take a few minutes.'
                    : building ? 'Building. You can leave this page: the build goes on, and you can follow it again from here.'
                    : 'An architect plans it, a developer builds it, reviewers and a browser check test it, and fix rounds follow until it passes. It runs on your Code models and takes a while, often 10 to 30 minutes.'}
                </p>
                {buildId && build && <AppBuildPanel agentRef={agentRef} build={build} error={buildError} onStopped={follow} />}
                {buildId && !build && <div className="flex justify-center py-4"><Loader2 className="h-4 w-4 animate-spin text-zinc-500" /></div>}
                {!buildId && <EarlierBuilds agentRef={agentRef} onPick={(id) => void pickBuild(id)} />}
              </div>
            )}
            {source === 'html' && <HtmlSource html={draft.html} editorKey={`app-html:${appId || 'new'}`}
              onHtml={(h) => void takeHtml(h)} />}
            {source === 'file' && <FileSource agentRef={agentRef} onPick={(h, m) => void takeHtml(h, m)} />}
          </section>

          <AppCheckCard chk={chk} canRun={!!draft.html.trim()} onRun={() => void runCheck(draft.html)} />

          <section className="grid gap-4 sm:grid-cols-[5rem_minmax(0,1fr)]">
            <Field label="Icon">
              <AppIconPicker value={draft.icon} onChange={(icon) => set({ icon })} />
            </Field>
            <Field label="Name">
              <input value={draft.name} onChange={(e) => set({ name: e.target.value })} maxLength={60} className={inputCls}
                placeholder="Workout log" />
            </Field>
          </section>
          <Field label="Description" hint="Shown under the app’s name.">
            <input value={draft.description} onChange={(e) => set({ description: e.target.value })} maxLength={300}
              className={inputCls} placeholder="Log workouts and see your week" />
          </Field>

          <FieldsEditor columns={draft.columns} onChange={(columns) => set({ columns })} />

          <Field label="Table" hint={isNew
            ? 'Where the records go in the agent’s datastore (“app_” in front). Apps can share a table.'
            : 'Changing it starts a new table; the records saved so far stay in the old one.'}>
            <input value={draft.table} onChange={(e) => set({ table: e.target.value })} className={`${inputCls} font-mono`}
              placeholder={draft.name ? `app_${draft.name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')}` : 'app_workouts'} />
          </Field>

          <div className="space-y-2 rounded-2xl border border-zinc-800 bg-zinc-950/60 p-4">
            <label className="flex items-center justify-between gap-3 text-sm">
              <span>
                <span className="block font-medium text-zinc-200">Live</span>
                <span className="block text-xs text-zinc-500">Shown to {WHO[audience]}</span>
              </span>
              <Switch on={draft.enabled} onChange={(on) => set({ enabled: on })} label="Live" />
            </label>
            <label className="flex items-center justify-between gap-3 border-t border-zinc-800 pt-2 text-sm">
              <span>
                <span className="block font-medium text-zinc-200">Can write in the chat</span>
                <span className="block text-xs text-zinc-500">The app may send a message to the agent as the person (it counts toward their allowance)</span>
              </span>
              <Switch on={draft.chat} onChange={(on) => set({ chat: on })} label="Can write in the chat" />
            </label>
          </div>

          {error && <Notice tone="red">{error}</Notice>}
          {notes.length > 0 && <Notice tone="amber">Saved. {notes.join('; ')}.</Notice>}

          <div className="sticky -bottom-4 z-10 -mb-4 flex items-center gap-2 border-t border-zinc-800 bg-zinc-900 py-3 sm:-bottom-6 sm:-mb-6">
            {!isNew && <Button variant="danger" icon={Trash2} busy={busy === 'delete'} onClick={() => void remove()}>Delete</Button>}
            {guide && <CopyButton text={guide} label="Instructions for your agent" className="hidden sm:inline-flex" />}
            <span className="flex-1" />
            {dirty && <span className="text-xs text-zinc-500">Unsaved changes</span>}
            <Button variant="primary" busy={busy === 'save'} disabled={!dirty || !draft.html.trim() || !draft.name.trim() || !!busy}
              onClick={() => void save()}>
              {isNew ? 'Save app' : 'Save'}
            </Button>
          </div>
        </div>

        <div className="lg:sticky lg:top-0 lg:self-start">
          <AppPreview agentRef={agentRef} draft={draft} tick={previewTick} />
        </div>
      </div>
    </div>
  )
}

function AppCheckCard({ chk, canRun, onRun }: { chk: AppCheck | null; canRun: boolean; onRun: () => void }) {
  const running = chk?.state === 'running'
  return (
    <section className="space-y-2 rounded-2xl border border-zinc-800 bg-zinc-950/60 p-4 text-xs" data-testid="app-check">
      <div className="flex items-center gap-2">
        <ListChecks className="h-4 w-4 shrink-0 text-zinc-500" />
        <span className="flex-1 text-sm font-medium text-zinc-200">App check</span>
        <Button variant="ghost" busy={running} disabled={!canRun || running} onClick={onRun}>
          {chk ? 'Check again' : 'Check the app'}
        </Button>
      </div>
      {!chk ? (
        <p className="leading-relaxed text-zinc-500">
          {canRun ? 'Checks the file (its fields, nothing the app’s frame blocks), then opens the app in a browser at phone size: empty, with records, and saving one.'
            : 'Runs when the app’s HTML comes in.'}
        </p>
      ) : chk.state === 'running' ? (
        <p className="flex items-center gap-2 text-zinc-500">
          <Loader2 className="h-3.5 w-3.5 animate-spin" /> Checking the file, then the app in a browser at phone size…
        </p>
      ) : chk.state === 'failed' || !chk.result ? (
        <p className="text-red-600 dark:text-red-300">{chk.error || 'The check couldn’t run'}</p>
      ) : (
        <div className="space-y-1.5">
          <CheckFindings check={chk.result} passed=". Try it in the preview, then save." />
          {!chk.result.ok && (
            <p className="text-zinc-500">Fix it in the HTML (Open in editor), or describe the fix under Describe it and press Change it.</p>
          )}
        </div>
      )}
    </section>
  )
}

function HtmlSource({ html, editorKey, onHtml }: { html: string; editorKey: string; onHtml: (html: string) => void }) {
  const [text, setText] = useState(html)
  const [editing, setEditing] = useState(false)
  const file = useRef<HTMLInputElement | null>(null)
  useEffect(() => { setText(html) }, [html])
  return (
    <div className="space-y-2">
      {editing && (
        <HtmlEditorDialog html={text} storageKey={editorKey} onClose={() => setEditing(false)}
          onApply={(t) => { setEditing(false); setText(t); if (t !== html) onHtml(t) }} />
      )}
      <textarea value={text} onChange={(e) => setText(e.target.value)} onBlur={() => { if (text !== html) onHtml(text) }}
        rows={14} spellCheck={false} placeholder="<!doctype html>…"
        className={`${inputCls} resize-y font-mono text-xs leading-relaxed`} aria-label="The app's HTML" />
      <div className="flex items-center gap-2">
        <Button icon={Code2} onClick={() => setEditing(true)}>Open in editor</Button>
        <Button icon={Upload} onClick={() => file.current?.click()}>Upload .html</Button>
        <input ref={file} type="file" accept=".html,.htm,text/html" className="hidden"
          onChange={async (e) => {
            const f = e.target.files?.[0]
            e.target.value = ''
            if (f) { const t = await f.text(); setText(t); onHtml(t) }
          }} />
        <span className="text-xs text-zinc-500">One self-contained file, 1 MB at most.</span>
      </div>
    </div>
  )
}

/** The app's HTML in the code editor (syntax colours, line numbers, ⌘F),
 *  full screen. Apply (⌘S) hands it back; closing with changes asks first. */
function HtmlEditorDialog({ html, storageKey, onApply, onClose }: {
  html: string
  storageKey: string
  onApply: (html: string) => void
  onClose: () => void
}) {
  const [draft, setDraft] = useState(html)
  const latest = useRef({ draft, html, onApply, onClose })
  useEffect(() => { latest.current = { draft, html, onApply, onClose } })
  const dirty = draft !== html
  const leave = useCallback(() => {
    const l = latest.current
    if (l.draft === l.html || window.confirm('Close the editor without applying your changes?')) l.onClose()
  }, [])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
        e.preventDefault()
        latest.current.onApply(latest.current.draft)
      } else if (e.key === 'Escape' && !(e.target instanceof HTMLInputElement)) {
        // The editor's find box closes itself on Escape; anywhere else closes the editor.
        e.preventDefault()
        e.stopImmediatePropagation()
        leave()
      }
    }
    window.addEventListener('keydown', onKey, true)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', onKey, true); document.body.style.overflow = prev }
  }, [leave])
  const lines = useMemo(() => draft.split('\n').length, [draft])
  const kb = new Blob([draft]).size / 1024
  return (
    <div data-share-layer="" className="fixed inset-0 z-[80] flex flex-col bg-zinc-950" role="dialog" aria-modal="true" aria-label="The app’s HTML">
      <div className="flex shrink-0 items-center gap-3 border-b border-zinc-800 px-4 py-2.5">
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
          <Code2 className="h-4 w-4" />
        </span>
        <div className="min-w-0 flex-1">
          <h3 className="truncate text-[15px] font-semibold text-zinc-100">The app’s HTML</h3>
          <p className="truncate text-xs text-zinc-500">
            {lines.toLocaleString()} lines · {kb < 1000 ? `${kb.toFixed(1)} KB` : `${(kb / 1024).toFixed(2)} MB`}
            {dirty ? ' · not applied yet' : ''} · ⌘F finds, ⌘S applies
          </p>
        </div>
        <Button onClick={leave}>Cancel</Button>
        <Button variant="primary" disabled={!dirty} onClick={() => onApply(draft)}>Apply</Button>
        <button type="button" onClick={leave} aria-label="Close" title="Close"
          className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="min-h-0 flex-1">
        <CodeEditor value={draft} onChange={setDraft} extension=".html" storageKey={storageKey} />
      </div>
    </div>
  )
}

function FileSource({ agentRef, onPick }: { agentRef: string; onPick: (html: string, m: Manifest) => void }) {
  const [files, setFiles] = useState<AgentHtmlFile[] | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  useEffect(() => {
    agentHtmlFiles(agentRef).then((r) => setFiles(r.files), (e) => setError(e instanceof Error ? e.message : 'Couldn’t list the files'))
  }, [agentRef])
  if (error) return <Notice tone="red">{error}</Notice>
  if (!files) return <div className="flex justify-center py-6"><Loader2 className="h-4 w-4 animate-spin text-zinc-500" /></div>
  if (!files.length) {
    return <Notice>No HTML files from the agent yet. Ask it in your chat to build an app (copy “Instructions for your agent” into the chat), then pick the file here.</Notice>
  }
  return (
    <ul className="max-h-72 divide-y divide-zinc-800 overflow-y-auto rounded-2xl border border-zinc-800">
      {files.map((f) => (
        <li key={f.path}>
          <button type="button" disabled={!!busy}
            onClick={async () => {
              setBusy(f.path)
              try { const r = await readAgentHtml(agentRef, f.path); onPick(r.html, r.manifest) } catch (e) {
                setError(e instanceof Error ? e.message : 'Couldn’t read that file')
              } finally { setBusy('') }
            }}
            className="flex w-full items-center gap-3 px-3 py-2.5 text-left hover:bg-zinc-800/60 disabled:opacity-60">
            <FileCode2 className="h-4 w-4 shrink-0 text-zinc-500" />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm text-zinc-200">{f.name}</span>
              <span className="block truncate font-mono text-[11px] text-zinc-500">{f.logical}</span>
            </span>
            {busy === f.path && <Loader2 className="h-4 w-4 animate-spin text-zinc-500" />}
          </button>
        </li>
      ))}
    </ul>
  )
}

function FieldsEditor({ columns, onChange }: { columns: AppField[]; onChange: (c: AppField[]) => void }) {
  const change = (i: number, patch: Partial<AppField>) => onChange(columns.map((c, j) => (j === i ? { ...c, ...patch } : c)))
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-xs font-medium text-zinc-400">Record fields</span>
        <span className="text-[11px] text-zinc-500">Every record also gets <span className="font-mono">saved_at</span></span>
      </div>
      <div className="space-y-1.5">
        {columns.map((c, i) => (
          <div key={i} className="flex items-center gap-2">
            <div className="min-w-0 flex-1">
              <input value={c.name} aria-label="Field name"
                onChange={(e) => change(i, { name: e.target.value.toLowerCase().replace(/[^a-z0-9_]/g, '_') })}
                className={`${inputCls} font-mono`} placeholder="field_name" />
            </div>
            <div className="w-32 shrink-0">
              <select value={c.type} onChange={(e) => change(i, { type: e.target.value })} aria-label="Field type"
                className={inputCls}>
                {FIELD_TYPES.map((t) => <option key={t} value={t}>{t}</option>)}
              </select>
            </div>
            <button type="button" onClick={() => onChange(columns.filter((_, j) => j !== i))} aria-label="Remove field"
              className="shrink-0 rounded-lg p-2 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        ))}
        {!columns.length && (
          <p className="rounded-xl border border-dashed border-zinc-800 px-3 py-2.5 text-xs text-zinc-500">
            An app the agent writes declares its fields; add them here for one you paste.
          </p>
        )}
        <Button icon={Plus} onClick={() => onChange([...columns, { name: '', type: 'text' }])}>Add field</Button>
      </div>
      {columns.length > 0 && (
        <p className="mt-2 text-[11px] leading-snug text-zinc-500" data-testid="chat-records-hint">
          People can also add records in the chat (“I ran 5 km today”): the agent saves them here, by
          these field names.
        </p>
      )}
    </div>
  )
}

function AppPreview({ agentRef, draft, tick }: { agentRef: string; draft: AppDraft; tick: number }) {
  const [run, setRun] = useState<{ url: string; nonce: string; fields: AppField[] } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [said, setSaid] = useState('')
  const frame = useRef<HTMLIFrameElement | null>(null)
  const latest = useRef(draft)
  latest.current = draft

  const start = useCallback(async () => {
    const d = latest.current
    if (!d.html.trim()) return
    setBusy(true)
    setError('')
    setSaid('')
    try {
      const out = await previewApp(agentRef, { name: d.name || 'App', html: d.html, columns: d.columns.filter((c) => c.name) })
      setRun({ url: out.url, nonce: newNonce(), fields: out.fields })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t preview it')
    } finally {
      setBusy(false)
    }
  }, [agentRef])

  useEffect(() => { if (tick > 0) void start() }, [tick, start])

  useEffect(() => {
    if (!run || !frame.current) return
    return attachBridge(frame.current, run.nonce, previewHandlers(run.fields, () => setRun(null),
      (text) => setSaid(text)))
  }, [run])

  return (
    <div className="overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950">
      <div className="flex items-center gap-2 border-b border-zinc-800 px-4 py-2.5">
        <AppIcon icon={draft.icon} />
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium text-zinc-200">{draft.name || 'Preview'}</div>
          <div className="text-[11px] text-zinc-500">Preview · what you save here stays in this preview</div>
        </div>
        <Button icon={Play} busy={busy} disabled={!draft.html.trim()} onClick={() => void start()}>
          {run ? 'Reload' : 'Run'}
        </Button>
      </div>
      {error && <div className="p-3"><Notice tone="red">{error}</Notice></div>}
      {said && (
        <div className="border-b border-zinc-800 bg-violet-500/5 px-4 py-2 text-xs text-zinc-300">
          The app would send to the chat: <span className="text-zinc-100">“{said}”</span>
        </div>
      )}
      <div className="h-[70vh] min-h-[420px] bg-white">
        {run ? (
          <iframe ref={frame} key={run.nonce} title="App preview" src={frameSrc(run.url, run.nonce)}
            sandbox={FRAME_SANDBOX} allow="" referrerPolicy="no-referrer" className="h-full w-full border-0" />
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-2 bg-zinc-950 px-6 text-center text-sm text-zinc-500">
            <LayoutGrid className="h-6 w-6" />
            {draft.html.trim() ? 'Run it to try it here.' : 'The app shows here once it has HTML.'}
          </div>
        )}
      </div>
    </div>
  )
}

// ── Everyone's records ──

function cell(v: unknown): string {
  if (v === null || v === undefined) return ''
  return typeof v === 'object' ? JSON.stringify(v) : String(v)
}

const ENTRIES_PAGE = 100
/** "Saved by", as Entries' sort and filter know it. */
const SAVED_BY = '_who'

/** How a sort reads, by what the column holds. */
const SORT_WORDS: Record<FilterKind, Record<'asc' | 'desc', string>> = {
  text: { asc: 'A to Z', desc: 'Z to A' },
  number: { asc: 'low to high', desc: 'high to low' },
  date: { asc: 'oldest first', desc: 'newest first' },
  boolean: { asc: 'no first', desc: 'yes first' },
}

/** How a column of the app's table filters, from its stored type. */
function kindOfType(type?: string): FilterKind {
  return filterKindOf(undefined, type === 'number' ? 'real' : type || '')
}

// Everyone's records: searched (every word somewhere in the record or who
// saved it), sorted by a column (a header: up, down, then newest first again)
// and filtered by any column, "Saved by" too (the Data library's filters:
// the funnel in a header, the chips above). The CSV is what is shown.
function EntriesView({ app, onBack }: { app: AgentApp; onBack: () => void }) {
  const [data, setData] = useState<Entries | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const [loading, setLoading] = useState(true)
  const [q, setQ] = useState('')
  const [dq, setDq] = useState('')
  const [sort, setSort] = useState<{ col: string; dir: 'asc' | 'desc' } | null>(null)
  const filt = useColumnFilters()
  const reqId = useRef(0)
  const types = data?.types
  const fkOf = (col: string): FilterKind => (col === SAVED_BY ? 'text' : kindOfType(types?.[col]))
  const filtersJson = (fs: ColumnFilter[]) => (fs.length ? JSON.stringify(fs.map((f) => ({ ...f, kind: fkOf(f.col) }))) : '')
  const filtersParam = filtersJson(filt.filters)
  const view: EntriesView = { q: dq, sort: sort?.col, dir: sort?.dir, filters: filtersParam }
  const labelOf = (col: string) => (col === SAVED_BY ? 'Saved by' : col)

  useEffect(() => {
    const t = setTimeout(() => setDq(q.trim()), q ? 250 : 0)
    return () => clearTimeout(t)
  }, [q])

  useEffect(() => {
    const id = ++reqId.current
    setLoading(true)
    appEntries(app.id, 0, ENTRIES_PAGE, { q: dq, sort: sort?.col, dir: sort?.dir, filters: filtersParam })
      .then((d) => { if (id === reqId.current) { setData(d); setError('') } })
      .catch((e) => { if (id === reqId.current) setError(e instanceof Error ? e.message : 'Couldn’t load the records') })
      .finally(() => { if (id === reqId.current) setLoading(false) })
  }, [app.id, dq, sort, filtersParam])

  const more = async () => {
    if (!data) return
    const id = reqId.current
    setBusy('more')
    try {
      const next = await appEntries(app.id, data.rows.length, ENTRIES_PAGE, view)
      if (id === reqId.current) setData({ ...next, rows: [...data.rows, ...next.rows] })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t load more')
    } finally {
      setBusy('')
    }
  }

  /** A column's values for its filter, among the records the search and the other filters leave. */
  const statsFor = (col: string) => (search: string) => entryValues(app.id, {
    col, kind: fkOf(col), q: dq, search, filters: filtersJson(filt.filters.filter((f) => f.col !== col)),
  })
  const toggleSort = (col: string) =>
    setSort((cur) => (!cur || cur.col !== col ? { col, dir: 'asc' } : cur.dir === 'asc' ? { col, dir: 'desc' } : null))
  const clearAll = () => { setQ(''); setDq(''); setSort(null); filt.clear() }

  const canNarrow = data?.narrowing !== false
  const narrowed = !!dq || filt.filters.length > 0
  const total = data?.total ?? 0
  const all = data?.all_total ?? total
  const columns = (data?.columns || []).filter((c) => c !== '_id')
  const menu = filt.menu
  const countText = !data ? 'Loading…'
    : narrowed ? `${total.toLocaleString()} of ${all.toLocaleString()} ${all === 1 ? 'record' : 'records'}`
      : `${total.toLocaleString()} ${total === 1 ? 'record' : 'records'}`
  const nothing = filt.filters.length && dq ? 'No record matches the search and the filters.'
    : filt.filters.length ? `No record matches ${filt.filters.length > 1 ? 'these filters' : 'that filter'}.`
      : 'No record matches that search.'

  const header = (col: string, label: string, mono: boolean) => {
    const dir = sort?.col === col ? sort.dir : null
    return (
      <th key={col} className="whitespace-nowrap px-3 py-2 font-medium"
        aria-sort={dir === 'asc' ? 'ascending' : dir === 'desc' ? 'descending' : 'none'}>
        <span className="inline-flex items-center gap-1">
          {canNarrow ? (
            <button type="button" onClick={() => toggleSort(col)} title={`Sort by ${label}`}
              className={`inline-flex items-center gap-1 rounded hover:text-zinc-200 ${mono ? 'font-mono normal-case' : ''} ${dir ? 'text-zinc-200' : ''}`}>
              {label}
              {dir === 'asc' ? <ChevronUp className="h-3.5 w-3.5 text-violet-500" />
                : dir === 'desc' ? <ChevronDown className="h-3.5 w-3.5 text-violet-500" />
                  : <ChevronsUpDown className="h-3 w-3 text-zinc-600" />}
            </button>
          ) : <span className={mono ? 'font-mono normal-case' : ''}>{label}</span>}
          {canNarrow && <FilterButton label={label} active={!!filt.of(col)} onOpen={(anchor) => filt.setMenu({ col, anchor })} />}
        </span>
      </th>
    )
  }

  return (
    <div className="mx-auto max-w-6xl space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" onClick={onBack} className="inline-flex items-center gap-1.5 text-sm text-zinc-400 hover:text-zinc-100">
          <ArrowLeft className="h-4 w-4" /> Apps
        </button>
        <AppIcon icon={app.icon} />
        <div className="min-w-0 flex-1">
          <div className="truncate text-[15px] font-semibold text-zinc-100">{app.name}</div>
          <div className="text-xs text-zinc-500">
            {countText} · table <span className="font-mono">{app.table_name}</span>
          </div>
        </div>
        <Button icon={Download} busy={busy === 'csv'} disabled={!total}
          title={narrowed ? 'The records shown, as CSV' : 'All the records, as CSV'}
          onClick={async () => {
            setBusy('csv')
            try { await downloadEntries(app.id, app.name, view) } catch (e) {
              setError(e instanceof Error ? e.message : 'Couldn’t download')
            } finally { setBusy('') }
          }}>
          CSV
        </Button>
      </div>
      {data && canNarrow && (all > 0 || narrowed) && (
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative min-w-[14rem] max-w-md flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search the records…"
              aria-label="Search the records" className={`${inputCls} pl-9 pr-8`} />
            {q && (
              <button type="button" onClick={() => setQ('')} aria-label="Clear the search"
                className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-zinc-500 hover:text-zinc-200">
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
          {loading && <Loader2 className="h-4 w-4 animate-spin text-zinc-500" />}
          <span className="text-xs text-zinc-500">
            {sort ? <>Sorted by <span className="text-zinc-300">{labelOf(sort.col)}</span>, {SORT_WORDS[fkOf(sort.col)][sort.dir]}</>
              : 'Newest first'}
          </span>
          {(narrowed || sort) && (
            <button type="button" onClick={clearAll} title="Clear the search, the filters and the sort"
              className="text-xs text-zinc-500 underline-offset-2 hover:text-zinc-200 hover:underline">
              Reset view
            </button>
          )}
        </div>
      )}
      {data && !canNarrow && (
        <p className="text-xs text-zinc-500">Newest first. Search, sort and filters need the agent’s records on this deck.</p>
      )}
      {error && <Notice tone="red">{error}</Notice>}
      {canNarrow && filt.filters.length > 0 && (
        <div className="overflow-hidden rounded-xl border border-zinc-800">
          <FilterChips filters={filt.filters} labelOf={labelOf} kindOf={fkOf}
            onEdit={(col, anchor) => filt.setMenu({ col, anchor })} onRemove={filt.remove} onClear={filt.clear} />
        </div>
      )}
      {data && data.rows.length === 0 && !narrowed && (
        <EmptyState icon={Table2} title="No records yet">What people save in the app shows here, newest first.</EmptyState>
      )}
      {data && data.rows.length === 0 && narrowed && (
        <div className="flex flex-col items-center gap-3 rounded-2xl border border-dashed border-zinc-800 px-6 py-10 text-center text-sm text-zinc-500">
          {nothing}
          <Button icon={X} onClick={clearAll}>Clear the search and filters</Button>
        </div>
      )}
      {data && data.rows.length > 0 && (
        <div className={`overflow-x-auto rounded-2xl border border-zinc-800 ${loading ? 'opacity-60' : ''}`} data-testid="app-entries">
          <table className="w-full text-left text-[13px]">
            <thead className="bg-zinc-950 text-[11px] uppercase tracking-wide text-zinc-500">
              <tr>
                {header(SAVED_BY, 'Saved by', false)}
                {columns.map((c) => header(c, c, true))}
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800">
              {data.rows.map((r) => (
                <tr key={r._id} className="align-top hover:bg-zinc-800/30">
                  <td className="whitespace-nowrap px-3 py-2">
                    <span className="font-medium text-zinc-200">{r._who.name}</span>
                    <span className="ml-1.5 text-[11px] text-zinc-500">{r._who.kind === 'visitor' ? 'visitor' : r._who.kind === 'member' ? 'member' : ''}</span>
                  </td>
                  {columns.map((c) => (
                    <td key={c} className="max-w-[22rem] truncate px-3 py-2 text-zinc-300" title={cell(r[c])}>{cell(r[c])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data && data.rows.length < data.total && (
        <div className="flex justify-center">
          <Button busy={busy === 'more'} onClick={() => void more()}>Load more</Button>
        </div>
      )}
      {menu && (
        <>
          {/* The Share dialog under it leaves Escape to the filter. */}
          <span data-share-layer="" hidden />
          <FilterPopover key={menu.col} anchor={menu.anchor} label={labelOf(menu.col)} fk={fkOf(menu.col)}
            current={filt.of(menu.col)} loadStats={statsFor(menu.col)} onApply={(f) => filt.apply(menu.col, f)}
            onClose={() => filt.setMenu(null)} />
        </>
      )}
    </div>
  )
}
