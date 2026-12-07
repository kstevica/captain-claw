import { useState } from 'react'
import { ChevronDown, ChevronRight, FileJson, Loader2, Plus, Trash2 } from 'lucide-react'
import type { APIAuth, APIOperation, MCPServerInput } from '../../stores/mcpStore'
import { useMCPStore } from '../../stores/mcpStore'

// An HTTP API as a connection (mcp_api.py): its base address, how it signs in
// and its operations. Flight Deck serves each operation as a tool, so it works
// wherever an MCP server's tools do — the owner's agents, the allowlist and a
// public agent's visitors.

const METHODS: APIOperation['method'][] = ['GET', 'POST', 'PUT', 'PATCH', 'DELETE']

const AUTH_LABELS: Record<Exclude<APIAuth, ''> | 'none', string> = {
  none: 'None',
  bearer: 'Bearer token',
  header: 'Key in a header',
  query: 'Key in the query',
  basic: 'User + password',
  client_credentials: 'Client credentials',
}

const inputCls =
  'w-full rounded-md bg-zinc-900 border border-zinc-800 px-2.5 py-1.5 text-sm text-zinc-100 focus:outline-none focus:border-violet-500'

interface Draft extends APIOperation {
  schemaText: string
  open: boolean
}

function toDraft(op: APIOperation, open = false): Draft {
  return { ...op, schemaText: JSON.stringify(op.input_schema || {}, null, 2), open }
}

function emptyDraft(): Draft {
  return toDraft({
    name: '', description: '', method: 'GET', path: '/',
    input_schema: { type: 'object', properties: {} }, query: [], body: '',
  }, true)
}

/** Why a draft can't be saved yet ('' when it can). */
function draftProblem(d: Draft, names: string[]): string {
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(d.name)) return 'Name: 1–64 letters, digits, - or _'
  if (names.filter((n) => n === d.name).length > 1) return 'Two operations have this name'
  if (!d.path.startsWith('/') || /[?#]/.test(d.path)) return 'The path starts with / and has no ? or #'
  try {
    const parsed = JSON.parse(d.schemaText || '{}')
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return 'Inputs: a JSON object'
  } catch {
    return 'Inputs: not valid JSON'
  }
  return ''
}

function fromDraft(d: Draft): APIOperation {
  let schema: Record<string, unknown> = { type: 'object', properties: {} }
  try {
    schema = JSON.parse(d.schemaText || '{}')
  } catch {
    /* draftProblem keeps it from being saved */
  }
  return {
    name: d.name.trim(), description: d.description.trim(), method: d.method,
    path: d.path.trim(), input_schema: schema, query: d.query || [], body: d.body || '',
  }
}

interface Props {
  form: MCPServerInput
  update: <K extends keyof MCPServerInput>(key: K, value: MCPServerInput[K]) => void
  isEdit: boolean
  // The operations as they'd be saved, and whether every one can be.
  onOperations: (ops: APIOperation[], valid: boolean) => void
}

export function APIConnectionFields({ form, update, isEdit, onOperations }: Props) {
  const importOpenAPI = useMCPStore((s) => s.importOpenAPI)
  const [drafts, setDrafts] = useState<Draft[]>(() => (form.operations || []).map((op) => toDraft(op)))
  const [specOpen, setSpecOpen] = useState(false)
  const [specText, setSpecText] = useState('')
  const [importing, setImporting] = useState(false)
  const [importNote, setImportNote] = useState<{ ok: boolean; text: string } | null>(null)
  const auth: APIAuth = form.api_auth || ''

  function publish(next: Draft[]) {
    setDrafts(next)
    const names = next.map((d) => d.name)
    onOperations(next.map(fromDraft), next.length > 0 && next.every((d) => !draftProblem(d, names)))
  }

  function change(i: number, patch: Partial<Draft>) {
    publish(drafts.map((d, j) => (j === i ? { ...d, ...patch } : d)))
  }

  async function onImport() {
    setImporting(true)
    setImportNote(null)
    try {
      const got = await importOpenAPI(specText)
      const have = new Set(drafts.map((d) => d.name))
      const added = got.operations.filter((op) => !have.has(op.name)).map((op) => toDraft(op))
      publish([...drafts, ...added])
      if (!(form.url || '').trim() && got.base_url) update('url', got.base_url)
      setImportNote({
        ok: true,
        text: `Added ${added.length} operation${added.length === 1 ? '' : 's'}`
          + (got.operations.length > added.length ? `; ${got.operations.length - added.length} had a name already here` : '')
          + (got.skipped ? `; ${got.skipped} left out` : '')
          + '. Remove the ones agents shouldn\'t call.',
      })
      setSpecText('')
      setSpecOpen(false)
    } catch (exc) {
      setImportNote({ ok: false, text: exc instanceof Error ? exc.message : String(exc) })
    } finally {
      setImporting(false)
    }
  }

  const names = drafts.map((d) => d.name)

  return (
    <>
      <label className="text-xs text-zinc-400 space-y-1">
        <span>Base address *</span>
        <input
          value={form.url || ''}
          onChange={(e) => update('url', e.target.value)}
          placeholder="https://api.example.com/v1"
          className={inputCls}
        />
      </label>

      <div className="text-xs text-zinc-400 space-y-1 sm:col-span-2">
        <span>Sign-in</span>
        <div className="flex">
          <div className="inline-flex rounded-md border border-zinc-800 bg-zinc-900 p-0.5 flex-wrap">
            {(Object.keys(AUTH_LABELS) as (keyof typeof AUTH_LABELS)[]).map((choice) => {
              const value: APIAuth = choice === 'none' ? '' : choice
              return (
                <button
                  key={choice}
                  type="button"
                  onClick={() => update('api_auth', value)}
                  className={
                    'rounded px-3 py-1 text-xs ' +
                    (auth === value ? 'bg-violet-600 text-white' : 'text-zinc-400 hover:text-zinc-200')
                  }
                >
                  {AUTH_LABELS[choice]}
                </button>
              )
            })}
          </div>
        </div>
      </div>

      {(auth === 'header' || auth === 'query') && (
        <label className="text-xs text-zinc-400 space-y-1">
          <span>{auth === 'header' ? 'Header name' : 'Query parameter'}</span>
          <input
            value={form.api_key_name || ''}
            onChange={(e) => update('api_key_name', e.target.value)}
            placeholder={auth === 'header' ? 'X-Api-Key' : 'api_key'}
            className={inputCls + ' font-mono'}
          />
        </label>
      )}
      {(auth === 'basic' || auth === 'client_credentials') && (
        <label className="text-xs text-zinc-400 space-y-1">
          <span>{auth === 'basic' ? 'User name' : 'Client ID'}</span>
          <input
            value={form.client_id || ''}
            onChange={(e) => update('client_id', e.target.value)}
            className={inputCls}
          />
        </label>
      )}
      {auth !== '' && (
        <label className="text-xs text-zinc-400 space-y-1">
          <span>
            {auth === 'bearer' ? 'Token' : auth === 'basic' ? 'Password'
              : auth === 'client_credentials' ? 'Client secret' : 'Key'}
          </span>
          <input
            type="password"
            value={form.client_secret || ''}
            onChange={(e) => update('client_secret', e.target.value)}
            placeholder={isEdit ? 'leave blank to keep the saved one' : ''}
            className={inputCls}
          />
        </label>
      )}
      {auth === 'client_credentials' && (
        <label className="text-xs text-zinc-400 space-y-1 sm:col-span-2">
          <span>Token endpoint</span>
          <input
            value={form.token_endpoint || ''}
            onChange={(e) => update('token_endpoint', e.target.value)}
            placeholder="absolute URL, or a path on the API's host"
            className={inputCls}
          />
        </label>
      )}

      <div className="sm:col-span-2 space-y-2">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <span className="text-xs text-zinc-400">
            Operations * <span className="text-zinc-500">— each one is a tool agents can call</span>
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setSpecOpen((v) => !v)}
              className="inline-flex items-center gap-1 rounded-md border border-zinc-700 hover:bg-zinc-800 px-2 py-1 text-xs text-zinc-200"
            >
              <FileJson className="h-3.5 w-3.5" /> Paste OpenAPI
            </button>
            <button
              type="button"
              onClick={() => publish([...drafts, emptyDraft()])}
              className="inline-flex items-center gap-1 rounded-md border border-zinc-700 hover:bg-zinc-800 px-2 py-1 text-xs text-zinc-200"
            >
              <Plus className="h-3.5 w-3.5" /> Operation
            </button>
          </div>
        </div>

        {specOpen && (
          <div className="rounded-md border border-zinc-800 bg-zinc-900/40 p-2.5 space-y-2">
            <div className="text-[11px] text-zinc-500">
              Paste the API's OpenAPI (or Swagger) document as JSON. Its operations are added
              here for you to check; nothing is fetched from the web.
            </div>
            <textarea
              value={specText}
              onChange={(e) => setSpecText(e.target.value)}
              rows={6}
              placeholder='{"openapi": "3.0.0", "paths": { … }}'
              className={inputCls + ' font-mono text-xs'}
            />
            <button
              type="button"
              onClick={onImport}
              disabled={!specText.trim() || importing}
              className="inline-flex items-center gap-1.5 rounded-md bg-violet-600 hover:bg-violet-500 px-3 py-1 text-xs text-white disabled:opacity-50"
            >
              {importing && <Loader2 className="h-3 w-3 animate-spin" />}
              Read operations
            </button>
          </div>
        )}
        {importNote && (
          <div className={'text-[11px] ' + (importNote.ok ? 'text-emerald-400' : 'text-red-400')}>
            {importNote.text}
          </div>
        )}

        {drafts.length === 0 && (
          <div className="rounded-md border border-dashed border-zinc-800 px-3 py-3 text-xs text-zinc-500">
            No operations yet. Add one, e.g. <span className="font-mono text-zinc-400">GET /orders/{'{number}'}</span>,
            or paste the API's OpenAPI document.
          </div>
        )}

        {drafts.map((d, i) => {
          const problem = draftProblem(d, names)
          return (
            <div key={i} className="rounded-md border border-zinc-800 bg-zinc-900/40 p-2.5 space-y-2">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => change(i, { open: !d.open })}
                  className="text-zinc-500 hover:text-zinc-300"
                  aria-label={d.open ? 'Fold' : 'Unfold'}
                >
                  {d.open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                </button>
                <select
                  value={d.method}
                  onChange={(e) => change(i, { method: e.target.value as APIOperation['method'] })}
                  className="rounded-md bg-zinc-900 border border-zinc-800 px-1.5 py-1 text-xs text-zinc-100 font-mono"
                >
                  {METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                </select>
                <input
                  value={d.path}
                  onChange={(e) => change(i, { path: e.target.value })}
                  placeholder="/orders/{number}"
                  className="flex-1 min-w-0 rounded-md bg-zinc-900 border border-zinc-800 px-2 py-1 text-xs text-zinc-100 font-mono focus:outline-none focus:border-violet-500"
                />
                <button
                  type="button"
                  onClick={() => publish(drafts.filter((_, j) => j !== i))}
                  className="text-zinc-500 hover:text-red-400"
                  aria-label="Remove operation"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-[minmax(0,12rem)_1fr] gap-2">
                <input
                  value={d.name}
                  onChange={(e) => change(i, { name: e.target.value })}
                  placeholder="tool_name"
                  className="rounded-md bg-zinc-900 border border-zinc-800 px-2 py-1 text-xs text-zinc-100 font-mono focus:outline-none focus:border-violet-500"
                />
                <input
                  value={d.description}
                  onChange={(e) => change(i, { description: e.target.value })}
                  placeholder="What it does — the agent reads this to choose it"
                  className="rounded-md bg-zinc-900 border border-zinc-800 px-2 py-1 text-xs text-zinc-100 focus:outline-none focus:border-violet-500"
                />
              </div>
              {d.open && (
                <label className="block text-[11px] text-zinc-500 space-y-1">
                  <span>
                    Inputs (JSON Schema). {'{placeholders}'} in the path are added for you; other
                    inputs go to the query for GET and DELETE, to a JSON body otherwise.
                  </span>
                  <textarea
                    value={d.schemaText}
                    onChange={(e) => change(i, { schemaText: e.target.value })}
                    rows={5}
                    className={inputCls + ' font-mono text-xs'}
                  />
                </label>
              )}
              {problem && <div className="text-[11px] text-amber-400">{problem}</div>}
            </div>
          )
        })}
      </div>
    </>
  )
}
