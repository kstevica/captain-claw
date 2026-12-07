// The server form's "Public pages' visitors" box: whether visitors' calls use
// the owner's connection, each visitor's own key, or each visitor's own
// sign-in (visitor_accounts.py, public agents plan §5.15).

import { useState } from 'react'
import { Check, Copy, KeyRound, LogIn, UserRound } from 'lucide-react'
import type { MCPTransport, VisitorAuth, VisitorKeyKind, VisitorMode } from '../../stores/mcpStore'
import { KEY_KINDS, KEY_KIND_LABEL, visitorAuthProblem } from './visitorAuth'

const inputCls =
  'w-full rounded-md bg-zinc-900 border border-zinc-800 px-2.5 py-1.5 text-sm text-zinc-100 focus:outline-none focus:border-violet-500'

const MODES: { mode: VisitorMode; label: string; icon: typeof UserRound; note: string }[] = [
  { mode: '', label: 'Your connection', icon: UserRound,
    note: 'Visitors’ calls go out on your connection: the system sees you, whoever asks.' },
  { mode: 'key', label: 'Their own key', icon: KeyRound,
    note: 'Each visitor types their own key on the page. Their calls carry it instead of yours.' },
  { mode: 'oauth', label: 'Their own sign-in', icon: LogIn,
    note: 'Each visitor signs in to the system in a popup. Their calls go out as them.' },
]

interface Props {
  transport: MCPTransport
  value: VisitorAuth
  onChange: (next: VisitorAuth) => void
  callback: string
}

export function VisitorAuthFields({ transport, value, onChange, callback }: Props) {
  const [copied, setCopied] = useState(false)
  if (transport === 'stdio') return null
  const kinds = KEY_KINDS[transport]
  const kind: VisitorKeyKind = value.kind && kinds.includes(value.kind) ? value.kind : 'bearer'
  const set = (patch: Partial<VisitorAuth>) => onChange({ ...value, ...patch })
  const problem = visitorAuthProblem(transport, value)
  const current = MODES.find((m) => m.mode === (value.mode || '')) || MODES[0]

  async function copy() {
    try {
      await navigator.clipboard.writeText(callback)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch { /* no clipboard: the address is on screen */ }
  }

  return (
    <div className="rounded-md border border-zinc-800 bg-zinc-900/40 px-3 py-2.5 space-y-2.5">
      <div>
        <div className="text-xs font-medium text-zinc-300">Public pages’ visitors</div>
        <div className="text-[11px] text-zinc-500">
          When a public agent’s visitor uses a tool you ticked for them, whose account does it use?
          Your own agents always use your connection.
        </div>
      </div>
      <div role="radiogroup" aria-label="Whose account visitors use"
        className="inline-flex rounded-md border border-zinc-800 bg-zinc-900 p-0.5 flex-wrap">
        {MODES.map((m) => {
          const on = (value.mode || '') === m.mode
          const Icon = m.icon
          return (
            <button key={m.mode || 'owner'} type="button" role="radio" aria-checked={on}
              onClick={() => set({ mode: m.mode, kind: value.kind || 'bearer' })}
              className={'inline-flex items-center gap-1.5 rounded px-3 py-1 text-xs '
                + (on ? 'bg-violet-600 text-white' : 'text-zinc-400 hover:text-zinc-200')}>
              <Icon className="h-3.5 w-3.5" /> {m.label}
            </button>
          )
        })}
      </div>
      <div className="text-[11px] text-zinc-500">{current.note}</div>

      {value.mode && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="text-xs text-zinc-400 space-y-1 sm:col-span-2">
            <span>Name visitors see</span>
            <input value={value.title || ''} onChange={(e) => set({ title: e.target.value })}
              maxLength={80} placeholder="e.g. Acme Shop" className={inputCls} />
          </label>

          {value.mode === 'key' && (
            <>
              <div className="text-xs text-zinc-400 space-y-1 sm:col-span-2">
                <span>Where their key goes</span>
                <div className="flex">
                  <div className="inline-flex rounded-md border border-zinc-800 bg-zinc-900 p-0.5 flex-wrap">
                    {kinds.map((k) => (
                      <button key={k} type="button" onClick={() => set({ kind: k })}
                        className={'rounded px-3 py-1 text-xs '
                          + (kind === k ? 'bg-zinc-700 text-zinc-100' : 'text-zinc-400 hover:text-zinc-200')}>
                        {KEY_KIND_LABEL[k]}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
              {(kind === 'header' || kind === 'query') && (
                <label className="text-xs text-zinc-400 space-y-1">
                  <span>{kind === 'header' ? 'Header name' : 'Query parameter'} *</span>
                  <input value={value.name || ''} onChange={(e) => set({ name: e.target.value })}
                    placeholder={kind === 'header' ? 'X-Customer-Key' : 'api_key'} className={inputCls + ' font-mono'} />
                </label>
              )}
              <label className="text-xs text-zinc-400 space-y-1">
                <span>What to ask for</span>
                <input value={value.label || ''} onChange={(e) => set({ label: e.target.value })} maxLength={120}
                  placeholder={kind === 'basic' ? 'Your user name and password' : 'Your key'} className={inputCls} />
              </label>
              <label className="text-xs text-zinc-400 space-y-1 sm:col-span-2">
                <span>Where they find it (optional)</span>
                <input value={value.help || ''} onChange={(e) => set({ help: e.target.value })} maxLength={300}
                  placeholder="e.g. In the shop: Account → API keys" className={inputCls} />
              </label>
            </>
          )}

          {value.mode === 'oauth' && (
            <>
              {transport === 'api' ? (
                <>
                  <label className="text-xs text-zinc-400 space-y-1">
                    <span>Authorization address *</span>
                    <input value={value.authorize_url || ''} onChange={(e) => set({ authorize_url: e.target.value })}
                      placeholder="https://login.example.com/authorize" className={inputCls} />
                  </label>
                  <label className="text-xs text-zinc-400 space-y-1">
                    <span>Token address *</span>
                    <input value={value.token_url || ''} onChange={(e) => set({ token_url: e.target.value })}
                      placeholder="https://login.example.com/token" className={inputCls} />
                  </label>
                </>
              ) : (
                <div className="text-[11px] text-zinc-500 sm:col-span-2">
                  Flight Deck finds the server’s sign-in and registers itself, as for your own sign-in. Fill in a
                  client only if the server doesn’t let clients register.
                </div>
              )}
              <label className="text-xs text-zinc-400 space-y-1">
                <span>Client ID{transport === 'api' ? ' *' : ''}</span>
                <input value={value.client_id || ''} onChange={(e) => set({ client_id: e.target.value })}
                  className={inputCls} autoComplete="off" />
              </label>
              <label className="text-xs text-zinc-400 space-y-1">
                <span>Client secret</span>
                <input type="password" value={value.client_secret || ''}
                  onChange={(e) => set({ client_secret: e.target.value })} className={inputCls} autoComplete="new-password" />
              </label>
              <label className="text-xs text-zinc-400 space-y-1 sm:col-span-2">
                <span>Scope (optional)</span>
                <input value={value.scope || ''} onChange={(e) => set({ scope: e.target.value })}
                  placeholder="e.g. orders:read" className={inputCls} />
              </label>
              {callback && (
                <div className="text-xs text-zinc-400 space-y-1 sm:col-span-2">
                  <span>Redirect address to register with the system</span>
                  <div className="flex items-center gap-1.5">
                    <code className="flex-1 truncate rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-[12px] text-zinc-300">
                      {callback}
                    </code>
                    <button type="button" onClick={() => void copy()} aria-label="Copy the redirect address"
                      className="rounded-md border border-zinc-700 p-1.5 text-zinc-300 hover:bg-zinc-800">
                      {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}
      {value.mode && (
        <div className="text-[11px] text-zinc-500">
          Their calls carry only their own key or sign-in, never yours; fixed headers above still go. Flight Deck keeps
          each visitor’s key or sign-in encrypted, and you only ever see how many connected.
        </div>
      )}
      {problem && <div className="text-[11px] text-amber-400">{problem}</div>}
    </div>
  )
}
