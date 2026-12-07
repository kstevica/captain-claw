// New access codes: for people or for AI agents, how many, a label, each
// one's daily limits, an expiry and (when the owner has more public agents)
// which others they open. Then the codes, ready to copy, send or download.

import { useState } from 'react'
import { Bot, Download, KeyRound, Link2, Sparkles, User } from 'lucide-react'
import {
  createCodes, pageUrl, saveBlob, type CodeKind, type NewCode, type PublicState,
} from '../../services/publicAgents'
import { Button, inputCls, labelCls } from '../console/parts'
import { CopyButton, InnerDialog } from './bits'
import { EXPIRY_CHOICES, compact, expiryIso, tomorrowValue, type ExpiryChoice } from './when'

const COUNTS = [1, 5, 10, 25, 100]

function csvCell(text: string): string {
  const safe = /^[=+\-@\t\r]/.test(text) ? `'${text}` : text
  return /[",\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe
}

function toCsv(codes: NewCode[]): string {
  const rows = codes.map((c) => [c.label, c.code, pageUrl(c.link), c.expires_at].map(csvCell).join(','))
  return ['label,code,link,expires_at', ...rows].join('\n') + '\n'
}

function Limit({ id, label, value, onChange, hint }: {
  id: string; label: string; value: string; onChange: (v: string) => void; hint: string
}) {
  return (
    <div>
      <label htmlFor={id} className={labelCls}>{label}</label>
      <input id={id} className={inputCls} inputMode="numeric" value={value}
        onChange={(e) => onChange(e.target.value.replace(/[^\d]/g, '').slice(0, 10))} />
      <p className="mt-1 text-[11px] text-zinc-500">{hint}</p>
    </div>
  )
}

export function CreateCodes({ st, onClose, onMade }: {
  st: PublicState
  onClose: () => void
  /** Codes were made: reload the list. */
  onMade: () => void
}) {
  const room = Math.max(0, Math.min(st.limits.max_per_request, st.limits.max_codes - st.codes.length))
  const [count, setCount] = useState(String(Math.min(1, room)))
  const [label, setLabel] = useState('')
  const [kind, setKind] = useState<CodeKind>('person')
  const [msgs, setMsgs] = useState(String(st.limits.default_messages_per_day))
  const [toks, setToks] = useState(String(st.limits.default_tokens_per_day))
  const agents = st.public?.agents
  const mcpUrl = st.public ? pageUrl(st.public.mcp_path) : ''
  /** A person's or an agent's daily limits, as the page sets them. */
  const pick = (k: CodeKind) => {
    setKind(k)
    setMsgs(String(k === 'agent' ? agents?.messages_per_day ?? 0 : st.limits.default_messages_per_day))
    setToks(String(k === 'agent' ? agents?.tokens_per_day ?? 0 : st.limits.default_tokens_per_day))
  }
  const [expiry, setExpiry] = useState<ExpiryChoice>('never')
  const [date, setDate] = useState(tomorrowValue())
  const [also, setAlso] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [made, setMade] = useState<NewCode[] | null>(null)

  const n = Number(count) || 0
  const valid = n >= 1 && n <= room && msgs !== '' && toks !== '' && (expiry !== 'date' || !!date)

  const make = async () => {
    setBusy(true)
    setError('')
    try {
      const r = await createCodes(st.agent_ref, {
        count: n, label: label.trim(), messages_per_day: Number(msgs), tokens_per_day: Number(toks),
        expires_at: expiryIso(expiry, date), also, kind,
      })
      setMade(r.codes)
      onMade()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t make the codes')
    } finally {
      setBusy(false)
    }
  }

  if (made) {
    const all = made.map((c) => [c.label, c.code, pageUrl(c.link)].filter(Boolean).join('\t')).join('\n')
    return (
      <InnerDialog
        title={made.length === 1 ? 'Your new code' : `${made.length} new codes`}
        icon={Sparkles}
        onClose={onClose}
        wide
        footer={(
          <>
            {made.length > 1 && (
              <Button icon={Download} onClick={() => saveBlob(new Blob([toCsv(made)], { type: 'text/csv' }),
                `${st.public?.slug || 'public'}-new-codes.csv`)}>CSV</Button>
            )}
            {made.length > 1 && <CopyButton text={all} label="Copy all" boxed />}
            <Button variant="primary" onClick={onClose}>Done</Button>
          </>
        )}
      >
        {kind === 'agent' ? (
          <div className="mb-3 space-y-2 text-sm leading-relaxed text-zinc-400">
            <p>Give the software its code and this MCP address. It signs in with the code, or sends it as a bearer key. The code list keeps them, so you can copy them again later.</p>
            <div className="flex items-center gap-1 rounded-xl border border-zinc-700 bg-zinc-950 py-1 pl-3 pr-1">
              <code className="min-w-0 flex-1 truncate font-mono text-xs text-zinc-200">{mcpUrl}</code>
              <CopyButton text={mcpUrl} compact label="Copy MCP address" />
            </div>
            {!agents?.on && <p className="text-[11px] text-amber-700 dark:text-amber-300">AI agents can’t connect yet: turn it on in Settings → Other AI agents.</p>}
          </div>
        ) : (
          <p className="mb-3 text-sm leading-relaxed text-zinc-400">
            Give each person their own code, or the link with the code in it. The code list keeps them, so you can copy them again later.
          </p>
        )}
        <ul className="divide-y divide-zinc-800/80 overflow-hidden rounded-xl border border-zinc-800">
          {made.map((c) => (
            <li key={c.id} className="flex items-center gap-3 px-3.5 py-2.5">
              <span className="min-w-0 flex-1 truncate text-sm text-zinc-300">{c.label || 'Code'}</span>
              <span className="font-mono text-sm tracking-wide text-zinc-100">{c.code}</span>
              <CopyButton text={c.code} compact label="Copy code" />
              <CopyButton text={pageUrl(c.link)} compact icon={Link2} label="Copy link with the code" />
            </li>
          ))}
        </ul>
      </InnerDialog>
    )
  }

  return (
    <InnerDialog
      title="New access codes"
      icon={KeyRound}
      onClose={onClose}
      wide
      footer={(
        <>
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="primary" icon={KeyRound} busy={busy} disabled={!valid} onClick={make}>
            {n > 1 ? `Make ${n} codes` : 'Make the code'}
          </Button>
        </>
      )}
    >
      <div className="space-y-5">
        <p className="text-sm leading-relaxed text-zinc-400">
          Each code is one visitor, with their own private conversations and files. Their turns count against your daily allowance too.
        </p>
        <div>
          <span className={labelCls}>For</span>
          <div role="radiogroup" aria-label="Who the codes are for" className="grid gap-2 sm:grid-cols-2">
            {([['person', User, 'People', 'They chat on the page.'],
              ['agent', Bot, 'AI agents', 'Software that connects over MCP.']] as const).map(([k, Icon, title, text]) => (
              <button key={k} type="button" role="radio" aria-checked={kind === k} onClick={() => pick(k)}
                className={`flex items-start gap-2.5 rounded-xl border px-3 py-2.5 text-left transition-colors ${kind === k
                  ? 'border-violet-500/60 bg-violet-500/10' : 'border-zinc-800 hover:border-zinc-600'}`}>
                <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${kind === k ? 'text-violet-600 dark:text-violet-300' : 'text-zinc-500'}`} />
                <span className="min-w-0">
                  <span className={`block text-sm font-medium ${kind === k ? 'text-violet-700 dark:text-violet-200' : 'text-zinc-200'}`}>{title}</span>
                  <span className="block text-xs text-zinc-500">{text}</span>
                </span>
              </button>
            ))}
          </div>
          {kind === 'agent' && !agents?.on && (
            <p className="mt-2 text-[11px] text-amber-700 dark:text-amber-300">AI agents can’t connect until you turn it on in Settings → Other AI agents.</p>
          )}
        </div>
        {room === 0 && (
          <p className="rounded-xl border border-amber-500/30 bg-amber-500/5 px-3.5 py-2.5 text-sm text-amber-700 dark:text-amber-300">
            This agent has {st.limits.max_codes} codes, the most it can have. Delete some first.
          </p>
        )}
        <div className="grid gap-5 sm:grid-cols-2">
          <div>
            <label htmlFor="nc-count" className={labelCls}>How many</label>
            <input id="nc-count" className={inputCls} inputMode="numeric" value={count}
              onChange={(e) => setCount(e.target.value.replace(/[^\d]/g, '').slice(0, 4))} />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {COUNTS.filter((c) => c <= room).map((c) => (
                <button key={c} type="button" onClick={() => setCount(String(c))}
                  className={`rounded-lg border px-2.5 py-1 text-xs font-medium tabular-nums transition-colors ${n === c
                    ? 'border-violet-500/50 bg-violet-500/15 text-violet-700 dark:text-violet-200'
                    : 'border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200'}`}>{c}</button>
              ))}
            </div>
          </div>
          <div>
            <label htmlFor="nc-label" className={labelCls}>Label <span className="font-normal text-zinc-600">(for you)</span></label>
            <input id="nc-label" className={inputCls} value={label} maxLength={80} placeholder="Client, workshop, Maja…"
              onChange={(e) => setLabel(e.target.value)} />
            <p className="mt-1 text-[11px] text-zinc-500">{n > 1 ? `Numbered: ${label.trim() || 'Client'} 1, ${label.trim() || 'Client'} 2…` : 'Only you see it.'}</p>
          </div>
          <Limit id="nc-msgs" label="Messages a day, each" value={msgs} onChange={setMsgs}
            hint={msgs === '0' ? 'No limit' : '0 for no limit'} />
          <Limit id="nc-toks" label="Tokens a day, each" value={toks} onChange={setToks}
            hint={toks === '0' ? 'No limit' : `About ${compact(Number(toks) || 0)} · 0 for no limit`} />
        </div>

        <div>
          <span className={labelCls}>Expires</span>
          <div className="flex flex-wrap items-center gap-1.5">
            {EXPIRY_CHOICES.map((c) => (
              <button key={c.value} type="button" onClick={() => setExpiry(c.value)} aria-pressed={expiry === c.value}
                className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${expiry === c.value
                  ? 'border-violet-500/50 bg-violet-500/15 text-violet-700 dark:text-violet-200'
                  : 'border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200'}`}>{c.label}</button>
            ))}
            {expiry === 'date' && (
              <input type="date" aria-label="Expiry date" value={date} min={tomorrowValue()}
                onChange={(e) => setDate(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-violet-500/60 focus:outline-none dark:[color-scheme:dark]" />
            )}
          </div>
        </div>

        {st.others.length > 0 && (
          <div>
            <span className={labelCls}>Also opens</span>
            <p className="mb-2 text-[11px] text-zinc-500">The visitor picks which one to talk to, and can switch any time.</p>
            <div className="space-y-1.5">
              {st.others.map((o) => {
                const on = also.includes(o.ref)
                return (
                  <label key={o.ref} className={`flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2 transition-colors ${on
                    ? 'border-violet-500/50 bg-violet-500/10' : 'border-zinc-800 hover:border-zinc-600'}`}>
                    <input type="checkbox" checked={on} className="accent-violet-600"
                      onChange={() => setAlso(on ? also.filter((r) => r !== o.ref) : [...also, o.ref])} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm text-zinc-200">{o.title}</span>
                      <span className="block truncate font-mono text-[11px] text-zinc-500">/a/{o.slug}</span>
                    </span>
                    {o.paused && <span className="text-[11px] text-amber-600 dark:text-amber-400">Paused</span>}
                  </label>
                )
              })}
            </div>
          </div>
        )}
        {error && <p role="alert" className="text-sm text-red-600 dark:text-red-400">{error}</p>}
      </div>
    </InnerDialog>
  )
}
