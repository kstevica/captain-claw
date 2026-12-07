// The visitor's own accounts on the systems the agent uses (visitor_accounts,
// plan §5.15): where the page's owner chose that visitors use their own key
// or sign-in, the menu's "Connected accounts" connects them, and the chat
// offers it when the agent needed one that isn't connected (fd_account_needed).
// A key goes in a masked box and never comes back; a sign-in runs in a popup.

import { useEffect, useState } from 'react'
import { Check, KeyRound, LogIn, RotateCcw, Unplug, X } from 'lucide-react'
import type { VisitorAccount } from './api'
import {
  askAgainWithAccount, disconnectAccount, dismissAccountNeeded, flash, loadAccounts, saveAccountKey, signInAccount, useStore,
} from './store'
import { toMs } from './text'
import { Spinner } from './ui'

function since(iso: string): string {
  if (!iso) return ''
  const t = toMs(iso)
  const d = Math.floor(Math.max(0, Date.now() - t) / 86400000)
  if (d < 1) return 'today'
  if (d === 1) return 'yesterday'
  return `${d} days ago`
}

/** A key for one account: a masked box (and a user name for basic sign-in). */
function KeyForm({ a, onDone, autoFocus = false }: { a: VisitorAccount; onDone: () => void; autoFocus?: boolean }) {
  const [key, setKey] = useState('')
  const [user, setUser] = useState('')
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')
  const basic = a.kind === 'basic'
  const label = a.label || (basic ? 'Password' : `Your ${a.title} key`)
  const save = async () => {
    if (!key.trim() || (basic && !user.trim())) return
    setBusy(true)
    setProblem('')
    try {
      await saveAccountKey(a.server, key.trim(), user.trim())
      setKey('')
      flash(`Your ${a.title} account is connected.`)
      onDone()
    } catch (e) {
      setProblem((e as Error).message || 'Couldn’t save that.')
    } finally {
      setBusy(false)
    }
  }
  const box = 'block h-10 w-full rounded-xl bg-pub-surface px-3 text-[13px] text-pub-ink outline-none ring-1 ring-pub-line focus:ring-2 focus:ring-pub-accent'
  return (
    <form className="mt-2 space-y-2" onSubmit={(e) => { e.preventDefault(); void save() }}>
      {basic && (
        <input value={user} onChange={(e) => setUser(e.target.value)} autoFocus={autoFocus} autoComplete="off"
          spellCheck={false} maxLength={200} aria-label={`User name for ${a.title}`} placeholder="User name" className={box} />
      )}
      <input type="password" value={key} onChange={(e) => setKey(e.target.value)} autoFocus={autoFocus && !basic}
        autoComplete="new-password" spellCheck={false} maxLength={4096} aria-label={label} placeholder={label} className={box} />
      {a.help && <p className="text-[11.5px] leading-snug text-pub-faint">{a.help}</p>}
      {problem && <p className="text-[12px] text-pub-danger" role="alert">{problem}</p>}
      <div className="flex justify-end gap-1">
        <button type="button" onClick={onDone}
          className="rounded-full px-3 py-1.5 text-xs font-semibold text-pub-soft hover:bg-pub-hover">Cancel</button>
        <button type="submit" disabled={busy || !key.trim() || (basic && !user.trim())}
          className="inline-flex items-center gap-1 rounded-full bg-pub-accent px-3.5 py-1.5 text-xs font-semibold text-pub-accent-ink disabled:opacity-45">
          {busy ? <Spinner size={12} /> : <Check size={13} aria-hidden="true" />} Connect
        </button>
      </div>
    </form>
  )
}

function SignInButton({ a, compact = false }: { a: Pick<VisitorAccount, 'server' | 'title'>; compact?: boolean }) {
  const [busy, setBusy] = useState(false)
  const go = async () => {
    setBusy(true)
    try { await signInAccount(a.server, a.title) } finally { setBusy(false) }
  }
  return (
    <button type="button" onClick={() => void go()} disabled={busy}
      className={`inline-flex shrink-0 items-center gap-1.5 rounded-full bg-pub-accent font-semibold text-pub-accent-ink disabled:opacity-60 ${compact ? 'px-3 py-1.5 text-xs' : 'px-3.5 py-1.5 text-[13px]'}`}>
      {busy ? <Spinner size={12} /> : <LogIn size={13} aria-hidden="true" />} {busy ? 'Signing in…' : 'Sign in'}
    </button>
  )
}

function AccountRow({ a }: { a: VisitorAccount }) {
  const [typing, setTyping] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [working, setWorking] = useState(false)
  const Icon = a.mode === 'oauth' ? LogIn : KeyRound
  const disconnect = async () => {
    if (!confirm) { setConfirm(true); setTimeout(() => setConfirm(false), 3000); return }
    setWorking(true)
    try {
      await disconnectAccount(a.server)
      flash(`Your ${a.title} account is disconnected.`)
    } catch (e) {
      flash((e as Error).message || 'Couldn’t disconnect it.')
    } finally {
      setWorking(false)
      setConfirm(false)
    }
  }
  const at = a.connected ? since(a.connected_at) : ''
  return (
    <li className="rounded-2xl px-2 py-1.5 hover:bg-pub-hover" data-testid={`account-${a.server}`}>
      <div className="flex items-center gap-3">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-pub-raised text-pub-accent-text">
          <Icon size={17} aria-hidden="true" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="truncate text-[13px] font-medium text-pub-ink">{a.title}</div>
          <div className={`text-[11px] ${a.connected ? 'text-pub-accent-text' : 'text-pub-faint'}`}>
            {a.connected ? `Connected${at ? ` · ${at}` : ''}` : 'Not connected'}
          </div>
        </div>
        {!a.connected && a.mode === 'oauth' && <SignInButton a={a} compact />}
        {!a.connected && a.mode === 'key' && !typing && (
          <button type="button" onClick={() => setTyping(true)}
            className="shrink-0 rounded-full bg-pub-accent px-3 py-1.5 text-xs font-semibold text-pub-accent-ink">
            Add key
          </button>
        )}
        {a.connected && a.mode === 'key' && !typing && (
          <button type="button" onClick={() => setTyping(true)}
            className="shrink-0 rounded-full px-2.5 py-1 text-xs font-semibold text-pub-accent-text hover:bg-pub-accent-soft">
            Replace
          </button>
        )}
        {a.connected && (
          <button type="button" onClick={() => void disconnect()} disabled={working}
            className={`pub-icon-btn h-8 w-8 shrink-0 ${confirm ? 'bg-pub-danger/12 text-pub-danger' : 'text-pub-faint hover:bg-pub-raised hover:text-pub-ink'}`}
            aria-label={confirm ? `Confirm: disconnect ${a.title}` : `Disconnect ${a.title}`}
            title={confirm ? 'Click again to disconnect' : 'Disconnect'}>
            {working ? <Spinner size={14} /> : <Unplug size={15} />}
          </button>
        )}
      </div>
      {typing && <KeyForm a={a} autoFocus onDone={() => setTyping(false)} />}
    </li>
  )
}

/** The menu's section: shown only when the page offers an account. */
export function AccountsSection() {
  const title = useStore((s) => s.page?.title || 'the agent')
  const accounts = useStore((s) => s.accounts)
  const available = useStore((s) => s.accountsAvailable)
  useEffect(() => { void loadAccounts() }, [])
  if (!accounts?.length) return null
  return (
    <section className="px-5 py-4" aria-labelledby="accounts-heading">
      <h2 id="accounts-heading" className="mb-2.5 text-xs font-semibold uppercase tracking-[0.08em] text-pub-faint">
        Connected accounts
      </h2>
      <p className="text-[13px] leading-relaxed text-pub-soft">
        Some of {title}’s tools work on your own account on these systems, so they know it’s you. What you connect is
        kept sealed, used only for your requests, and never shown to the agent.
      </p>
      {!available && (
        <p className="mt-3 rounded-2xl bg-pub-raised px-3.5 py-3 text-[13px] text-pub-soft">
          This page can’t keep accounts right now. Tell the person who runs it.
        </p>
      )}
      <ul className="-mx-2 mt-3 space-y-0.5">
        {accounts.map((a) => <AccountRow key={a.server} a={a} />)}
      </ul>
    </section>
  )
}

/** In the chat, above the box: the agent needed an account that isn't
 *  connected. Connect it right here, then ask again. */
export function AccountNeededCard() {
  const need = useStore((s) => s.accountNeeded)
  const account = useStore((s) => s.accounts?.find((a) => a.server === s.accountNeeded?.server) || null)
  const agent = useStore((s) => s.page?.title || 'The agent')
  // The key box belongs to one account: another card starts closed.
  const [typingFor, setTypingFor] = useState('')
  if (!need) return null
  const typing = typingFor === need.server
  const name = account?.title || need.title
  return (
    <div className="pub-rise mb-2 rounded-2xl bg-pub-surface py-2 pr-1.5 pl-3 text-[13px] shadow-sm ring-1 ring-pub-line"
      role="status" aria-live="polite" data-testid="account-needed">
      <div className="flex items-center gap-2.5">
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-pub-accent-soft text-pub-accent-text" aria-hidden="true">
          {need.connected ? <Check size={15} /> : need.mode === 'oauth' ? <LogIn size={15} /> : <KeyRound size={15} />}
        </span>
        <p className="min-w-0 flex-1 leading-snug text-pub-ink">
          {need.connected
            ? <>Your <span className="font-semibold">{name}</span> account is connected.</>
            : <>{agent} needs your <span className="font-semibold">{name}</span> account for that.</>}
        </p>
        {need.connected && (
          <button type="button" onClick={askAgainWithAccount}
            className="inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold text-pub-accent-text hover:bg-pub-accent-soft">
            <RotateCcw size={13} aria-hidden="true" /> Ask again
          </button>
        )}
        {!need.connected && need.mode === 'oauth' && <SignInButton a={{ server: need.server, title: name }} compact />}
        {!need.connected && need.mode === 'key' && !typing && (
          <button type="button" onClick={() => setTypingFor(need.server)} disabled={!account}
            className="shrink-0 rounded-full bg-pub-accent px-3 py-1.5 text-xs font-semibold text-pub-accent-ink disabled:opacity-45">
            Add key
          </button>
        )}
        <button type="button" onClick={dismissAccountNeeded}
          className="pub-icon-btn h-7 w-7 shrink-0 text-pub-faint hover:bg-pub-hover hover:text-pub-ink" aria-label="Dismiss">
          <X size={14} />
        </button>
      </div>
      {typing && account && (
        <div className="pr-1.5 pb-1">
          <KeyForm a={account} autoFocus onDone={() => setTypingFor('')} />
        </div>
      )}
    </div>
  )
}
