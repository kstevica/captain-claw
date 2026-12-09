// The page's own Telegram bot (public_telegram_routes.py): the owner makes a
// bot with @BotFather and pastes its token here; Flight Deck reads the bot's
// messages and each Telegram user who writes to it is a visitor of this page,
// with the same codes, limits and privacy as the page. Saved on its own, not
// with the settings form: the token goes once and never comes back.

import { useEffect, useState } from 'react'
import { ExternalLink, Send, TriangleAlert } from 'lucide-react'
import {
  connectTelegram, disconnectTelegram, getTelegram, type TelegramState,
} from '../../services/publicAgents'
import { Button } from '../console/parts'

// A BotFather token: the bot's number, a colon, then its secret.
const TOKEN_RE = /^\d{5,15}:[A-Za-z0-9_-]{30,}$/

export function TelegramCard({ agentRef, anyone, title }: {
  agentRef: string
  /** "Anyone with the link": a new Telegram user starts at once (else they send a code). */
  anyone: boolean
  title: string
}) {
  const [st, setSt] = useState<TelegramState | null>(null)
  const [token, setToken] = useState('')
  const [busy, setBusy] = useState<'' | 'connect' | 'disconnect'>('')
  const [problem, setProblem] = useState('')

  useEffect(() => {
    let live = true
    getTelegram(agentRef).then((s) => { if (live) setSt(s) })
      .catch((e: Error) => { if (live) setProblem(e.message) })
    return () => { live = false }
  }, [agentRef])

  const tokenBad = token.trim() !== '' && !TOKEN_RE.test(token.trim())

  const connect = async () => {
    setBusy('connect')
    setProblem('')
    try {
      setSt(await connectTelegram(agentRef, token.trim()))
      setToken('')
    } catch (e) {
      setProblem((e as Error).message)
    } finally {
      setBusy('')
    }
  }

  const disconnect = async () => {
    if (!window.confirm(`Disconnect @${st?.bot_username}? People who write to it get no answer until you connect a bot again. Their conversations stay.`)) return
    setBusy('disconnect')
    setProblem('')
    try {
      setSt(await disconnectTelegram(agentRef))
    } catch (e) {
      setProblem((e as Error).message)
    } finally {
      setBusy('')
    }
  }

  if (!st) {
    return problem
      ? <p className="text-xs text-amber-600 dark:text-amber-400">{problem}</p>
      : <p className="text-xs text-zinc-500">Loading…</p>
  }

  if (st.connected) {
    return (
      <div className="space-y-3" data-testid="telegram-connected">
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-3">
          <span className={`h-2 w-2 shrink-0 rounded-full ${st.status === 'running' ? 'bg-emerald-500' : st.status === 'error' ? 'bg-amber-500' : 'bg-zinc-500'}`}
            aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium text-zinc-100">{st.bot_name || st.bot_username}</p>
            <p className="truncate font-mono text-xs text-zinc-500">@{st.bot_username}</p>
          </div>
          {st.link && (
            <a href={st.link} target="_blank" rel="noreferrer"
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium text-violet-600 hover:bg-violet-500/10 dark:text-violet-300">
              Open in Telegram <ExternalLink className="h-3 w-3" />
            </a>
          )}
        </div>
        <p className="text-[11px] leading-relaxed text-zinc-500">
          {st.status === 'running'
            ? `Answering on Telegram${st.visitors ? ` · ${st.visitors.toLocaleString()} ${st.visitors === 1 ? 'person has' : 'people have'} written` : ''}. `
            : st.status === 'error' ? '' : 'Not answering while the page is private. '}
          {anyone
            ? 'Anyone who writes to the bot becomes a visitor with a code of their own, as on the page.'
            : 'People who write to the bot are asked for their code first.'}
        </p>
        {st.status === 'error' && st.error && (
          <p className="flex items-start gap-1.5 rounded-xl border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-[11px] leading-relaxed text-amber-700 dark:text-amber-300">
            <TriangleAlert className="mt-0.5 h-3 w-3 shrink-0" />{st.error}
          </p>
        )}
        {problem && <p className="text-xs text-amber-600 dark:text-amber-400">{problem}</p>}
        <div className="flex justify-end">
          <Button variant="ghost" busy={busy === 'disconnect'} onClick={() => void disconnect()}>Disconnect</Button>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-3" data-testid="telegram-connect">
      <ol className="list-decimal space-y-1 pl-5 text-xs leading-relaxed text-zinc-400">
        <li>In Telegram, open <a href="https://t.me/BotFather" target="_blank" rel="noreferrer" className="font-medium text-violet-600 underline-offset-2 hover:underline dark:text-violet-300">@BotFather</a> and send <code className="font-mono">/newbot</code>.</li>
        <li>Give it a name (people see it, e.g. “{title}”) and a username ending in “bot”.</li>
        <li>Paste the token BotFather sends here. Use a new bot: one that another program reads won’t answer.</li>
      </ol>
      <div className="flex flex-col gap-2 sm:flex-row">
        <input value={token} onChange={(e) => setToken(e.target.value)} placeholder="123456789:AA…"
          aria-label="Bot token" autoComplete="off" spellCheck={false} type="password"
          className={`min-w-0 flex-1 rounded-xl border bg-zinc-950 px-3 py-2 font-mono text-sm text-zinc-100 placeholder-zinc-600 focus:outline-none focus:ring-2 ${tokenBad
            ? 'border-amber-500/70 focus:ring-amber-500/15' : 'border-zinc-700 focus:border-violet-500/60 focus:ring-violet-500/15'}`} />
        <Button variant="primary" busy={busy === 'connect'} disabled={!token.trim() || tokenBad} onClick={() => void connect()}>
          <Send className="mr-1.5 h-3.5 w-3.5" />Connect
        </Button>
      </div>
      {tokenBad && <p className="text-[11px] text-amber-600 dark:text-amber-400">That doesn’t look like a bot token: a number, a colon, then a long code.</p>}
      {problem && <p className="text-xs text-amber-600 dark:text-amber-400">{problem}</p>}
      <p className="text-[11px] leading-relaxed text-zinc-500">The token is kept sealed on this deck and never shown again.</p>
    </div>
  )
}
