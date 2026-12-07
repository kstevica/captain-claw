// The owner's apps on an agent shared with me (agent_apps.py): the list, and
// one app running in a sandboxed frame. What I save goes to the app's table on
// the agent through Flight Deck's member routes (/fd/agent-apps/use): I see
// only my own records, the owner sees everyone's. An app that may write in the
// chat sends its message into my chat with the agent, as mine.
//
// The owner opens the same list for their own agent (use = OWNER_USE): their
// own records, through Flight Deck's owner routes.

import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, LayoutGrid, Loader2 } from 'lucide-react'
import { MEMBER_USE, type AppsUse, type MemberApp, type OpenedApp } from '../../services/agentApps'
import { FRAME_SANDBOX, attachBridge, frameSrc, newNonce } from '../../utils/appBridge'
import { useAuthStore } from '../../stores/authStore'

function AppIcon({ icon }: { icon: string }) {
  return (
    <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-xl text-violet-600 dark:text-violet-300" aria-hidden="true">
      {icon || <LayoutGrid className="h-[18px] w-[18px]" />}
    </span>
  )
}

export function MemberApps({ agentRef, ownerName, onSend, use = MEMBER_USE }: {
  agentRef: string
  ownerName: string
  /** Put the app's message in my chat with the agent (and close the apps). */
  onSend: (text: string, appName: string) => void
  /** A member's routes (default), or the owner's for their own agent. */
  use?: AppsUse
}) {
  const [apps, setApps] = useState<MemberApp[] | null>(null)
  const [error, setError] = useState('')
  const [opening, setOpening] = useState('')
  const [run, setRun] = useState<(OpenedApp & { nonce: string }) | null>(null)

  useEffect(() => {
    use.list(agentRef).then((r) => setApps(r.apps), (e) => setError(e instanceof Error ? e.message : 'Couldn’t load the apps'))
  }, [agentRef, use])

  const open = async (app: MemberApp) => {
    setOpening(app.id)
    setError('')
    try {
      setRun({ ...(await use.open(app.id)), nonce: newNonce() })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Couldn’t open the app')
    } finally {
      setOpening('')
    }
  }

  if (run) return <MemberAppRunner run={run} use={use} onBack={() => setRun(null)} onSend={onSend} />

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-4">
      <p className="mb-3 text-xs leading-relaxed text-zinc-500">
        {use.kind === 'owner'
          ? <>Your apps on this agent, to use yourself. What you save is kept as yours (“You” in each app’s Entries),
            apart from what the people who use the agent save; the agent sees it when you ask it.</>
          : <>Apps {ownerName || 'its owner'} made for the people this agent is shared with. What you save in one is yours:
            you and {ownerName || 'its owner'} can see it, and the agent when you ask it.</>}
      </p>
      {error && <div className="mb-3 rounded-xl border border-red-500/30 bg-red-500/5 px-3 py-2 text-xs text-red-600 dark:text-red-300">{error}</div>}
      {!apps ? (
        !error && <div className="flex justify-center py-10"><Loader2 className="h-5 w-5 animate-spin text-zinc-500" /></div>
      ) : apps.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-zinc-800 px-4 py-10 text-center text-sm text-zinc-500">No apps here yet.</div>
      ) : (
        <ul className="space-y-2">
          {apps.map((a) => (
            <li key={a.id}>
              <button type="button" onClick={() => void open(a)} disabled={!!opening}
                className="flex w-full items-center gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-3 text-left transition-colors hover:border-zinc-700 hover:bg-zinc-800/60 disabled:opacity-60">
                <AppIcon icon={a.icon} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium text-zinc-100">{a.name}</span>
                  {a.description && <span className="mt-0.5 block line-clamp-2 text-xs text-zinc-500">{a.description}</span>}
                </span>
                {opening === a.id && <Loader2 className="h-4 w-4 shrink-0 animate-spin text-zinc-500" />}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function MemberAppRunner({ run, use, onBack, onSend }: {
  run: OpenedApp & { nonce: string }
  use: AppsUse
  onBack: () => void
  onSend: (text: string, appName: string) => void
}) {
  const frame = useRef<HTMLIFrameElement | null>(null)
  const latest = useRef({ onBack, onSend })
  latest.current = { onBack, onSend }

  useEffect(() => {
    if (!frame.current) return
    const id = run.app.id
    const me = useAuthStore.getState().user
    return attachBridge(frame.current, run.nonce, {
      me: async () => ({ name: me?.display_name || me?.email || 'Me', kind: use.kind }),
      list: async ({ limit = 100, offset = 0, order = 'newest' }) => use.records(id, limit, offset, order),
      save: async (rows) => (await use.add(id, rows)).rows,
      update: async (rid, values) => (await use.update(id, rid, values)).row,
      remove: async (rid) => (await use.remove(id, rid)).ok,
      send: async (text) => {
        if (!run.app.chat) throw new Error('This app can’t write in the chat')
        latest.current.onSend(text, run.app.name)
        return true
      },
      close: () => latest.current.onBack(),
    })
  }, [run, use])

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex shrink-0 items-center gap-2 border-b border-zinc-800 px-3 py-2">
        <button type="button" onClick={onBack} aria-label="Back to the apps"
          className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100">
          <ArrowLeft className="h-4 w-4" />
        </button>
        <span className="text-lg" aria-hidden="true">{run.app.icon}</span>
        <span className="min-w-0 flex-1 truncate text-sm font-medium text-zinc-100">{run.app.name}</span>
      </div>
      <div className="min-h-0 flex-1 bg-white">
        <iframe ref={frame} title={run.app.name} src={frameSrc(run.url, run.nonce)} sandbox={FRAME_SANDBOX}
          allow="" referrerPolicy="no-referrer" className="h-full w-full border-0" />
      </div>
    </div>
  )
}
