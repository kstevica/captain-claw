// What a visitor sees of a deck update (update.ts), at the top of the chat:
// a note they can close while it's on its way, a countdown they can't before
// the chat pauses, "Updating…" while it's away, and a moment's "back".

import { useEffect, useState } from 'react'
import { CheckCircle2, Info, Loader2, RefreshCw, X } from 'lucide-react'
import { closeBack, closeSoon, useUpdate, useUpdatePoll } from './update'

const clock = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`

const CARD = 'pub-rise pointer-events-auto flex w-full items-start gap-3 rounded-2xl bg-pub-surface px-4 py-3 text-[13.5px] shadow-lg ring-1'

function useSecondsLeft(pausesAt: number, counting: boolean): number {
  const left = () => Math.max(0, Math.ceil((pausesAt - Date.now()) / 1000))
  const [seconds, setSeconds] = useState(left)
  useEffect(() => {
    if (!counting) return
    const tick = () => setSeconds(Math.max(0, Math.ceil((pausesAt - Date.now()) / 1000)))
    tick()
    const t = setInterval(tick, 1000)
    return () => clearInterval(t)
  }, [pausesAt, counting])
  return seconds
}

function CloseButton({ onClick }: { onClick: () => void }) {
  return (
    <button type="button" onClick={onClick} aria-label="Close"
      className="pub-icon-btn -mr-1.5 -mt-0.5 h-7 w-7 shrink-0 text-pub-faint hover:bg-pub-hover hover:text-pub-ink">
      <X size={14} />
    </button>
  )
}

export function UpdateNotice() {
  useUpdatePoll(true)
  const { level, id, pausesAt, away, back, closed } = useUpdate()
  const restarting = level === 'restart' || away
  const seconds = useSecondsLeft(pausesAt, level === 'restart' && !away)
  const soon = level === 'soon' && closed !== id && !away
  if (!restarting && !soon && !back) return null

  return (
    // Below the chat's header (its name and "Updating…" stay in view).
    <div className="pointer-events-none fixed inset-x-0 top-[calc(env(safe-area-inset-top)+4.5rem)] z-50 flex justify-center px-4">
      <div className="w-full max-w-md">
        {restarting && (
          <div role="alert" data-testid="update-countdown" className={`${CARD} ring-pub-warn/30`}>
            {!away && seconds > 0 ? (
              <>
                <RefreshCw size={17} className="mt-0.5 shrink-0 text-pub-warn" aria-hidden="true" />
                <div className="min-w-0 leading-relaxed">
                  <p className="font-semibold text-pub-ink">
                    The chat pauses in <span className="tabular-nums">{clock(seconds)}</span> for a short update
                  </p>
                  <p className="mt-0.5 text-[13px] text-pub-soft">
                    It comes back by itself, and your conversation is kept. A reply still being written then
                    stops; you can ask again after.
                  </p>
                </div>
              </>
            ) : (
              <>
                <Loader2 size={17} className="mt-0.5 shrink-0 animate-spin text-pub-warn" aria-hidden="true" />
                <div className="min-w-0 leading-relaxed">
                  <p className="font-semibold text-pub-ink">Updating…</p>
                  <p className="mt-0.5 text-[13px] text-pub-soft">
                    The chat comes back by itself in a moment, and your conversation is kept.
                  </p>
                </div>
              </>
            )}
          </div>
        )}

        {soon && (
          <div role="status" data-testid="update-soon" className={`${CARD} ring-pub-line`}>
            <Info size={17} className="mt-0.5 shrink-0 text-pub-accent-text" aria-hidden="true" />
            <p className="min-w-0 flex-1 leading-relaxed text-pub-ink">
              A short update is on its way. You’ll see a countdown before the chat pauses.
            </p>
            <CloseButton onClick={closeSoon} />
          </div>
        )}

        {back && !restarting && (
          <div role="status" data-testid="update-back" className={`${CARD} ring-pub-line`}>
            <CheckCircle2 size={17} className="mt-0.5 shrink-0 text-pub-ok" aria-hidden="true" />
            <div className="min-w-0 flex-1 leading-relaxed text-pub-ink">
              <p>The chat is back.</p>
              {back === 'done' && (
                <button type="button" onClick={() => window.location.reload()}
                  className="mt-0.5 text-[13px] font-semibold text-pub-accent-text hover:underline">
                  Reload the page for the newest version
                </button>
              )}
            </div>
            <CloseButton onClick={closeBack} />
          </div>
        )}
      </div>
    </div>
  )
}
