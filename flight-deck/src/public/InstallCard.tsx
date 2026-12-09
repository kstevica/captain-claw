// "Add to your Home Screen", above the message box (install.ts says when).
// iPhone and iPad: where Safari keeps it, and that notifications need it.
// Android: the browser's own install dialog, or where its menu keeps it.

import { EllipsisVertical, Share, SquarePlus } from 'lucide-react'
import { EMBED } from './api'
import { appleDevice, installLater, installNow, useInstall } from './install'
import { useStore } from './store'

const APPLE = appleDevice()

export function InstallCard() {
  const wanted = useInstall((s) => s.wanted)
  const prompt = useInstall((s) => !!s.prompt)
  const replied = useStore((s) => s.messages.some((m) => m.role === 'assistant'))
  const remembered = useStore((s) => !!s.remembered)
  const title = useStore((s) => s.page?.title || 'this agent')
  if (EMBED || !wanted || !replied || remembered) return null

  return (
    <div className="pub-rise mb-2 flex items-start gap-2.5 rounded-2xl bg-pub-surface py-2.5 pr-2 pl-3 text-[13px] shadow-sm ring-1 ring-pub-line"
      role="status" data-testid="install-card">
      <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-pub-accent-soft text-pub-accent-text" aria-hidden="true">
        <SquarePlus size={15} />
      </span>
      <div className="min-w-0 flex-1 leading-snug">
        <p className="font-semibold text-pub-ink">Add {title} to your Home Screen</p>
        {APPLE ? (
          <>
            <p className="mt-0.5 text-pub-soft">
              Tap <Share size={13} className="inline -mt-0.5" aria-label="Share" /> Share (or ••• first), then “Add to
              Home Screen”. It opens like an app and can notify you of replies.
            </p>
            <p className="mt-1 text-xs text-pub-faint">It may ask for your code once there.</p>
          </>
        ) : prompt ? (
          <p className="mt-0.5 text-pub-soft">It opens like an app, straight into this chat.</p>
        ) : (
          <p className="mt-0.5 text-pub-soft">
            Open the browser’s menu <EllipsisVertical size={13} className="inline -mt-0.5" aria-label="menu" /> and tap
            “Add to Home screen” or “Install”. It opens like an app, straight into this chat.
          </p>
        )}
      </div>
      <div className="flex shrink-0 items-center gap-1">
        {!APPLE && prompt && (
          <button type="button" onClick={() => void installNow()}
            className="rounded-full bg-pub-accent px-3 py-1.5 text-xs font-semibold text-pub-accent-ink hover:opacity-90">
            Add
          </button>
        )}
        <button type="button" onClick={installLater}
          className="rounded-full px-2.5 py-1.5 text-xs font-semibold text-pub-soft hover:bg-pub-hover hover:text-pub-ink">
          Not now
        </button>
      </div>
    </div>
  )
}
