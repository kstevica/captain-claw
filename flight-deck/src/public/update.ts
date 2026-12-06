// The deck's update notice on the visitor's page (the deck's own pages show
// the same, DeckUpdateNotice): a note while a new version is tried, a
// countdown before the chat pauses, "Updating…" while the deck is away, and a
// moment's "back" after. Asked every 15 seconds while the chat is open and in
// view, every 3 while an update is under way. The store (setUpdating) keeps
// the chat reconnecting through it instead of giving up.

import { useEffect } from 'react'
import { create } from 'zustand'
import { getUpdateNotice, type ApiError, type UpdateNotice } from './api'
import { freshToken, renewSession, setUpdating } from './store'

export interface UpdateView {
  level: UpdateNotice['level']
  /** Which update (its start), to tell one from the next. */
  id: number | null
  /** When the chat pauses, on this browser's clock (during the countdown). */
  pausesAt: number
  /** Following an update and the deck doesn't answer: it's restarting. */
  away: boolean
  /** The update just ended: ``done`` (the new version) or how else it ended. */
  back: string | null
  /** The "on its way" note the visitor closed (that update's id). */
  closed: number | null
}

export const useUpdate = create<UpdateView>(() => ({
  level: 'none', id: null, pausesAt: 0, away: false, back: null, closed: null,
}))

const QUIET_MS = 15_000
const ACTIVE_MS = 3_000
const BACK_SHOWN_MS = 12_000

/** The update whose pause this page saw coming: the one it hears the end of. */
let following: number | null = null
let backTimer: ReturnType<typeof setTimeout> | null = null

export function closeSoon(): void {
  useUpdate.setState({ closed: useUpdate.getState().id })
}

export function closeBack(): void {
  if (backTimer) { clearTimeout(backTimer); backTimer = null }
  useUpdate.setState({ back: null })
}

function heard(n: UpdateNotice): void {
  const id = n.id ?? null
  if (n.level === 'restart') {
    following = id
    setUpdating(true)
    useUpdate.setState({ level: 'restart', id, away: false, back: null,
      pausesAt: Date.now() + Math.max(0, n.seconds_left ?? 0) * 1000 })
    return
  }
  if (n.level === 'none' && following !== null) {
    const ended = n.last && n.last.id === following ? n.last.phase : 'done'
    following = null
    setUpdating(false)
    useUpdate.setState({ level: 'none', id, away: false, back: ended || 'done' })
    if (backTimer) clearTimeout(backTimer)
    backTimer = setTimeout(closeBack, BACK_SHOWN_MS)
    return
  }
  useUpdate.setState({ level: n.level, id, away: false })
}

/** Ask the deck now and then while the chat is open. */
export function useUpdatePoll(enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return
    let alive = true
    let timer: ReturnType<typeof setTimeout> | null = null
    const ask = async (): Promise<void> => {
      timer = null
      if (!alive) return
      if (document.visibilityState === 'visible') {
        try {
          heard(await getUpdateNotice(await freshToken()))
        } catch (e) {
          if (!alive) return
          // Restarting (no answer), or the token ended with it.
          if ((e as ApiError).status === 401) void renewSession()
          if (following !== null) useUpdate.setState({ away: true })
        }
      }
      if (!alive) return
      const { level, away } = useUpdate.getState()
      timer = setTimeout(() => void ask(), level !== 'none' || away ? ACTIVE_MS : QUIET_MS)
    }
    const onVisible = (): void => {
      if (document.visibilityState !== 'visible' || !timer) return
      clearTimeout(timer)
      void ask()
    }
    document.addEventListener('visibilitychange', onVisible)
    void ask()
    return () => {
      alive = false
      if (timer) clearTimeout(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [enabled])
}
