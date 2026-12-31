import { create } from 'zustand'
import { queueSave, registerHydrator } from '../services/settingsSync'
import { useAuthStore } from './authStore'
import { parseFeel, type FeelPick } from '../services/feels'

// The "I feel…" pick of the chat box, per agent ("auto" is not stored: no
// entry means the usual). Synced with the user's deck settings, so the pick
// follows them to another device.

const STORAGE_KEY = 'fd:feel'

function clean(raw: unknown): Record<string, FeelPick> {
  const out: Record<string, FeelPick> = {}
  if (raw && typeof raw === 'object') {
    for (const [agent, pick] of Object.entries(raw as Record<string, unknown>)) {
      const p = parseFeel(pick)
      if (p !== 'auto') out[agent] = p
    }
  }
  return out
}
function load(): Record<string, FeelPick> {
  try { return clean(JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}')) } catch { return {} }
}
function save(byAgent: Record<string, FeelPick>) {
  const val = JSON.stringify(byAgent)
  try { localStorage.setItem(STORAGE_KEY, val) } catch { /* private mode */ }
  if (useAuthStore.getState().authEnabled) queueSave(STORAGE_KEY, val)
}

interface FeelStore {
  byAgent: Record<string, FeelPick>
  setFeel: (agentId: string, pick: FeelPick) => void
}

export const useFeelStore = create<FeelStore>((set, get) => ({
  byAgent: load(),

  setFeel: (agentId, pick) => {
    if (!agentId) return
    const byAgent = { ...get().byAgent }
    if (pick === 'auto') delete byAgent[agentId]
    else byAgent[agentId] = pick
    save(byAgent)
    set({ byAgent })
  },
}))

export function feelFor(agentId: string): FeelPick {
  return useFeelStore.getState().byAgent[agentId] ?? 'auto'
}

// Absent key → reset, so a previous user's picks don't carry into the next
// account (see pinnedStore).
registerHydrator((settings) => {
  const raw = settings[STORAGE_KEY]
  if (!raw) {
    useFeelStore.setState({ byAgent: {} })
    return
  }
  try { useFeelStore.setState({ byAgent: clean(JSON.parse(raw)) }) } catch { /* ignore */ }
})
