import { create } from 'zustand'

// The kiosk's Knowledge bases dialog (Library → Knowledge bases): whether it is open.

interface KnowledgeBasesState {
  open: boolean
  openKnowledgeBases: () => void
  close: () => void
}

export const useKnowledgeBasesStore = create<KnowledgeBasesState>((set) => ({
  open: false,
  openKnowledgeBases: () => set({ open: true }),
  close: () => set({ open: false }),
}))
