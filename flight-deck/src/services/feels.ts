import type { ReasoningLevel } from '../utils/reasoningEffort'

// "I feel…": how Captain talks with you, from a quick chat to everything it
// knows (captain_claw/feel.py), picked in the chat box. The labels finish the
// sentence. It sets how a reply reads; reasoning effort is how hard the model
// thinks and Drive how far the work is pushed.

export type Feel = 'chatty' | 'curious' | 'nerdy' | 'know_it_all'
/** "auto" is the usual: the agent answers as it always does. */
export type FeelPick = Feel | 'auto'

export interface FeelInfo {
  id: Feel
  label: string
  /** One line: what you get. */
  hint: string
  /** For the chat box's button, where the label is too long. */
  short?: string
  /** With reasoning effort on Auto, the turn thinks at least this hard. */
  thinkAtLeast?: ReasoningLevel
}

export const FEELS: FeelInfo[] = [
  { id: 'chatty', label: 'Chatty', hint: 'Like texting a friend. Short answers.' },
  { id: 'curious', label: 'Curious', hint: 'The answer and the why, in plain words.' },
  { id: 'nerdy', label: 'Nerdy', hint: 'Exact details, numbers and how it works.' },
  { id: 'know_it_all', label: 'Miss(ter) Know-It-All', hint: 'The smartest answer it has. Longer, costs more.', thinkAtLeast: 'high', short: 'Know-It-All' },
]

export function feelInfo(pick: FeelPick): FeelInfo | undefined {
  return FEELS.find((f) => f.id === pick)
}

export function parseFeel(raw: unknown): FeelPick {
  return FEELS.some((f) => f.id === raw) ? (raw as Feel) : 'auto'
}
