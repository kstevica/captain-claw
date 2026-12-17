// The chat's context meter. Run: node --test src/components/agents/contextWindow.test.mjs
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { contextBreakdown, fmtShare, fmtTokens, parseContextWindow } from './contextWindow.ts'

const raw = (extra = {}) => ({
  context_budget_tokens: 100000,
  system_tokens: 12000,
  history_tokens: 30000,
  history_budget_tokens: 80000,
  prompt_tokens: 42000,
  estimated_input_tokens: 50000,
  compaction_threshold: 0.8,
  tool_count: 40,
  included_messages: 22,
  dropped_messages: 0,
  sections: {
    prior_history: 20000, turn_message: 1000, btw: 0, current_chain: 5000,
    context_block: 3000, live_notes: 1000, system_static: 10000, system_dynamic: 2000,
    images: 0, tool_schemas: 8000, env_note: 400, reasoning_prior: 900,
  },
  system_parts: { tools: 2000, skills: 1500, profile: 1000, team: 500, memory: 800 },
  ...extra,
})

const byKey = (b) => Object.fromEntries(b.parts.map((p) => [p.key, p.tokens]))

test('nothing measured yet: no meter', () => {
  assert.equal(parseContextWindow({}), null)
  assert.equal(parseContextWindow(null), null)
  assert.equal(parseContextWindow({ context_budget_tokens: 1000 }), null)
})

test('the parts add up to what the request sent, the system prompt less its parts', () => {
  const b = contextBreakdown(parseContextWindow(raw()))
  assert.deepEqual(byKey(b), {
    messages: 21000, turn: 5000, tools: 10000, system: 6200, skills: 1500,
    profile: 1000, team: 500, memory: 3800, task: 1000,
  })
  assert.equal(b.used, 50000)
  assert.equal(b.parts.reduce((s, p) => s + p.tokens, 0), 50000)
  assert.equal(b.free, 50000)
  assert.equal(b.pct, 50)
})

test('history compacts at the fixed part plus its share of history room', () => {
  const b = contextBreakdown(parseContextWindow(raw()))
  // 50000 sent − 26000 conversation = 24000 fixed; + 0.8 × 80000.
  assert.equal(b.compactAt, 24000 + 64000)
})

test('what the parts leave out shows as Other', () => {
  const b = contextBreakdown(parseContextWindow(raw({ estimated_input_tokens: 53000 })))
  assert.equal(byKey(b).other, 3000)
})

test('an agent from before the split: the whole prompt is the system prompt', () => {
  const b = contextBreakdown(parseContextWindow(raw({ system_parts: undefined, compaction_threshold: undefined })))
  assert.equal(byKey(b).system, 12000)
  assert.equal(byKey(b).skills, undefined)
  assert.equal(b.compactAt, 0)
})

test('numbers read like the panel shows them', () => {
  assert.equal(fmtTokens(840), '840')
  assert.equal(fmtTokens(34800), '34.8K')
  assert.equal(fmtTokens(326700), '327K')
  assert.equal(fmtTokens(1_200_000), '1.2M')
  assert.equal(fmtShare(27900, 100000), '28%')
  assert.equal(fmtShare(4000, 100000), '4.0%')
  assert.equal(fmtShare(10, 100000), '<0.1%')
})
