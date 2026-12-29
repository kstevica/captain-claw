// Work one agent gave another, as the chats and the list say it.
// Run: node --test src/components/agents/handedWork.test.mjs
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { handedAround, lasted, progressText, workingFor } from './handedWork.ts'

const work = (id, from, extra = {}) => ({
  id, kind: 'task', from_slug: from, from_name: `${from} (deck)`, what: 'Build it', waiting: false,
  steps: 0, doing: '', said: '', seconds: 0, ...extra,
})
const procs = [
  { slug: 'arch', name: 'My Architect' },
  { slug: 'build', name: 'Builder', handed: [work(2, 'arch', { steps: 43, seconds: 860 })] },
  { slug: 'qa', name: 'QA', handed: [work(3, 'arch', { waiting: true }), work(1, 'gone')] },
]

test('both ends of a hand-over, named as the person names them', () => {
  const a = handedAround(procs, 'arch')
  assert.deepEqual(a.from.map((r) => [r.toName, r.id]), [['Builder', 2], ['QA', 3]])
  assert.deepEqual(a.to, [])
  assert.deepEqual(handedAround(procs, 'build').to.map((r) => r.fromName), ['My Architect'])
})

test('an asker that is no longer listed keeps the name the deck gave it', () => {
  assert.equal(handedAround(procs, 'qa').to[0].fromName, 'gone (deck)')
})

test('no agent, nothing: a hand-over from nobody is not everybody\'s', () => {
  assert.deepEqual(handedAround([{ slug: 'x', name: 'X', handed: [work(1, '')] }], ''), { to: [], from: [] })
})

test('whose work it is on: not one still waiting, and no name twice', () => {
  assert.equal(workingFor(procs, 'build'), 'My Architect')
  assert.equal(workingFor(procs, 'qa'), 'gone (deck)')
  assert.equal(workingFor(procs, 'arch'), '')
  assert.equal(workingFor([procs[0], { slug: 'b', name: 'B', handed: [work(1, 'arch'), work(2, 'arch'), work(3, 'z')] }], 'b'), 'My Architect +1')
})

test('how far along', () => {
  assert.equal(progressText(work(1, 'a', { steps: 43, seconds: 860 })), '43 steps · 14 min')
  assert.equal(progressText(work(1, 'a', { steps: 1, seconds: 5 })), '1 step · under a minute')
  assert.equal(progressText(work(1, 'a', { waiting: true, seconds: 500 })), 'waiting for its turn')
  assert.equal(lasted(3 * 3600 + 120), '3 h 2 min')
})
