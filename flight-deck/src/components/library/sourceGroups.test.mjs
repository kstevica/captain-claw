// The libraries' agents filter. Run: node --test src/components/library/sourceGroups.test.mjs
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { groupByState, sourceState } from './sourceGroups.ts'

const facet = (id, count) => ({ id, label: id, count })
const shape = (groups) => groups.map((g) => [g.label, g.facets.map((f) => f.id)])

test('active on top, sleeping below, offline last, whatever order they come in', () => {
  const agents = [facet('off', 90), facet('nap', 50), facet('on', 10)]
  const processes = [
    { slug: 'on', status: 'running', asleep: false },
    { slug: 'nap', status: 'stopped', asleep: true },
    { slug: 'off', status: 'stopped', asleep: false },
  ]
  assert.deepEqual(shape(groupByState(agents, processes)), [['Active', ['on']], ['Sleeping', ['nap']], ['Offline', ['off']]])
})

test('each group keeps the order it was given (the fullest first)', () => {
  const agents = [facet('a', 30), facet('b', 20), facet('c', 10)]
  const processes = [{ slug: 'c', status: 'running' }, { slug: 'b', status: 'stopped' }, { slug: 'a', status: 'running' }]
  assert.deepEqual(shape(groupByState(agents, processes)), [['Active', ['a', 'c']], ['Offline', ['b']]])
})

test('an agent waking up is active once it runs; one the deck does not list is offline', () => {
  assert.equal(sourceState({ slug: 'a', status: 'running', asleep: true }), 'active')
  assert.equal(sourceState(undefined), 'offline')
})

test('no agent list yet: no groups, rather than everyone offline', () => {
  assert.equal(groupByState([facet('a', 1)], []), null)
})
