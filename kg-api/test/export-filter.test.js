import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { filterGraph, nodeIsVisible } from '../src/exportFilter.js'
import { searchSynthetic } from '../src/syntheticGraph.js'

const fixturesDir = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'fixtures')
const graph = JSON.parse(fs.readFileSync(path.join(fixturesDir, 'synthetic-graph.json'), 'utf8'))

test('public mode keeps only public_export_eligible nodes', () => {
  const filtered = filterGraph(graph, 'public')
  assert.ok(filtered.nodes.length > 0)
  assert.ok(filtered.nodes.every((node) => node.public_export_eligible === true))
  assert.equal(
    filtered.nodes.some((node) => node.node_id === 'syn-internal-1'),
    false,
  )
  assert.equal(
    filtered.edges.some((edge) => edge.edge_id === 'syn-e5'),
    false,
  )
})

test('internal mode can show ineligible nodes', () => {
  const filtered = filterGraph(graph, 'internal')
  assert.equal(filtered.nodes.length, graph.nodes.length)
  assert.equal(nodeIsVisible(graph.nodes.find((node) => node.node_id === 'syn-internal-1'), 'internal'), true)
})

test('synthetic search in public mode hides the internal draft', () => {
  const result = searchSynthetic(graph, { q: 'Draft', mode: 'public' })
  assert.equal(result.nodes.length, 0)
})
