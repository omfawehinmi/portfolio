import test from 'node:test'
import assert from 'node:assert/strict'
import { assertAllowlisted, assertReadOnlyCypher } from '../src/cypherGuard.js'
import { loadAllowlist } from '../src/allowlist.js'

const allowlist = loadAllowlist()

test('read-only MATCH queries pass the write guard', () => {
  const query = 'MATCH (n:OntologyNode) RETURN n LIMIT $limit'
  assert.equal(assertReadOnlyCypher(query), query)
})

test('CREATE, MERGE, DELETE, and SET are rejected', () => {
  for (const query of [
    'CREATE (n:OntologyNode {node_id: $id}) RETURN n',
    'MERGE (n:OntologyNode {node_id: $id}) RETURN n',
    'MATCH (n:OntologyNode) DELETE n',
    'MATCH (n:OntologyNode) SET n.label = $label RETURN n',
    'MATCH (n:OntologyNode) DETACH DELETE n',
    'MATCH (n:OntologyNode) REMOVE n.label RETURN n',
  ]) {
    assert.throws(() => assertReadOnlyCypher(query), /rejected|read-only/)
  }
})

test('unknown labels and predicates fail the allowlist', () => {
  assert.throws(
    () => assertAllowlisted('MATCH (n:NotARealLabel) RETURN n', allowlist),
    /allowlist/,
  )
  assert.throws(
    () => assertAllowlisted('MATCH (a:OntologyNode)-[:not_a_predicate]->(b:OntologyNode) RETURN a', allowlist),
    /allowlist/,
  )
})

test('ontology labels and predicates pass the allowlist', () => {
  const result = assertAllowlisted(
    'MATCH (a:MoonshotChannel)-[:has_video]->(b:MoonshotVideo) RETURN a, b',
    allowlist,
  )
  assert.deepEqual(result.labels.sort(), ['MoonshotChannel', 'MoonshotVideo'])
  assert.deepEqual(result.predicates, ['has_video'])
})
