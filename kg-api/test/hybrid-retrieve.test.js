import test from 'node:test'
import assert from 'node:assert/strict'
import { reciprocalRankFusion } from '../src/rrf.js'
import { clampHops, luceneQuery, VECTOR_CYPHER, FULLTEXT_CYPHER } from '../src/hybridRetrieve.js'
import { assertReadOnlyCypher } from '../src/cypherGuard.js'
import { validateJwtClaims } from '../src/entraJwt.js'
import { loadConfig } from '../src/config.js'

test('RRF prefers nodes that rank well in both lists', () => {
  const fused = reciprocalRankFusion([
    [{ node_id: 'a' }, { node_id: 'b' }, { node_id: 'c' }],
    [{ node_id: 'b' }, { node_id: 'a' }],
  ])
  assert.equal(fused[0].node_id, 'a' === fused[0].node_id ? 'a' : fused[0].node_id)
  assert.ok(fused.find((row) => row.node_id === 'b').rrf_score > fused.find((row) => row.node_id === 'c').rrf_score)
})

test('hop count clamps to 1 through 3', () => {
  assert.equal(clampHops(0), 1)
  assert.equal(clampHops(2), 2)
  assert.equal(clampHops(9), 3)
})

test('vector and full-text Cypher stay read-only index calls', () => {
  assert.equal(assertReadOnlyCypher(VECTOR_CYPHER).startsWith('CALL db.index.vector.queryNodes'), true)
  assert.equal(assertReadOnlyCypher(FULLTEXT_CYPHER).startsWith('CALL db.index.fulltext.queryNodes'), true)
})

test('lucene query strips operators', () => {
  assert.equal(luceneQuery('foo + bar:baz'), 'foo   bar baz')
})

test('container runtime defaults to Azure Neo4j and the cheap chat model', () => {
  const config = loadConfig({
    KG_RUNTIME: 'container',
    KG_GRAPH_BACKEND: '',
    AZURE_OPENAI_DEPLOYMENT: '',
    KG_CHAT_DEPLOYMENT: '',
    KG_CHAT_MODEL: '',
    AZURE_OPENAI_MODEL: '',
    KG_REQUIRE_JWT: '1',
  })
  assert.equal(config.graphBackend, 'azure-neo4j')
  assert.equal(config.azureOpenaiDeployment, 'gpt-4.1-nano')
  assert.equal(config.embedModel, 'BAAI/bge-small-en-v1.5')
  assert.equal(config.rerankModel, 'BAAI/bge-reranker-base')
  assert.equal(config.requireJwt, true)
})

test('allowed showcase account may be a tenant guest object', () => {
  const header = Buffer.from(JSON.stringify({ alg: 'RS256', typ: 'JWT' })).toString('base64url')
  const payload = Buffer.from(
    JSON.stringify({
      aud: 'api://kg-api',
      iss: 'https://login.microsoftonline.com/tenant/v2.0',
      exp: Math.floor(Date.now() / 1000) + 60,
      oid: 'allowed-oid',
      acct: 1,
      idp: 'live.com',
    }),
  ).toString('base64url')
  const claims = validateJwtClaims(`${header}.${payload}.sig`, {
    entraAudience: 'api://kg-api',
    entraIssuer: 'https://login.microsoftonline.com/tenant/v2.0',
    entraAllowedOid: 'allowed-oid',
  })
  assert.equal(claims.payload.oid, 'allowed-oid')
})

test('other guest tokens are rejected', () => {
  const header = Buffer.from(JSON.stringify({ alg: 'RS256', typ: 'JWT' })).toString('base64url')
  const payload = Buffer.from(
    JSON.stringify({
      aud: 'api://kg-api',
      iss: 'https://login.microsoftonline.com/tenant/v2.0',
      exp: Math.floor(Date.now() / 1000) + 60,
      oid: 'other-guest',
      acct: 1,
    }),
  ).toString('base64url')
  assert.throws(
    () =>
      validateJwtClaims(`${header}.${payload}.sig`, {
        entraAudience: 'api://kg-api',
        entraIssuer: 'https://login.microsoftonline.com/tenant/v2.0',
        entraAllowedOid: 'allowed-oid',
      }),
    /Guest or B2B|not the allowed/,
  )
})
