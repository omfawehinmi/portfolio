import test from 'node:test'
import assert from 'node:assert/strict'
import { loadSyntheticGraph } from '../src/syntheticGraph.js'
import { assertIndexFitsFreeTier, buildLocalIndex, searchLocalIndex } from '../src/aiSearch.js'
import { graphOfflineError, probeGraphBackend, searchBackendGraph } from '../src/graphBackend.js'
import { validateJwtClaims } from '../src/entraJwt.js'
import { loadConfig } from '../src/config.js'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const fixturesDir = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'fixtures')

test('synthetic search index stays under the Azure AI Search Free 50 MB cap', () => {
  const graph = loadSyntheticGraph(fixturesDir)
  const index = assertIndexFitsFreeTier(buildLocalIndex(graph, 'public'))
  assert.equal(index.withinFreeTier, true)
  assert.ok(index.bytes < 50 * 1024 * 1024)
  const hits = searchLocalIndex(index, { q: 'Northwind' })
  assert.ok(hits.hits.length >= 1)
  assert.equal(hits.hits.every((hit) => hit.public_export_eligible), true)
})

test('pc graph backend fails closed when the tunnel is down', async () => {
  const config = loadConfig({
    KG_GRAPH_BACKEND: 'pc-kg-api',
    KG_PC_KG_API_URL: 'http://127.0.0.1:1',
    CF_ACCESS_CLIENT_ID: 'test-id',
    CF_ACCESS_CLIENT_SECRET: 'test-secret',
    KG_PC_GRAPH_TIMEOUT_MS: '200',
  })
  const status = await probeGraphBackend({ config, driver: null, synthetic: {} })
  assert.equal(status.online, false)
  await assert.rejects(
    () =>
      searchBackendGraph({
        config,
        driver: null,
        synthetic: {},
        allowlist: {},
        query: { q: 'Northwind', mode: 'public' },
      }),
    /graph backend offline/,
  )
})

test('pc graph backend stays offline when Access credentials are missing', async () => {
  const err = graphOfflineError('missing token')
  assert.equal(err.message, 'graph backend offline')
  const config = loadConfig({
    KG_GRAPH_BACKEND: 'pc-kg-api',
    KG_PC_KG_API_URL: 'https://kg-api-azure-test.example.invalid',
  })
  const status = await probeGraphBackend({ config, driver: null, synthetic: {} })
  assert.equal(status.online, false)
})

test('container runtime defaults to synthetic graph and 25s request timeout', () => {
  const config = loadConfig({ KG_RUNTIME: 'container' })
  assert.equal(config.graphBackend, 'synthetic')
  assert.equal(config.requestTimeoutMs, 25000)
  assert.equal(config.azureOpenaiDeployment, 'gpt-4.1-mini')
  assert.equal(config.requireJwt, true)
})

test('JWT claim checks fail closed on audience mismatch', () => {
  const header = Buffer.from(JSON.stringify({ alg: 'RS256', typ: 'JWT' })).toString('base64url')
  const payload = Buffer.from(
    JSON.stringify({
      aud: 'api://other',
      iss: 'https://login.microsoftonline.com/tenant/v2.0',
      exp: Math.floor(Date.now() / 1000) + 60,
    }),
  ).toString('base64url')
  assert.throws(
    () =>
      validateJwtClaims(`${header}.${payload}.sig`, {
        entraAudience: 'api://kg-api',
        entraIssuer: 'https://login.microsoftonline.com/tenant/v2.0',
      }),
    /audience mismatch/,
  )
})
