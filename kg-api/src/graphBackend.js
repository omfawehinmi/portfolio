import { searchSynthetic, expandSynthetic } from './syntheticGraph.js'
import { searchGraph, expandGraph } from './graphQueries.js'
import { withTimeout } from './caps.js'

export const GRAPH_BACKENDS = ['synthetic', 'local-neo4j', 'azure-neo4j', 'pc-kg-api']

const HEALTH_LABELS = new Set([
  'HealthPatient',
  'HealthEncounter',
  'HealthCondition',
  'HealthObservation',
  'HealthCoverage',
])

export function withoutHouseholdHealth(graph) {
  const nodes = (graph?.nodes || []).filter(
    (node) => node.source_database !== 'HOUSEHOLD_HEALTH' && !HEALTH_LABELS.has(node.label),
  )
  const ids = new Set(nodes.map((node) => node.node_id))
  const edges = (graph?.edges || []).filter(
    (edge) =>
      ids.has(edge.start_node_id) &&
      ids.has(edge.end_node_id) &&
      edge.source_database !== 'HOUSEHOLD_HEALTH',
  )
  return { ...graph, nodes, edges }
}

export function graphOfflineError(detail) {
  const err = new Error('graph backend offline')
  err.status = 503
  err.failClosed = true
  err.detail = detail || null
  return err
}

function accessHeaders(config) {
  const headers = { Accept: 'application/json' }
  if (config.cfAccessClientId) headers['CF-Access-Client-Id'] = config.cfAccessClientId
  if (config.cfAccessClientSecret) headers['CF-Access-Client-Secret'] = config.cfAccessClientSecret
  return headers
}

async function pcFetch(config, pathname, { method = 'GET', body } = {}) {
  if (!config.pcKgApiUrl || !config.cfAccessClientId || !config.cfAccessClientSecret) {
    throw graphOfflineError('pc kg-api path is not configured')
  }
  const url = new URL(pathname, config.pcKgApiUrl.endsWith('/') ? config.pcKgApiUrl : `${config.pcKgApiUrl}/`)
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), config.pcGraphTimeoutMs)
  try {
    const response = await fetch(url, {
      method,
      headers: {
        ...accessHeaders(config),
        ...(body ? { 'Content-Type': 'application/json' } : {}),
      },
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    })
    if (!response.ok) {
      throw graphOfflineError(`pc kg-api HTTP ${response.status}`)
    }
    return await response.json()
  } catch (err) {
    if (err.failClosed) throw err
    throw graphOfflineError(err.name === 'AbortError' ? 'pc kg-api timed out' : 'pc kg-api unreachable')
  } finally {
    clearTimeout(timer)
  }
}

export async function probeGraphBackend({ config, driver, synthetic }) {
  const backend = config.graphBackend
  if (backend === 'synthetic') {
    return { backend, online: Boolean(synthetic), neo4j: false }
  }
  if (backend === 'local-neo4j' || backend === 'azure-neo4j') {
    if (!driver) return { backend, online: false, neo4j: false }
    try {
      await withTimeout(driver.verifyConnectivity(), 2000, 'neo4j')
      return { backend, online: true, neo4j: true }
    } catch {
      return { backend, online: false, neo4j: false }
    }
  }
  if (backend === 'pc-kg-api') {
    try {
      const health = await pcFetch(config, 'health')
      return { backend, online: Boolean(health?.ok), neo4j: Boolean(health?.neo4j) }
    } catch {
      return { backend, online: false, neo4j: false }
    }
  }
  return { backend, online: false, neo4j: false }
}

export async function searchBackendGraph({
  config,
  driver,
  synthetic,
  allowlist,
  query,
}) {
  const backend = config.graphBackend
  if (backend === 'synthetic' || (!driver && backend === 'local-neo4j' && query.demo)) {
    return searchSynthetic(synthetic, query)
  }
  if (backend === 'pc-kg-api') {
    const params = new URLSearchParams()
    if (query.q) params.set('q', query.q)
    if (query.label) params.set('label', query.label)
    if (query.predicate) params.set('predicate', query.predicate)
    if (query.sourceDb) params.set('sourceDb', query.sourceDb)
    params.set('mode', query.mode || 'internal')
    if (query.demo) params.set('demo', '1')
    return withoutHouseholdHealth(await pcFetch(config, `graph/search?${params}`))
  }
  if (!driver) throw graphOfflineError('Neo4j is offline')
  return searchGraph(driver, allowlist, query)
}

export async function expandBackendGraph({
  config,
  driver,
  synthetic,
  allowlist,
  query,
}) {
  const backend = config.graphBackend
  if (backend === 'synthetic' || (!driver && backend === 'local-neo4j' && query.demo)) {
    return expandSynthetic(synthetic, query)
  }
  if (backend === 'pc-kg-api') {
    const params = new URLSearchParams()
    params.set('nodeId', query.nodeId || '')
    params.set('hops', String(query.hops || 1))
    if (query.predicate) params.set('predicate', query.predicate)
    params.set('mode', query.mode || 'internal')
    if (query.demo) params.set('demo', '1')
    return withoutHouseholdHealth(await pcFetch(config, `graph/expand?${params}`))
  }
  if (!driver) throw graphOfflineError('Neo4j is offline')
  return expandGraph(driver, allowlist, query)
}
