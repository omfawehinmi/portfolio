import { filterGraph } from './exportFilter.js'

const FREE_TIER_BYTES = 50 * 1024 * 1024

function docFromNode(node) {
  return {
    id: node.node_id,
    label: node.label,
    display_name: node.display_name,
    source_database: node.source_database,
    visibility_tier: node.visibility_tier,
    public_export_eligible: Boolean(node.public_export_eligible),
    content: `${node.display_name} ${node.label} ${node.node_id} ${node.source_database}`,
  }
}

export function buildLocalIndex(graph, mode = 'public') {
  const filtered = filterGraph(graph, mode)
  const documents = filtered.nodes.map(docFromNode)
  const payload = JSON.stringify({ documents })
  const bytes = Buffer.byteLength(payload, 'utf8')
  return {
    backend: 'local',
    documents,
    bytes,
    maxBytes: FREE_TIER_BYTES,
    withinFreeTier: bytes <= FREE_TIER_BYTES,
  }
}

export function assertIndexFitsFreeTier(index, maxBytes = FREE_TIER_BYTES) {
  if (!index.withinFreeTier || index.bytes > maxBytes) {
    const err = new Error(`Search index is ${index.bytes} bytes and exceeds the ${maxBytes} byte Free tier cap`)
    err.status = 507
    throw err
  }
  return index
}

function matches(doc, q) {
  if (!q) return true
  return doc.content.toLowerCase().includes(String(q).toLowerCase())
}

export function searchLocalIndex(index, { q, limit = 12 } = {}) {
  const hits = index.documents.filter((doc) => matches(doc, q)).slice(0, limit)
  return {
    backend: 'local',
    query: q || '',
    hits,
    bytes: index.bytes,
    withinFreeTier: index.withinFreeTier,
  }
}

export async function searchAzureIndex(config, { q, limit = 12 } = {}) {
  if (!config.azureSearchEndpoint || !config.azureSearchKey) {
    const err = new Error('Azure AI Search is not configured')
    err.status = 503
    err.failClosed = true
    throw err
  }
  const endpoint = config.azureSearchEndpoint.replace(/\/$/, '')
  const url = `${endpoint}/indexes/${encodeURIComponent(config.azureSearchIndex)}/docs/search?api-version=2024-07-01`
  const response = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'api-key': config.azureSearchKey,
    },
    body: JSON.stringify({ search: q || '*', top: limit }),
  })
  if (!response.ok) {
    const err = new Error(`Azure AI Search HTTP ${response.status}`)
    err.status = 502
    throw err
  }
  const json = await response.json()
  return {
    backend: 'azure',
    query: q || '',
    hits: json.value || [],
  }
}

export async function runSearch({ config, graph, q, mode }) {
  if (config.searchBackend === 'azure') {
    return searchAzureIndex(config, { q })
  }
  const index = assertIndexFitsFreeTier(buildLocalIndex(graph, mode), config.searchIndexMaxBytes)
  return searchLocalIndex(index, { q })
}
