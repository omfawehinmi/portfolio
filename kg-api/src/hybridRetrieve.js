import neo4j from 'neo4j-driver'
import { assertAllowlisted, assertReadOnlyCypher } from './cypherGuard.js'
import { reciprocalRankFusion } from './rrf.js'
import { expandGraph } from './graphQueries.js'
import { embedTexts, rerankPassages } from './sidecarClient.js'
import {
  loadShowcaseAllowlist,
  showcaseSourceClause,
  withoutSensitiveShowcase,
} from './showcaseAllowlist.js'
import { filterGraph } from './exportFilter.js'

const VECTOR_CYPHER = `
CALL db.index.vector.queryNodes($indexName, $k, $embedding)
YIELD node, score
WITH node, score
WHERE node:OntologyNode
  AND ${showcaseSourceClause('node')}
RETURN node.node_id AS node_id, node.label AS label, node.display_name AS display_name,
       node.source_database AS source_database, node.visibility_tier AS visibility_tier,
       node.public_export_eligible AS public_export_eligible,
       node.sensitivity_class AS sensitivity_class,
       coalesce(node.retrieval_text, node.display_name, '') AS retrieval_text,
       score
LIMIT $k
`

const FULLTEXT_CYPHER = `
CALL db.index.fulltext.queryNodes($indexName, $q)
YIELD node, score
WITH node, score
WHERE node:OntologyNode
  AND ${showcaseSourceClause('node')}
RETURN node.node_id AS node_id, node.label AS label, node.display_name AS display_name,
       node.source_database AS source_database, node.visibility_tier AS visibility_tier,
       node.public_export_eligible AS public_export_eligible,
       node.sensitivity_class AS sensitivity_class,
       coalesce(node.retrieval_text, node.display_name, '') AS retrieval_text,
       score
LIMIT $k
`

function clampHops(value) {
  const hops = Number(value)
  if (!Number.isFinite(hops)) return 1
  return Math.min(3, Math.max(1, Math.floor(hops)))
}

function luceneQuery(question) {
  return String(question || '')
    .replace(/[+\-!(){}[\]^"~*?:\\/]/g, ' ')
    .trim()
    .slice(0, 200)
}

async function runRead(driver, query, params, allowlist) {
  const safe = assertReadOnlyCypher(query)
  assertAllowlisted(safe, allowlist)
  const session = driver.session({ defaultAccessMode: neo4j.session.READ })
  try {
    const result = await session.run(safe, params)
    return result.records
  } finally {
    await session.close()
  }
}

function rowFromRecord(record) {
  return {
    node_id: record.get('node_id'),
    label: record.get('label'),
    display_name: record.get('display_name'),
    source_database: record.get('source_database'),
    visibility_tier: record.get('visibility_tier'),
    public_export_eligible: Boolean(record.get('public_export_eligible')),
    sensitivity_class: record.get('sensitivity_class'),
    retrieval_text: record.get('retrieval_text') || '',
    score: record.get('score'),
  }
}

export async function hybridRetrieve({
  driver,
  allowlist,
  config,
  question,
  hops = 1,
  k = 12,
  mode = 'internal',
}) {
  if (!driver) {
    const err = new Error('graph backend offline')
    err.status = 503
    err.failClosed = true
    throw err
  }
  const showcase = loadShowcaseAllowlist()
  const depth = clampHops(hops)
  const limit = Math.min(40, Math.max(1, Number(k) || 12))
  const embedded = await embedTexts(config, [question])
  const vector = embedded.vectors?.[0]
  if (!Array.isArray(vector) || !vector.length) {
    const err = new Error('embedding sidecar returned no vector')
    err.status = 503
    err.failClosed = true
    throw err
  }

  const paramsBase = {
    allowedSources: showcase.allowedSourceDatabases,
    excludedLabels: showcase.excludedLabels,
    k: neo4j.int(limit),
  }

  let vectorHits = []
  let fulltextHits = []
  try {
    const vectorRecords = await runRead(
      driver,
      VECTOR_CYPHER,
      { ...paramsBase, indexName: config.vectorIndexName, embedding: vector },
      allowlist,
    )
    vectorHits = vectorRecords.map(rowFromRecord)
  } catch (err) {
    if (String(err.message || '').includes('no such vector schema index') || err.code === 'Neo.ClientError.Procedure.ProcedureCallFailed') {
      vectorHits = []
    } else {
      throw err
    }
  }

  const q = luceneQuery(question)
  if (q) {
    try {
      const textRecords = await runRead(
        driver,
        FULLTEXT_CYPHER,
        { ...paramsBase, indexName: config.fulltextIndexName, q },
        allowlist,
      )
      fulltextHits = textRecords.map(rowFromRecord)
    } catch {
      fulltextHits = []
    }
  }

  const fused = reciprocalRankFusion([vectorHits, fulltextHits]).slice(0, limit)
  const seeds = fused.slice(0, Math.min(5, fused.length))
  const nodes = new Map()
  const edges = new Map()
  for (const hit of fused) nodes.set(hit.node_id, hit)
  for (const seed of seeds) {
    const expanded = await expandGraph(driver, allowlist, {
      nodeId: seed.node_id,
      hops: depth,
      mode,
      limit: 40,
    })
    for (const node of expanded.nodes) nodes.set(node.node_id, { ...nodes.get(node.node_id), ...node })
    for (const edge of expanded.edges) edges.set(edge.edge_id, edge)
  }

  let graph = withoutSensitiveShowcase({
    nodes: [...nodes.values()],
    edges: [...edges.values()],
  })
  graph = filterGraph(graph, mode)

  const passages = graph.nodes.map((node) => ({
    node_id: node.node_id,
    text: node.retrieval_text || `${node.display_name || ''} ${node.label || ''}`.trim(),
  }))
  let ranked = fused
  if (passages.length) {
    try {
      const reranked = await rerankPassages(config, question, passages)
      const byId = new Map(graph.nodes.map((node) => [node.node_id, node]))
      ranked = (reranked.results || [])
        .map((item) => ({ ...byId.get(item.node_id), rerank_score: item.score }))
        .filter((item) => item.node_id)
    } catch {
      ranked = fused
    }
  }

  return {
    hops: depth,
    vectorHits: vectorHits.length,
    fulltextHits: fulltextHits.length,
    fused,
    ranked,
    nodes: graph.nodes,
    edges: graph.edges,
    embedModel: embedded.model || config.embedModel,
  }
}

export { VECTOR_CYPHER, FULLTEXT_CYPHER, clampHops, luceneQuery }
