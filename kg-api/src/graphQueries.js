import neo4j from 'neo4j-driver'
import { assertAllowlisted, assertReadOnlyCypher } from './cypherGuard.js'
import { publicExportClause } from './exportFilter.js'

const SEARCH_CYPHER = `
MATCH (n:OntologyNode)
WHERE ($q = '' OR toLower(coalesce(n.display_name, '')) CONTAINS toLower($q)
   OR toLower(coalesce(n.label, '')) CONTAINS toLower($q)
   OR toLower(coalesce(n.node_id, '')) CONTAINS toLower($q))
  AND ($label = '' OR n.label = $label)
  AND ($sourceDb = '' OR n.source_database = $sourceDb)
  AND (__PUBLIC_N__)
RETURN n.node_id AS node_id, n.label AS label, n.display_name AS display_name,
       n.source_database AS source_database, n.visibility_tier AS visibility_tier,
       n.public_export_eligible AS public_export_eligible,
       n.sensitivity_class AS sensitivity_class
LIMIT $limit
`

const EDGE_CYPHER = `
MATCH (a:OntologyNode)-[r]->(b:OntologyNode)
WHERE a.node_id IN $ids AND b.node_id IN $ids
  AND ($predicate = '' OR type(r) = $predicate)
  AND (__PUBLIC_A__) AND (__PUBLIC_B__)
RETURN r.edge_id AS edge_id, type(r) AS rel_type, a.node_id AS start_node_id,
       b.node_id AS end_node_id, r.source_database AS source_database,
       r.public_export_eligible AS public_export_eligible
LIMIT $limit
`

const HOP_CYPHER = {
  1: `
MATCH (n:OntologyNode {node_id: $nodeId})
WHERE (__PUBLIC_N__)
OPTIONAL MATCH (n)-[r]-(m:OntologyNode)
WHERE (__PUBLIC_M__) AND ($predicate = '' OR type(r) = $predicate)
RETURN n, r, m
LIMIT $limit
`,
  2: `
MATCH (n:OntologyNode {node_id: $nodeId})
WHERE (__PUBLIC_N__)
OPTIONAL MATCH (n)-[r1]-(m1:OntologyNode)-[r2]-(m2:OntologyNode)
WHERE (__PUBLIC_M1__) AND (__PUBLIC_M2__)
  AND ($predicate = '' OR type(r1) = $predicate)
  AND ($predicate = '' OR type(r2) = $predicate)
RETURN n, r1, m1, r2, m2
LIMIT $limit
`,
  3: `
MATCH (n:OntologyNode {node_id: $nodeId})
WHERE (__PUBLIC_N__)
OPTIONAL MATCH (n)-[r1]-(m1:OntologyNode)-[r2]-(m2:OntologyNode)-[r3]-(m3:OntologyNode)
WHERE (__PUBLIC_M1__) AND (__PUBLIC_M2__) AND (__PUBLIC_M3__)
  AND ($predicate = '' OR type(r1) = $predicate)
  AND ($predicate = '' OR type(r2) = $predicate)
  AND ($predicate = '' OR type(r3) = $predicate)
RETURN n, r1, m1, r2, m2, r3, m3
LIMIT $limit
`,
}

function fillPublic(template, mode) {
  return template
    .replaceAll('__PUBLIC_N__', publicExportClause('n', mode))
    .replaceAll('__PUBLIC_A__', publicExportClause('a', mode))
    .replaceAll('__PUBLIC_B__', publicExportClause('b', mode))
    .replaceAll('__PUBLIC_M__', publicExportClause('m', mode))
    .replaceAll('__PUBLIC_M1__', publicExportClause('m1', mode))
    .replaceAll('__PUBLIC_M2__', publicExportClause('m2', mode))
    .replaceAll('__PUBLIC_M3__', publicExportClause('m3', mode))
}

function nodeFromRecord(value) {
  if (!value) return null
  const props = value.properties || value
  return {
    node_id: props.node_id,
    label: props.label,
    display_name: props.display_name,
    source_database: props.source_database,
    visibility_tier: props.visibility_tier,
    public_export_eligible: Boolean(props.public_export_eligible),
    sensitivity_class: props.sensitivity_class,
  }
}

function edgeFromRel(rel, startId, endId) {
  if (!rel) return null
  const props = rel.properties || {}
  return {
    edge_id: props.edge_id || `${startId}-${rel.type}-${endId}`,
    rel_type: rel.type,
    start_node_id: startId,
    end_node_id: endId,
    source_database: props.source_database,
    public_export_eligible: Boolean(props.public_export_eligible),
  }
}

export function createNeo4jClient(config) {
  if (!config.neo4jPassword) return null
  const driver = neo4j.driver(
    config.neo4jUri,
    neo4j.auth.basic(config.neo4jUser, config.neo4jPassword),
  )
  return driver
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

export async function searchGraph(driver, allowlist, { q, label, sourceDb, predicate, mode, limit }) {
  const search = fillPublic(SEARCH_CYPHER, mode)
  const records = await runRead(
    driver,
    search,
    {
      q: q || '',
      label: label || '',
      sourceDb: sourceDb || '',
      limit: neo4j.int(limit || 40),
    },
    allowlist,
  )
  const nodes = records.map((record) => ({
    node_id: record.get('node_id'),
    label: record.get('label'),
    display_name: record.get('display_name'),
    source_database: record.get('source_database'),
    visibility_tier: record.get('visibility_tier'),
    public_export_eligible: Boolean(record.get('public_export_eligible')),
    sensitivity_class: record.get('sensitivity_class'),
  }))
  const ids = nodes.map((node) => node.node_id)
  let edges = []
  if (ids.length) {
    const edgeRecords = await runRead(
      driver,
      fillPublic(EDGE_CYPHER, mode),
      { ids, predicate: predicate || '', limit: neo4j.int(80) },
      allowlist,
    )
    edges = edgeRecords.map((record) => ({
      edge_id: record.get('edge_id'),
      rel_type: record.get('rel_type'),
      start_node_id: record.get('start_node_id'),
      end_node_id: record.get('end_node_id'),
      source_database: record.get('source_database'),
      public_export_eligible: Boolean(record.get('public_export_eligible')),
    }))
  }
  return { nodes, edges, cypher: search }
}

export async function expandGraph(driver, allowlist, { nodeId, hops, predicate, mode, limit }) {
  const depth = Math.min(3, Math.max(1, Number(hops) || 1))
  const query = fillPublic(HOP_CYPHER[depth], mode)
  const records = await runRead(
    driver,
    query,
    { nodeId, predicate: predicate || '', limit: neo4j.int(limit || 80) },
    allowlist,
  )
  const nodes = new Map()
  const edges = new Map()
  for (const record of records) {
    for (const key of record.keys) {
      const value = record.get(key)
      if (value && value.labels) {
        const node = nodeFromRecord(value)
        if (node?.node_id) nodes.set(node.node_id, node)
      }
      if (value && value.type && value.start) {
        const start = record.get(key === 'r' ? 'n' : key.replace('r', 'm').replace('m', 'm'))
        void start
      }
    }
    const n = nodeFromRecord(record.get('n'))
    if (n?.node_id) nodes.set(n.node_id, n)
    if (depth === 1) {
      const m = nodeFromRecord(record.get('m'))
      const r = record.get('r')
      if (m?.node_id) nodes.set(m.node_id, m)
      if (r && n && m) {
        const edge = edgeFromRel(r, n.node_id, m.node_id)
        edges.set(edge.edge_id, edge)
      }
    } else {
      const m1 = nodeFromRecord(record.get('m1'))
      const m2 = nodeFromRecord(record.get('m2'))
      const m3 = depth === 3 ? nodeFromRecord(record.get('m3')) : null
      if (m1?.node_id) nodes.set(m1.node_id, m1)
      if (m2?.node_id) nodes.set(m2.node_id, m2)
      if (m3?.node_id) nodes.set(m3.node_id, m3)
      const r1 = record.get('r1')
      const r2 = record.get('r2')
      const r3 = depth === 3 ? record.get('r3') : null
      if (r1 && n && m1) edges.set(edgeFromRel(r1, n.node_id, m1.node_id).edge_id, edgeFromRel(r1, n.node_id, m1.node_id))
      if (r2 && m1 && m2) edges.set(edgeFromRel(r2, m1.node_id, m2.node_id).edge_id, edgeFromRel(r2, m1.node_id, m2.node_id))
      if (r3 && m2 && m3) edges.set(edgeFromRel(r3, m2.node_id, m3.node_id).edge_id, edgeFromRel(r3, m2.node_id, m3.node_id))
    }
  }
  return { nodes: [...nodes.values()], edges: [...edges.values()], cypher: query }
}

export { SEARCH_CYPHER, EDGE_CYPHER, HOP_CYPHER, fillPublic }
