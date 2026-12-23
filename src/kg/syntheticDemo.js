import graph from '../../kg-api/fixtures/synthetic-graph.json'
import evalExample from '../../kg-api/fixtures/eval-report.example.json'
import allowlist from '../../kg-api/fixtures/ontology-allowlist.json'

export const SYNTHETIC_NOTICE =
  'Example data for review. Public builds show synthetic example nodes only; live graph rows stay on this PC.'

export const SYNTHETIC_GLOSSARY = {
  ExampleStudio: 'A synthetic studio that publishes example shows for the public demo.',
  ExampleShow: 'A synthetic show hosted by the example studio and tagged with example topics.',
  ExampleTopic: 'A synthetic topic tag attached to an example show.',
  OntologyNode: 'Base label for catalog entities in the local graph.',
}

export function filterPublic(data) {
  const nodes = data.nodes.filter((node) => node.public_export_eligible === true)
  const ids = new Set(nodes.map((node) => node.node_id))
  const edges = data.edges.filter(
    (edge) =>
      edge.public_export_eligible === true &&
      ids.has(edge.start_node_id) &&
      ids.has(edge.end_node_id),
  )
  return { nodes, edges }
}

export function searchDemo({ q = '', label = '', predicate = '', sourceDb = '', mode = 'public' }) {
  const source = mode === 'internal' ? graph : filterPublic(graph)
  let nodes = source.nodes.filter((node) => {
    const hay = `${node.display_name} ${node.label}`.toLowerCase()
    return !q || hay.includes(q.toLowerCase())
  })
  if (label) nodes = nodes.filter((node) => node.label === label)
  if (sourceDb) nodes = nodes.filter((node) => node.source_database === sourceDb)
  let edges = source.edges
  if (predicate) {
    edges = edges.filter((edge) => edge.rel_type === predicate)
    const linked = new Set(edges.flatMap((edge) => [edge.start_node_id, edge.end_node_id]))
    nodes = source.nodes.filter((node) => linked.has(node.node_id))
  } else {
    const ids = new Set(nodes.map((node) => node.node_id))
    edges = edges.filter((edge) => ids.has(edge.start_node_id) && ids.has(edge.end_node_id))
  }
  return { nodes, edges, synthetic: true }
}

export function expandDemo({ nodeId, hops = 1, predicate = '', mode = 'public' }) {
  const source = mode === 'internal' ? graph : filterPublic(graph)
  const byId = new Map(source.nodes.map((node) => [node.node_id, node]))
  if (!byId.has(nodeId)) return { nodes: [], edges: [], synthetic: true }
  const depth = Math.min(3, Math.max(1, Number(hops) || 1))
  const seen = new Set([nodeId])
  let frontier = [nodeId]
  const edges = []
  for (let hop = 0; hop < depth; hop += 1) {
    const next = []
    for (const edge of source.edges) {
      if (predicate && edge.rel_type !== predicate) continue
      if (!frontier.includes(edge.start_node_id) && !frontier.includes(edge.end_node_id)) continue
      edges.push(edge)
      for (const id of [edge.start_node_id, edge.end_node_id]) {
        if (!seen.has(id) && byId.has(id)) {
          seen.add(id)
          next.push(id)
        }
      }
    }
    frontier = next
  }
  const unique = new Map(edges.map((edge) => [edge.edge_id, edge]))
  return {
    nodes: [...seen].map((id) => byId.get(id)).filter(Boolean),
    edges: [...unique.values()],
    synthetic: true,
  }
}

export { graph as syntheticGraph, evalExample, allowlist }
