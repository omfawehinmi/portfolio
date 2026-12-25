import fs from 'node:fs'
import path from 'node:path'
import { filterGraph } from './exportFilter.js'

export function loadSyntheticGraph(fixturesDir) {
  return JSON.parse(fs.readFileSync(path.join(fixturesDir, 'synthetic-graph.json'), 'utf8'))
}

function matchesQuery(node, q) {
  if (!q) return true
  const hay = `${node.display_name} ${node.label} ${node.node_id}`.toLowerCase()
  return hay.includes(q.toLowerCase())
}

export function searchSynthetic(graph, { q, label, predicate, sourceDb, mode }) {
  const filtered = filterGraph(graph, mode)
  let nodes = filtered.nodes.filter((node) => matchesQuery(node, q))
  if (label) nodes = nodes.filter((node) => node.label === label)
  if (sourceDb) nodes = nodes.filter((node) => node.source_database === sourceDb)
  let edges = filtered.edges
  if (predicate) edges = edges.filter((edge) => edge.rel_type === predicate)
  const ids = new Set(nodes.map((node) => node.node_id))
  if (predicate) {
    const linked = new Set()
    for (const edge of edges) {
      linked.add(edge.start_node_id)
      linked.add(edge.end_node_id)
    }
    nodes = filtered.nodes.filter((node) => linked.has(node.node_id) && matchesQuery(node, q))
    if (label) nodes = nodes.filter((node) => node.label === label)
    if (sourceDb) nodes = nodes.filter((node) => node.source_database === sourceDb)
  } else {
    edges = edges.filter((edge) => ids.has(edge.start_node_id) && ids.has(edge.end_node_id))
  }
  return { nodes, edges, synthetic: true }
}

export function expandSynthetic(graph, { nodeId, hops, predicate, mode }) {
  const filtered = filterGraph(graph, mode)
  const byId = new Map(filtered.nodes.map((node) => [node.node_id, node]))
  if (!byId.has(nodeId)) return { nodes: [], edges: [], synthetic: true }
  const depth = Math.min(3, Math.max(1, Number(hops) || 1))
  const seen = new Set([nodeId])
  let frontier = [nodeId]
  const edges = []
  for (let hop = 0; hop < depth; hop += 1) {
    const next = []
    for (const edge of filtered.edges) {
      if (predicate && edge.rel_type !== predicate) continue
      const fromFrontier = frontier.includes(edge.start_node_id) || frontier.includes(edge.end_node_id)
      if (!fromFrontier) continue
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
  return {
    nodes: [...seen].map((id) => byId.get(id)).filter(Boolean),
    edges: uniqueEdges(edges),
    synthetic: true,
  }
}

function uniqueEdges(edges) {
  const map = new Map()
  for (const edge of edges) map.set(edge.edge_id, edge)
  return [...map.values()]
}
