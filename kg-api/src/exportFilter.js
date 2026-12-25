export function isPublicMode(mode) {
  return String(mode || '').toLowerCase() !== 'internal'
}

export function nodeIsVisible(node, mode) {
  if (!node) return false
  if (!isPublicMode(mode)) return true
  return node.public_export_eligible === true
}

export function edgeIsVisible(edge, mode, visibleIds) {
  if (!edge) return false
  if (visibleIds && (!visibleIds.has(edge.start_node_id) || !visibleIds.has(edge.end_node_id))) {
    return false
  }
  if (!isPublicMode(mode)) return true
  return edge.public_export_eligible === true
}

export function filterGraph(graph, mode) {
  const nodes = (graph.nodes || []).filter((node) => nodeIsVisible(node, mode))
  const ids = new Set(nodes.map((node) => node.node_id))
  const edges = (graph.edges || []).filter((edge) => edgeIsVisible(edge, mode, ids))
  return { ...graph, nodes, edges }
}

export function publicExportClause(alias, mode) {
  if (!isPublicMode(mode)) return 'true'
  return `${alias}.public_export_eligible = true`
}
