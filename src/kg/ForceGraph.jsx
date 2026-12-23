import { useMemo } from 'react'
import { classLabel, domainLabel, predicateLabel } from './labels.js'

function hopsFromFocus(nodes, edges, focusId) {
  const adj = new Map(nodes.map((node) => [node.node_id, []]))
  for (const edge of edges) {
    if (adj.has(edge.start_node_id) && adj.has(edge.end_node_id)) {
      adj.get(edge.start_node_id).push({ id: edge.end_node_id, dir: 'out', edge })
      adj.get(edge.end_node_id).push({ id: edge.start_node_id, dir: 'in', edge })
    }
  }
  const depth = new Map()
  const side = new Map()
  if (focusId && adj.has(focusId)) {
    const queue = [focusId]
    depth.set(focusId, 0)
    side.set(focusId, 'focus')
    while (queue.length) {
      const current = queue.shift()
      for (const next of adj.get(current) || []) {
        if (!depth.has(next.id)) {
          depth.set(next.id, depth.get(current) + 1)
          side.set(next.id, next.dir === 'in' ? 'upstream' : 'downstream')
          queue.push(next.id)
        }
      }
    }
  }
  return { depth, side }
}

export function lineageRows(nodes, edges, focusId) {
  const byId = new Map(nodes.map((node) => [node.node_id, node]))
  const { depth } = hopsFromFocus(nodes, edges, focusId)
  return edges
    .filter((edge) => byId.has(edge.start_node_id) && byId.has(edge.end_node_id))
    .map((edge) => ({
      edge,
      from: byId.get(edge.start_node_id),
      to: byId.get(edge.end_node_id),
      hops: Math.max(depth.get(edge.start_node_id) || 0, depth.get(edge.end_node_id) || 0),
    }))
}

export default function ForceGraph({
  nodes,
  edges,
  focusId,
  selectedId,
  selectedEdgeId,
  expandedIds,
  hops,
  view,
  compact,
  onSelectNode,
  onSelectEdge,
  onExpand,
  onCollapse,
}) {
  const { depth, side } = useMemo(() => hopsFromFocus(nodes, edges, focusId), [nodes, edges, focusId])
  const groups = useMemo(() => {
    const buckets = new Map()
    for (const node of nodes) {
      const hop = depth.get(node.node_id) || 0
      const lane = side.get(node.node_id) || 'focus'
      const key = lane === 'focus' ? 'Focus' : `${lane === 'upstream' ? 'Upstream' : 'Downstream'} ${hop} hop${hop === 1 ? '' : 's'}`
      if (!buckets.has(key)) buckets.set(key, [])
      buckets.get(key).push(node)
    }
    return [...buckets.entries()]
  }, [nodes, depth, side])

  if (compact) {
    return (
      <div className="kg-hop-list">
        {groups.map(([title, items]) => (
          <section key={title}>
            <h3>{title}</h3>
            <div className="kg-hop-list__grid">
              {items.map((node) => {
                const link = edges.find(
                  (edge) =>
                    (edge.start_node_id === node.node_id && edge.end_node_id === focusId) ||
                    (edge.end_node_id === node.node_id && edge.start_node_id === focusId) ||
                    edge.start_node_id === node.node_id ||
                    edge.end_node_id === node.node_id,
                )
                return (
                  <button
                    key={node.node_id}
                    type="button"
                    className={`kg-node-card${selectedId === node.node_id ? ' is-selected' : ''}${focusId === node.node_id ? ' is-focus' : ''}`}
                    onClick={() => onSelectNode(node.node_id)}
                  >
                    <strong>{node.display_name}</strong>
                    <span>
                      {classLabel(node.label)}, {domainLabel(node.source_database)}, {depth.get(node.node_id) || 0} hop
                      {link ? `, ${predicateLabel(link.rel_type)}` : ''}
                    </span>
                  </button>
                )
              })}
            </div>
          </section>
        ))}
      </div>
    )
  }

  const columns = new Map()
  for (const node of nodes) {
    const hop = depth.get(node.node_id) || 0
    const lane = side.get(node.node_id) || 'downstream'
    const col = lane === 'upstream' ? hops - hop : lane === 'focus' ? hops : hops + hop
    if (!columns.has(col)) columns.set(col, [])
    columns.get(col).push(node)
  }
  for (const [col, items] of columns) {
    columns.set(col, items.slice(0, 12))
  }
  const visibleIds = new Set([...columns.values()].flat().map((node) => node.node_id))
  const visibleNodes = nodes.filter((node) => visibleIds.has(node.node_id))
  const visibleEdges = edges.filter((edge) => visibleIds.has(edge.start_node_id) && visibleIds.has(edge.end_node_id))
  const tallest = Math.max(1, ...[...columns.values()].map((items) => items.length))
  const height = Math.max(420, tallest * 68 + 40)
  const maxCol = Math.max(0, ...columns.keys(), hops * 2)
  const width = Math.max(920, (maxCol + 1) * 240)
  const positions = new Map()
  for (const [col, items] of columns) {
    items.forEach((node, index) => {
      positions.set(node.node_id, {
        x: 110 + (maxCol === 0 ? 0 : (col / maxCol) * (width - 220)),
        y: ((index + 1) / (items.length + 1)) * height,
      })
    })
  }

  return (
    <div
      className="kg-canvas"
      role="group"
      aria-label="Lineage graph"
      tabIndex={0}
      onKeyDown={(event) => {
        const ids = nodes.map((node) => node.node_id)
        const index = Math.max(0, ids.indexOf(selectedId))
        if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
          event.preventDefault()
          onSelectNode(ids[(index + 1) % ids.length])
        } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
          event.preventDefault()
          onSelectNode(ids[(index - 1 + ids.length) % ids.length])
        } else if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          onSelectNode(selectedId || ids[0])
        } else if (event.key === 'e' || event.key === 'E') {
          event.preventDefault()
          if (expandedIds.has(selectedId)) onCollapse(selectedId)
          else onExpand(selectedId)
        } else if (event.key === 'Escape') {
          event.preventDefault()
        }
      }}
    >
      <svg className="kg-canvas__svg" viewBox={`0 0 ${width} ${height}`} style={{ height: `${height}px`, transform: `scale(${view})`, transformOrigin: 'center top' }}>
        <defs>
          <marker id="kg-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill="var(--kg-edge)" />
          </marker>
        </defs>
        {visibleEdges.map((edge) => {
          const a = positions.get(edge.start_node_id)
          const b = positions.get(edge.end_node_id)
          if (!a || !b) return null
          const mx = (a.x + b.x) / 2
          const my = (a.y + b.y) / 2
          const selected = selectedEdgeId === edge.edge_id
          return (
            <g key={edge.edge_id}>
              <path
                d={`M ${a.x + 78} ${a.y} C ${mx} ${a.y}, ${mx} ${b.y}, ${b.x - 78} ${b.y}`}
                className={`kg-canvas__edge${selected ? ' is-selected' : ''}`}
                markerEnd="url(#kg-arrow)"
                tabIndex={0}
                role="button"
                aria-label={`${predicateLabel(edge.rel_type)} relationship`}
                onClick={() => onSelectEdge(edge.edge_id)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault()
                    onSelectEdge(edge.edge_id)
                  }
                }}
              />
              <g transform={`translate(${mx} ${my})`}>
                <rect x="-42" y="-11" width="84" height="22" rx="4" className="kg-canvas__edge-label" />
                <text textAnchor="middle" y="4">
                  {predicateLabel(edge.rel_type)}
                </text>
              </g>
            </g>
          )
        })}
        {visibleNodes.map((node) => {
          const point = positions.get(node.node_id)
          if (!point) return null
          const hop = depth.get(node.node_id) || 0
          const outer = hop === hops && node.node_id !== focusId
          const expanded = expandedIds.has(node.node_id)
          return (
            <g key={node.node_id} transform={`translate(${point.x} ${point.y})`}>
              <foreignObject x="-85" y="-26" width="170" height="52">
                <button
                  type="button"
                  className={`kg-node-card${selectedId === node.node_id ? ' is-selected' : ''}${focusId === node.node_id ? ' is-focus' : ''}`}
                  onClick={() => onSelectNode(node.node_id)}
                >
                  <strong>{node.display_name}</strong>
                  <span>
                    {domainLabel(node.source_database)}, {hop} hop
                  </span>
                </button>
              </foreignObject>
              {outer ? (
                <foreignObject x="92" y="-22" width="44" height="44">
                  <button
                    type="button"
                    className="kg-expand"
                    aria-label={expanded ? `Collapse ${node.display_name}` : `Expand ${node.display_name}`}
                    onClick={() => (expanded ? onCollapse(node.node_id) : onExpand(node.node_id))}
                  >
                    {expanded ? '−' : '+'}
                  </button>
                </foreignObject>
              ) : null}
            </g>
          )
        })}
      </svg>
      <p className="kg-help">
        Left to right: upstream on the left, downstream on the right. Arrow keys move between nodes, Enter selects, E expands.
      </p>
      <p className="kg-sr">{classLabel(nodes[0]?.label)}</p>
    </div>
  )
}
