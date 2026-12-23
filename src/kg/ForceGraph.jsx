import { useEffect, useMemo, useRef, useState } from 'react'
import { classLabel } from './labels.js'

function lineageLayout(nodes, edges, focusId, width, height) {
  const ids = nodes.map((node) => node.node_id)
  const focus = ids.includes(focusId) ? focusId : ids[0]
  const adj = new Map(ids.map((id) => [id, new Set()]))
  for (const edge of edges) {
    if (adj.has(edge.start_node_id) && adj.has(edge.end_node_id)) {
      adj.get(edge.start_node_id).add(edge.end_node_id)
      adj.get(edge.end_node_id).add(edge.start_node_id)
    }
  }
  const depth = new Map()
  if (focus) {
    const queue = [focus]
    depth.set(focus, 0)
    while (queue.length) {
      const current = queue.shift()
      for (const next of adj.get(current) || []) {
        if (!depth.has(next)) {
          depth.set(next, depth.get(current) + 1)
          queue.push(next)
        }
      }
    }
  }
  const columns = new Map()
  for (const id of ids) {
    const col = depth.has(id) ? depth.get(id) : 0
    if (!columns.has(col)) columns.set(col, [])
    columns.get(col).push(id)
  }
  const maxCol = Math.max(0, ...columns.keys())
  const positions = new Map()
  for (const [col, colIds] of columns) {
    colIds.forEach((id, index) => {
      const x = 70 + (maxCol === 0 ? width / 2 - 70 : (col / maxCol) * (width - 160))
      const y = ((index + 1) / (colIds.length + 1)) * height
      positions.set(id, { x, y })
    })
  }
  return positions
}

export default function ForceGraph({
  nodes,
  edges,
  selectedId,
  expandedIds,
  onSelect,
  onExpand,
  onCollapse,
}) {
  const width = 860
  const height = 360
  const dragRef = useRef(null)
  const [view, setView] = useState({ x: 0, y: 0, k: 1 })
  const positions = useMemo(
    () => lineageLayout(nodes, edges, selectedId, width, height),
    [nodes, edges, selectedId],
  )

  useEffect(() => {
    setView({ x: 0, y: 0, k: 1 })
  }, [nodes, edges, selectedId])

  function onWheel(event) {
    event.preventDefault()
    const next = Math.min(2.4, Math.max(0.55, view.k + (event.deltaY > 0 ? -0.08 : 0.08)))
    setView((current) => ({ ...current, k: next }))
  }

  function onPointerDown(event) {
    if (event.target.closest('[data-node]')) return
    dragRef.current = { x: event.clientX, y: event.clientY, vx: view.x, vy: view.y }
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  function onPointerMove(event) {
    if (!dragRef.current) return
    setView((current) => ({
      ...current,
      x: dragRef.current.vx + (event.clientX - dragRef.current.x),
      y: dragRef.current.vy + (event.clientY - dragRef.current.y),
    }))
  }

  function onPointerUp() {
    dragRef.current = null
  }

  return (
    <div className="kg-force">
      <svg
        className="kg-force__svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Lineage graph. Drag to pan, scroll to zoom, use plus or minus on a node to change hops."
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
      >
        <g transform={`translate(${view.x} ${view.y}) scale(${view.k})`}>
          {edges.map((edge) => {
            const a = positions.get(edge.start_node_id)
            const b = positions.get(edge.end_node_id)
            if (!a || !b) return null
            return (
              <path
                key={edge.edge_id}
                className="kg-force__edge"
                d={`M ${a.x} ${a.y} C ${(a.x + b.x) / 2} ${a.y}, ${(a.x + b.x) / 2} ${b.y}, ${b.x} ${b.y}`}
              />
            )
          })}
          {nodes.map((node) => {
            const point = positions.get(node.node_id)
            if (!point) return null
            const selected = node.node_id === selectedId
            const expanded = expandedIds?.has(node.node_id)
            return (
              <g
                key={node.node_id}
                data-node="1"
                className={`kg-force__node${selected ? ' is-selected' : ''}`}
                transform={`translate(${point.x} ${point.y})`}
              >
                <rect x="-58" y="-18" width="116" height="36" rx="6" onClick={() => onSelect(node.node_id)} />
                <text y="4" onClick={() => onSelect(node.node_id)}>
                  {node.display_name}
                </text>
                <g
                  className="kg-force__hop"
                  transform="translate(50 -18)"
                  onClick={(event) => {
                    event.stopPropagation()
                    if (expanded) onCollapse(node.node_id)
                    else onExpand(node.node_id)
                  }}
                >
                  <circle r="8" />
                  <text y="3">{expanded ? '−' : '+'}</text>
                </g>
                <title>
                  {node.display_name} · {classLabel(node.label)}
                </title>
              </g>
            )
          })}
        </g>
      </svg>
      <p className="kg-help">Left to right lineage. Drag to pan, scroll to zoom, use + or − on a node.</p>
    </div>
  )
}
