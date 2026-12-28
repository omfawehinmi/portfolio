import { useLayoutEffect, useRef, useState } from 'react'
import { cardLayout } from './cardFigures.js'
import LiamNodePop from './LiamNodePop.jsx'
import {
  liamPublicArrow,
  liamPublicBegin,
  liamPublicGroup,
  liamPublicLine,
  liamPublicNode,
  liamPublicSvg,
  PLATFORM,
} from './architectureSvg.js'

// Card F Azure GraphRAG. Liam ERD Style A chrome from architectureSvg.js.
// Locked path: private S3 -> Container Apps Jobs (chunk + one-time BGE) ->
// Neo4j on Container Apps (minReplicas 0, graph + embeddings) -> Neo4j hybrid
// search (vector + full-text with RRF, 1-3 hop Cypher, BGE re-ranker sidecar).
// Models route through API Management Consumption. No Azure AI Search.
// Layouts: wide (960+), medium (540-959), narrow (under 540).
// Large variants are used when Show more is open.

const flab = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'start'}" dominant-baseline="middle" font-family="Poppins, sans-serif" font-size="12" font-weight="500" letter-spacing="0.4" fill="#5b6472">${String(t).toUpperCase()}</text>`

const farrow = (_id, d, accent = false) => liamPublicArrow(d, accent)
const fline = (d) => liamPublicLine(d)

function fnode(_id, x, y, w, h, title, subs, hero, o = {}) {
  return liamPublicNode(x, y, w, h, title, subs, {
    hero,
    header: o.header,
    platform: o.platform,
    noteTitle: o.noteTitle,
    noteText: o.noteText,
    id: o.id,
  })
}

function fgroup(x, y, w, h, t) {
  return liamPublicGroup(x, y, w, h, t)
}

function fwrap(id, W, H, body, alt, cls) {
  return liamPublicSvg(W, H, alt, body, cls)
}

const ARCH_ALT =
  'Architecture diagram in five lanes, left to right. Source: a private S3 bucket. Jobs: Azure Container Apps Jobs chunk documents and build one-time BGE embeddings. Graph: Neo4j on Azure Container Apps, minReplicas 0, holds the knowledge graph and embeddings. Search: Neo4j hybrid search runs vector and full-text retrieval. Gateway: Azure API Management Consumption routes model calls.'

const FLOW_ALT =
  'Process flow. Files land in a private S3 bucket. Container Apps Jobs chunk the documents and build one-time BGE embeddings. Neo4j on Container Apps stores the graph and embeddings. Neo4j hybrid search retrieves with vector and full-text search. API Management routes the model, and GraphRAG answers from the graph.'

export const AZURE_FLOW_STEPS = [
  { n: 1, type: 'trigger', label: ['Files land in', 'private S3'], platform: 's3' },
  { n: 2, type: 'action', label: ['Jobs chunk', 'the documents'], platform: 'python' },
  { n: 3, type: 'action', label: ['One-time BGE', 'embeddings'], platform: 'python' },
  { n: 4, type: 'action', label: ['Neo4j graph', 'embeddings'], platform: 'neo4j' },
  { n: 5, type: 'action', label: ['Neo4j hybrid', 'search'], platform: 'neo4j' },
  { n: 6, type: 'action', label: ['APIM routes', 'the model'], platform: 'azure' },
  { n: 7, type: 'outcome', label: ['Answer from', 'the graph'], platform: 'neo4j' },
]

const ARCH_LANES = [
  {
    label: 'Source',
    nodes: [{
      t: 'Private S3 bucket',
      s: ['source documents'],
      hero: false,
      header: 'AWS S3',
      platform: 's3',
      noteTitle: 'Private S3 bucket',
      noteText: 'Files land here first. The jobs read those documents.',
    }],
  },
  {
    label: 'Jobs',
    nodes: [{
      t: 'Container Apps Jobs',
      s: ['chunk documents', 'one-time BGE'],
      hero: false,
      header: 'Azure Jobs',
      platform: 'azure',
      noteTitle: 'Container Apps Jobs',
      noteText: 'The jobs chunk the documents and build one-time BGE embeddings.',
    }],
  },
  {
    label: 'Graph',
    nodes: [{
      t: ['Neo4j on', 'Container Apps'],
      s: ['minReplicas 0', 'graph + embeddings'],
      hero: true,
      header: 'Neo4j · Azure',
      platform: 'neo4j',
      noteTitle: 'Neo4j on Container Apps',
      noteText: 'Neo4j holds the knowledge graph and the embeddings, with minReplicas 0.',
    }],
  },
  {
    label: 'Search',
    nodes: [{
      t: ['Neo4j hybrid', 'search'],
      s: ['vector + full-text'],
      hero: false,
      header: 'Neo4j',
      platform: 'neo4j',
      noteTitle: 'Neo4j hybrid search',
      noteText: 'Retrieval runs in Neo4j on Azure. Vector and full-text search fuse with RRF, then 1 to 3 hop Cypher traversal and a BGE re-ranker sidecar.',
    }],
  },
  {
    label: 'Gateway',
    nodes: [{
      t: ['API Management', 'Consumption'],
      s: ['AI gateway for models'],
      hero: false,
      header: 'Azure APIM',
      platform: 'azure',
      noteTitle: 'API Management',
      noteText: 'API Management Consumption is the AI gateway for model calls. GraphRAG then answers from the graph.',
    }],
  },
]

function drawLane(id, lane, x, y, cw, gh, large) {
  let o = fgroup(x, y, cw, gh, lane.label)
  let a = ''
  const nh = large ? 108 : 104
  if (lane.nodes.length === 1) {
    o += fnode(id, x + 8, y + 32, cw - 16, nh, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero, lane.nodes[0])
  } else {
    o += fnode(id, x + 8, y + 30, cw - 16, large ? 72 : 64, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero, {
      ts: large ? 14 : 13,
    })
    a += farrow(id, `M${x + cw / 2},${y + (large ? 104 : 96)} V${y + (large ? 114 : 106)}`)
    o += fnode(id, x + 8, y + (large ? 116 : 108), cw - 16, large ? 68 : 60, lane.nodes[1].t, lane.nodes[1].s, lane.nodes[1].hero, {
      ts: large ? 14 : 13,
    })
  }
  return { o, a }
}

function diagramWidth(width, fallback) {
  return Math.max(280, Math.round(width || fallback))
}

function archWide(id, large, width) {
  liamPublicBegin(id)
  const W = diagramWidth(width, 1060)
  const pad = 8
  const gap = 22
  const cw = (W - 2 * pad - 4 * gap) / 5
  const top = 6
  const gh = large ? 156 : 148
  let o = ''
  let a = ''
  ARCH_LANES.forEach((lane, i) => {
    const x = pad + i * (cw + gap)
    const drawn = drawLane(id, lane, x, top, cw, gh, large)
    o += drawn.o
    a += drawn.a
    if (i < ARCH_LANES.length - 1) a += farrow(id, `M${x + cw + 2},${top + gh / 2} H${x + cw + gap - 3}`, !!ARCH_LANES[i + 1].nodes[0].hero)
  })
  return fwrap(id, W, top + gh + 8, a + o, ARCH_ALT, large ? 'bx-f-diagram bx-f-diagram--large bx-azure-arch' : 'bx-f-diagram bx-azure-arch')
}

function archMedium(id, large, width) {
  liamPublicBegin(id)
  const W = diagramWidth(width, 640)
  const pad = 8
  const gap = 16
  const top = 6
  const gh = large ? 156 : 148
  const cw3 = (W - 2 * pad - 2 * gap) / 3
  let o = ''
  let a = ''
  ARCH_LANES.slice(0, 3).forEach((lane, i) => {
    const x = pad + i * (cw3 + gap)
    const drawn = drawLane(id, lane, x, top, cw3, gh, large)
    o += drawn.o
    a += drawn.a
    if (i < 2) a += farrow(id, `M${x + cw3 + 2},${top + gh / 2} H${x + cw3 + gap - 3}`, !!ARCH_LANES[i + 1].nodes[0].hero)
  })
  const row2 = top + gh + 28
  const cw2 = (W - 2 * pad - gap) / 2
  const fromX = pad + 2 * (cw3 + gap) + cw3 / 2
  a += fline(`M${fromX},${top + gh + 2} V${top + gh + 14}`)
  a += fline(`M${pad + cw2 / 2},${top + gh + 14} H${fromX}`)
  a += farrow(id, `M${pad + cw2 / 2},${top + gh + 14} V${row2 - 3}`)
  ARCH_LANES.slice(3).forEach((lane, i) => {
    const x = pad + i * (cw2 + gap)
    const drawn = drawLane(id, lane, x, row2, cw2, gh, large)
    o += drawn.o
    a += drawn.a
    if (i === 0) a += farrow(id, `M${x + cw2 + 2},${row2 + gh / 2} H${x + cw2 + gap - 3}`)
  })
  return fwrap(id, W, row2 + gh + 8, a + o, ARCH_ALT, large ? 'bx-f-diagram bx-f-diagram--large bx-azure-arch' : 'bx-f-diagram bx-azure-arch')
}

function archStacked(id, W, large) {
  liamPublicBegin(id)
  const pad = 8
  const iw = W - 16
  let o = ''
  let a = ''
  let y = 4
  ARCH_LANES.forEach((lane, i) => {
    const h = large ? 150 : 144
    const drawn = drawLane(id, lane, pad, y, iw, h, large)
    o += drawn.o
    a += drawn.a
    if (i < ARCH_LANES.length - 1) a += farrow(id, `M${W / 2},${y + h + 2} V${y + h + 16}`, !!ARCH_LANES[i + 1].nodes[0].hero)
    y += h + 20
  })
  return fwrap(id, W, y, a + o, ARCH_ALT, large ? 'bx-f-diagram bx-f-diagram--large bx-azure-arch' : 'bx-f-diagram bx-azure-arch')
}

function stepCard(id, x, y, w, h, step) {
  return liamPublicNode(x, y, w, h, step.label, [], {
    hero: step.type === 'outcome',
    header: `${step.n} · ${step.type}`,
    platform: step.platform,
    noteTitle: step.label.join(' '),
    noteText: `Step ${step.n} is the ${step.type} in the Azure GraphRAG process flow.`,
    id: `flow-${step.n}`,
  })
}

function flowWide(id, large, width, showHeading = true) {
  liamPublicBegin(id)
  const W = diagramWidth(width, 1060)
  const pad = 8
  const gap = 16
  const n = AZURE_FLOW_STEPS.length
  const cw = (W - 2 * pad - (n - 1) * gap) / n
  const top = showHeading ? 28 : 2
  const boxH = large ? 96 : 88
  let o = showHeading ? flab(pad, 16, 'Process flow') : ''
  let a = ''
  AZURE_FLOW_STEPS.forEach((step, i) => {
    const x = pad + i * (cw + gap)
    o += stepCard(id, x, top + 6, cw, boxH, step)
    if (i < n - 1) a += farrow(id, `M${x + cw + 2},${top + 6 + boxH / 2} H${x + cw + gap - 3}`, AZURE_FLOW_STEPS[i + 1].type === 'outcome')
  })
  return fwrap(id, W, top + boxH + 18, a + o, FLOW_ALT, large ? 'bx-azure-flow bx-f-diagram--large' : 'bx-azure-flow')
}

function flowMedium(id, large, width, showHeading = true) {
  liamPublicBegin(id)
  const W = diagramWidth(width, 640)
  const pad = 8
  const gap = 14
  const cw = (W - 2 * pad - 2 * gap) / 3
  const rows = [AZURE_FLOW_STEPS.slice(0, 3), AZURE_FLOW_STEPS.slice(3, 5), AZURE_FLOW_STEPS.slice(5)]
  let o = showHeading ? flab(pad, 16, 'Process flow') : ''
  let a = ''
  let y = showHeading ? 28 : 6
  rows.forEach((row, ri) => {
    const rowH = large ? 112 : 104
    row.forEach((step, i) => {
      const x = pad + i * (cw + gap)
      o += stepCard(id, x, y + 14, cw, large ? 92 : 86, step)
      if (i < row.length - 1) a += farrow(id, `M${x + cw + 2},${y + 58} H${x + cw + gap - 3}`, row[i + 1].type === 'outcome')
    })
    if (ri < rows.length - 1) {
      const lastX = pad + (row.length - 1) * (cw + gap) + cw / 2
      const nextX = pad + cw / 2
      const bottom = y + 14 + (large ? 92 : 86)
      const next = y + rowH + 28 + 14
      const mid = (bottom + next) / 2
      a += farrow(id, `M${lastX},${bottom + 2} V${mid} H${nextX} V${next - 3}`)
    }
    y += rowH + 28
  })
  return fwrap(id, W, y, a + o, FLOW_ALT, large ? 'bx-azure-flow bx-f-diagram--large' : 'bx-azure-flow')
}

function flowStacked(id, W, large, showHeading = true) {
  liamPublicBegin(id)
  const pad = 10
  const iw = W - 20
  let o = showHeading ? flab(pad, 16, 'Process flow') : ''
  let a = ''
  let y = showHeading ? 28 : 8
  AZURE_FLOW_STEPS.forEach((step, i) => {
    o += stepCard(id, pad, y, iw, large ? 96 : 90, step)
    y += large ? 96 : 90
    if (i < AZURE_FLOW_STEPS.length - 1) {
      a += farrow(id, `M${W / 2},${y + 2} V${y + 18}`, AZURE_FLOW_STEPS[i + 1].type === 'outcome')
      y += 22
    }
  })
  return fwrap(id, W, y + 8, a + o, FLOW_ALT, large ? 'bx-azure-flow bx-f-diagram--large' : 'bx-azure-flow')
}

function azureLayout(width, fallback) {
  if (width >= 960) return 'wide'
  if (width >= 540) return 'medium'
  if (width > 0) return 'narrow'
  return fallback || cardLayout()
}

export function cardFSvg(inst, layout, large, width) {
  layout = width ? azureLayout(width, layout) : (layout || cardLayout())
  const id = `f${inst || ''}${large ? 'L' : ''}${layout}`
  if (layout === 'wide') return archWide(id, !!large, width)
  if (layout === 'medium') return archMedium(id, !!large, width)
  return archStacked(id, diagramWidth(width, 330), !!large)
}

export function azureProcessFlowSvg(inst, layout, large, width, showHeading = true) {
  layout = width ? azureLayout(width, layout) : (layout || cardLayout())
  const id = `af${inst || ''}${large ? 'L' : ''}${layout}`
  if (layout === 'wide') return flowWide(id, !!large, width, showHeading)
  if (layout === 'medium') return flowMedium(id, !!large, width, showHeading)
  return flowStacked(id, diagramWidth(width, 330), !!large, showHeading)
}

function GraphRagPipelineStage({ width, layout, inst }) {
  const isWide = layout === 'wide'
  const W = isWide ? diagramWidth(width, 1060) : 980
  const pad = 8
  const gap = isWide ? 16 : 14
  const n = AZURE_FLOW_STEPS.length
  const cw = (W - 2 * pad - (n - 1) * gap) / n
  const stepDx = cw + gap
  const cx = (i) => pad + i * stepDx + cw / 2
  const cy = 52
  const H = 84

  const x1 = cx(0)
  const x2 = cx(1)
  const x3 = cx(2)
  const x4 = cx(3)
  const x5 = cx(4)
  const x6 = cx(5)
  const x7 = cx(6)

  const searchHalfW = 46
  const searchLeft = x5 - searchHalfW
  const shadowId = `az-stage-sh-${inst}`
  const typeClipId = `az-type-clip-${inst}`

  // Exact Card-4 graph coordinates matching the 5 nodes' arrival positions
  const neoEdges = [
    [x4 - 22, cy - 13, x4, cy],
    [x4 - 18, cy + 14, x4, cy],
    [x4 - 22, cy - 13, x4 - 18, cy + 14],
    [x4, cy, x4 + 21, cy - 13],
    [x4, cy, x4 + 19, cy + 14],
    [x4 + 21, cy - 13, x4 + 19, cy + 14],
  ]

  return (
    <svg
      className="bx-azure-stage"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label="Sequential stage-by-stage animation above process flow: a document appears above S3, moves to the second step and splits into four yellow chunks, a vector database appears and absorbs each chunk one by one, the database breaks into five nodes that move one by one above Neo4j and connect into a graph, then a search bar appears with typing and pulls each graph node in one by one before routing through APIM to the answer."
      style={{ '--az-dx': `${stepDx.toFixed(1)}px` }}
    >
      <defs>
        <filter id={shadowId} x="-20%" y="-20%" width="140%" height="150%">
          <feDropShadow dx="0" dy="1.5" stdDeviation="1.6" floodColor="#101828" floodOpacity="0.10" />
        </filter>
        <clipPath id={typeClipId}>
          <rect className="bx-az-anim bx-az-type-reveal" x={searchLeft + 24} y={cy - 9} width="64" height="18" />
        </clipPath>
      </defs>

      <text
        x={pad}
        y={13}
        textAnchor="start"
        dominantBaseline="middle"
        fontFamily="Poppins, sans-serif"
        fontSize="12"
        fontWeight="500"
        letterSpacing="0.4"
        fill="#5b6472"
      >
        PROCESS FLOW
      </text>

      {/* ACT 1: Single document appears at Card 1, moves over to Card 2, and turns into 4 yellow chunks */}
      <g className="bx-az-anim bx-az-actor bx-az-doc" filter={`url(#${shadowId})`}>
        <rect x={x1 - 12} y={cy - 15} width="24" height="30" rx="3.5" fill="#ffffff" stroke="#94a3b8" strokeWidth="1.3" />
        <path d={`M${x1 + 5},${cy - 15} L${x1 + 12},${cy - 8} H${x1 + 5} Z`} fill="#fef3c7" stroke="#f59e0b" strokeWidth="1" />
        <rect x={x1 - 7.5} y={cy - 7} width="10" height="2.4" rx="1.2" fill="#f59e0b" />
        <rect x={x1 - 7.5} y={cy - 1.5} width="15" height="2" rx="1" fill="#94a3b8" />
        <rect x={x1 - 7.5} y={cy + 3.5} width="12" height="2" rx="1" fill="#cbd5e1" />
        <rect x={x1 - 7.5} y={cy + 8.5} width="14" height="2" rx="1" fill="#cbd5e1" />
      </g>

      {/* ACT 2a: Vector database cylinder appears at Card 3 right before chunks fly into it, fills as chunks enter, then breaks into nodes */}
      <g className="bx-az-anim bx-az-actor bx-az-db" filter={`url(#${shadowId})`}>
        <path
          d={`M${x3 - 21},${cy - 13} V${cy + 13} A21,6.5 0 0,0 ${x3 + 21},${cy + 13} V${cy - 13} Z`}
          fill="#ffffff"
          stroke="#64748b"
          strokeWidth="1.3"
        />
        <path
          className="bx-az-anim bx-az-db-layer bx-az-db-layer--1"
          d={`M${x3 - 20},${cy - 12} A20,6 0 0,0 ${x3 + 20},${cy - 12} V${cy - 4} A20,6 0 0,1 ${x3 - 20},${cy - 4} Z`}
          fill="#fef08a"
        />
        <path
          className="bx-az-anim bx-az-db-layer bx-az-db-layer--2"
          d={`M${x3 - 20},${cy - 4} A20,6 0 0,0 ${x3 + 20},${cy - 4} V${cy + 4.5} A20,6 0 0,1 ${x3 - 20},${cy + 4.5} Z`}
          fill="#bae6fd"
        />
        <path
          className="bx-az-anim bx-az-db-layer bx-az-db-layer--3"
          d={`M${x3 - 20},${cy + 4.5} A20,6 0 0,0 ${x3 + 20},${cy + 4.5} V${cy + 12.5} A20,6 0 0,1 ${x3 - 20},${cy + 12.5} Z`}
          fill="#bbf7d0"
        />
        <path d={`M${x3 - 21},${cy - 4} A21,6.2 0 0,0 ${x3 + 21},${cy - 4}`} fill="none" stroke="#94a3b8" strokeWidth="1" />
        <path d={`M${x3 - 21},${cy + 4.5} A21,6.2 0 0,0 ${x3 + 21},${cy + 4.5}`} fill="none" stroke="#94a3b8" strokeWidth="1" />
        <ellipse cx={x3} cy={cy - 13} rx="21" ry="6.5" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1.3" />
      </g>

      {/* ACT 2b: Four yellow chunks form at Card 2 from the document, then take off ONE BY ONE into the database */}
      <g filter={`url(#${shadowId})`}>
        {[
          { dx: -24, dy: -14, cls: 'bx-az-chunk--1' },
          { dx: 2, dy: -14, cls: 'bx-az-chunk--2' },
          { dx: -24, dy: 2, cls: 'bx-az-chunk--3' },
          { dx: 2, dy: 2, cls: 'bx-az-chunk--4' },
        ].map((block) => (
          <g key={block.cls} className={`bx-az-anim bx-az-actor bx-az-chunk ${block.cls}`}>
            <rect
              x={x2 + block.dx}
              y={cy + block.dy}
              width="22"
              height="12"
              rx="3"
              fill="#fef08a"
              stroke="#d97706"
              strokeWidth="1.3"
            />
            <line
              x1={x2 + block.dx + 4}
              y1={cy + block.dy + 4.5}
              x2={x2 + block.dx + 18}
              y2={cy + block.dy + 4.5}
              stroke="#b45309"
              strokeWidth="1.3"
              strokeLinecap="round"
            />
            <line
              x1={x2 + block.dx + 4}
              y1={cy + block.dy + 8}
              x2={x2 + block.dx + 13}
              y2={cy + block.dy + 8}
              stroke="#d97706"
              strokeWidth="1.2"
              strokeLinecap="round"
            />
          </g>
        ))}
      </g>

      {/* ACT 3b: Graph edges appear at Card 4 once the 5 nodes arrive, then fade as nodes get pulled into search bar */}
      <g className="bx-az-actor">
        {neoEdges.map(([ax, ay, bx, by], idx) => (
          <line
            key={idx}
            className={`bx-az-anim bx-az-graph-edge bx-az-graph-edge--${idx + 1}`}
            x1={ax}
            y1={ay}
            x2={bx}
            y2={by}
            stroke={idx >= 3 ? '#12b76a' : '#0284c7'}
            strokeWidth="1.8"
            strokeLinecap="round"
            pathLength="100"
          />
        ))}
      </g>

      {/* ACT 4a: Search bar appears at Card 5 with live typing before absorbing the graph nodes one by one */}
      <g className="bx-az-anim bx-az-actor bx-az-search-wrap" filter={`url(#${shadowId})`}>
        <rect
          className="bx-az-anim bx-az-search-box"
          x={searchLeft}
          y={cy - 14}
          width={searchHalfW * 2}
          height="28"
          rx="14"
          fill="#ffffff"
          stroke="#94a3b8"
          strokeWidth="1.4"
        />
        <g className="bx-az-anim bx-az-search-lens">
          <circle cx={searchLeft + 13} cy={cy - 0.8} r="4.6" fill="none" stroke="#0f7a4c" strokeWidth="1.6" />
          <line x1={searchLeft + 16.5} y1={cy + 2.6} x2={searchLeft + 19.6} y2={cy + 5.7} stroke="#0f7a4c" strokeWidth="1.7" strokeLinecap="round" />
        </g>
        <text
          x={searchLeft + 25}
          y={cy + 0.5}
          dominantBaseline="middle"
          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
          fontSize="8.8"
          fontWeight="500"
          fill="#334155"
          clipPath={`url(#${typeClipId})`}
        >
          graph query
        </text>
        <line
          className="bx-az-anim bx-az-caret"
          x1={searchLeft + 25}
          y1={cy - 6}
          x2={searchLeft + 25}
          y2={cy + 6}
          stroke="#12b76a"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
      </g>

      {/* ACT 3a & 4b: Five small nodes break out of the DB at Card 3 -> move ONE BY ONE to Card 4 -> then enter Search Bar at Card 5 ONE BY ONE */}
      <g className="bx-az-actor">
        <circle className="bx-az-anim bx-az-node bx-az-node--1" cx={x3 - 10} cy={cy - 8} r="5" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1.5" />
        <circle className="bx-az-anim bx-az-node bx-az-node--2" cx={x3 - 8} cy={cy + 8} r="5" fill="#fef08a" stroke="#d97706" strokeWidth="1.5" />
        <circle className="bx-az-anim bx-az-node bx-az-node--3" cx={x3} cy={cy} r="6.2" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.6" />
        <circle className="bx-az-anim bx-az-node bx-az-node--4" cx={x3 + 10} cy={cy - 6} r="5.2" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1.5" />
        <circle className="bx-az-anim bx-az-node bx-az-node--5" cx={x3 + 9} cy={cy + 7} r="5.2" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.5" />
      </g>

      {/* ACT 5a: Short connector from Search Bar into APIM arrow (Card 5 -> 6) */}
      <path
        className="bx-az-anim bx-az-actor bx-az-srch-apim-line"
        d={`M${x5 + searchHalfW + 2},${cy} H${x6 - 19}`}
        fill="none"
        stroke="#0284c7"
        strokeWidth="2"
        strokeLinecap="round"
        pathLength="100"
      />

      {/* ACT 5b: APIM arrow card at Card 6 */}
      <g className="bx-az-anim bx-az-actor bx-az-apim" filter={`url(#${shadowId})`}>
        <rect x={x6 - 17} y={cy - 15} width="34" height="30" rx="8" fill="#f0f9ff" stroke="#0284c7" strokeWidth="1.4" />
        <path d={`M${x6 - 9},${cy} H${x6 + 9}`} stroke="#0284c7" strokeWidth="1.6" strokeLinecap="round" />
        <path d={`M${x6 - 2},${cy - 7} L${x6 + 7},${cy} L${x6 - 2},${cy + 7}`} fill="none" stroke="#0284c7" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      </g>

      {/* ACT 5c: Answer paper appears at Card 7; 3 little lines shoot out of APIM arrow and land as written text on the paper */}
      <g className="bx-az-anim bx-az-actor bx-az-paper" filter={`url(#${shadowId})`}>
        <rect x={x7 - 32} y={cy - 18} width="64" height="36" rx="7" fill="#ffffff" stroke="#12b76a" strokeWidth="1.45" />
        <g className="bx-az-anim bx-az-paper-badge">
          <circle cx={x7 - 22} cy={cy - 9} r="3.8" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.1" />
          <path d={`M${x7 - 23.8},${cy - 9} L${x7 - 22.3},${cy - 7.5} L${x7 - 20},${cy - 10.3}`} fill="none" stroke="#0f7a4c" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" />
          <line x1={x7 + 12} y1={cy + 9} x2={x7 + 21} y2={cy + 7.5} stroke="#12b76a" strokeWidth="1.1" />
          <circle cx={x7 + 12} cy={cy + 9} r="2.1" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1" />
          <circle cx={x7 + 21} cy={cy + 7.5} r="2.1" fill="#dcfce7" stroke="#12b76a" strokeWidth="1" />
        </g>
      </g>
      <g className="bx-az-actor">
        <rect className="bx-az-anim bx-az-out-line bx-az-out-line--1" x={x7 - 14} y={cy - 10.5} width="36" height="3" rx="1.5" fill="#1a1f2c" />
        <rect className="bx-az-anim bx-az-out-line bx-az-out-line--2" x={x7 - 23} y={cy - 1.2} width="46" height="2.8" rx="1.4" fill="#64748b" />
        <rect className="bx-az-anim bx-az-out-line bx-az-out-line--3" x={x7 - 23} y={cy + 6.5} width="30" height="2.8" rx="1.4" fill="#94a3b8" />
      </g>
    </svg>
  )
}

function GraphRagAzureFigure({ large = false, inst = 'tile' }) {
  const hostRef = useRef(null)
  const [flow, setFlow] = useState('')
  const [arch, setArch] = useState('')
  const [stage, setStage] = useState({ width: 1060, layout: 'wide' })

  useLayoutEffect(() => {
    const render = () => {
      const width = Math.round(hostRef.current?.getBoundingClientRect().width || 0)
      if (width < 40) return
      const layout = azureLayout(width)
      setStage({ width, layout })
      setFlow(azureProcessFlowSvg(inst, layout, large, width, false))
      setArch(cardFSvg(inst, layout, large, width))
    }
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(render)
    else render()
    window.addEventListener('resize', render)
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(render) : null
    if (observer && hostRef.current) observer.observe(hostRef.current)
    return () => {
      window.removeEventListener('resize', render)
      if (observer) observer.disconnect()
    }
  }, [inst, large])

  return (
    <div className="bx-svg-wrap" ref={hostRef}>
      {!arch ? null : (
        <>
      <figure className="bx-azure-fig">
        <GraphRagPipelineStage width={stage.width} layout={stage.layout} inst={inst} />
        <div dangerouslySetInnerHTML={{ __html: flow }} />
        <figcaption>Process flow</figcaption>
        <p className="bx-azure-desc">{FLOW_ALT}</p>
        <ol className="bx-azure-desc">
          {AZURE_FLOW_STEPS.map((step) => (
            <li key={step.n}>
              Step {step.n}, {step.type}: {step.label.join(' ')}
              {step.branch ? `; if ${step.branch.tag.toLowerCase()}: ${step.branch.text.join(' ')}` : ''}
            </li>
          ))}
        </ol>
      </figure>
      <figure className="bx-azure-fig">
        <div dangerouslySetInnerHTML={{ __html: arch }} />
        <p className="bx-azure-desc">{ARCH_ALT}</p>
      </figure>
      <a
        className="bx-azure-infra-bar"
        href="#project-lead"
        onClick={(event) => {
          event.stopPropagation()
          const lead = document.getElementById('project-lead')
          if (!lead) return
          event.preventDefault()
          lead.scrollIntoView({ behavior: 'smooth', block: 'start' })
          history.replaceState(null, '', '#project-lead')
        }}
      >
        <span className="bx-azure-infra-bar__head">Household Data Infrastructure</span>
        <span className="bx-azure-infra-bar__body">
          <span className="bx-azure-infra-bar__copy">The warehouse, pipelines, and semantic layer sit underneath this Azure GraphRAG path</span>
          <span className="bx-azure-infra-bar__go">Open the Household Data Infrastructure card ↓</span>
        </span>
        <span
          className="bx-azure-infra-bar__plat"
          style={{ background: PLATFORM.snowflake.bg, borderColor: PLATFORM.snowflake.stroke }}
          aria-hidden="true"
        >
          <img src={PLATFORM.snowflake.src} alt="" />
        </span>
      </a>
        </>
      )}
    </div>
  )
}

export default function GraphRagAzureDiagram({ large = false }) {
  return (
    <div className="bx-fig" data-diagram-slot="card-f">
      <LiamNodePop>
        <div hidden={large}>
          <GraphRagAzureFigure large={false} inst="tile" />
        </div>
        <div hidden={!large}>
          <GraphRagAzureFigure large inst="open" />
        </div>
      </LiamNodePop>
    </div>
  )
}
