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
  const stageY = 24
  const stageH = 94
  const cy = 63
  const H = isWide ? 126 : 122

  const x1 = cx(0)
  const x2 = cx(1)
  const x3 = cx(2)
  const x4 = cx(3)
  const x5 = cx(4)
  const x6 = cx(5)
  const x7 = cx(6)

  const searchHalfW = 44
  const mouthX = x5 - searchHalfW
  const suckDx = mouthX + 3 - (x4 + 22)
  const dbToNeoDx = x4 - 24 - (x3 + 22)
  const searchToApimDx = x6 - 18 - (x5 + searchHalfW)
  const apimToAnsDx = x7 - 36 - (x6 + 18)

  const captions = ['S3 docs', 'yellow chunks', 'vector DB', 'Neo4j graph', 'hybrid search', 'APIM route', 'graph answer']
  const shadowId = `az-stage-sh-${inst}`

  return (
    <svg
      className="bx-azure-stage"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label="Animated pipeline overview above process flow: documents jump from S3 and split into yellow chunk blocks, embeddings enter the vector database cylinder, convert into a Neo4j node-and-edge network, and graph edges pull into the hybrid search bar before APIM routes the grounded answer."
      style={{
        '--az-dx': `${stepDx.toFixed(1)}px`,
        '--az-suck-dx': `${suckDx.toFixed(1)}px`,
        '--az-db-neo-dx': `${dbToNeoDx.toFixed(1)}px`,
        '--az-srch-apim-dx': `${searchToApimDx.toFixed(1)}px`,
        '--az-apim-ans-dx': `${apimToAnsDx.toFixed(1)}px`,
      }}
    >
      <defs>
        <filter id={shadowId} x="-15%" y="-15%" width="130%" height="140%">
          <feDropShadow dx="0" dy="1.5" stdDeviation="1.8" floodColor="#101828" floodOpacity="0.10" />
        </filter>
      </defs>

      <text
        x={pad}
        y={14}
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

      <rect
        x={pad}
        y={stageY}
        width={W - 2 * pad}
        height={stageH}
        rx="10"
        fill="rgba(255, 255, 255, 0.84)"
        stroke="#d4e6f1"
        strokeWidth="1"
      />

      {/* Subtle column guides + bottom ticks aligning directly with Step 1-7 cards on wide */}
      {AZURE_FLOW_STEPS.map((step, i) => (
        <g key={step.n}>
          {i < n - 1 && (
            <line
              x1={pad + i * stepDx + cw + gap / 2}
              y1={stageY + 10}
              x2={pad + i * stepDx + cw + gap / 2}
              y2={stageY + stageH - 20}
              stroke="#e5eff5"
              strokeWidth="1"
              strokeDasharray="3 4"
            />
          )}
          <text
            x={cx(i)}
            y={stageY + stageH - 10}
            textAnchor="middle"
            dominantBaseline="middle"
            fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
            fontSize="9.5"
            fontWeight="500"
            fill="#667085"
          >
            {captions[i]}
          </text>
          {isWide && (
            <line
              x1={cx(i)}
              y1={stageY + stageH}
              x2={cx(i)}
              y2={H}
              stroke="#bfd8e8"
              strokeWidth="1.2"
              strokeDasharray="2 2"
            />
          )}
        </g>
      ))}

      {/* Faint inter-station guide trails */}
      <path
        d={`M${x1 + 14},${cy - 8} Q${(x1 + x2) / 2},${cy - 30} ${x2 - 22},${cy - 6}`}
        fill="none"
        stroke="#fde68a"
        strokeWidth="1.4"
        strokeDasharray="3 3"
      />
      <path
        d={`M${x2 + 24},${cy - 4} Q${(x2 + x3) / 2},${cy - 28} ${x3},${cy - 18}`}
        fill="none"
        stroke="#fde68a"
        strokeWidth="1.4"
        strokeDasharray="3 3"
      />
      <path
        d={`M${x3 + 24},${cy} H${x4 - 28}`}
        fill="none"
        stroke="#cbd5e1"
        strokeWidth="1.4"
        strokeDasharray="3 3"
      />
      <path
        className="bx-az-anim bx-az-beam bx-az-beam--db-neo"
        d={`M${x3 + 24},${cy} H${x4 - 28}`}
        fill="none"
        stroke="#12b76a"
        strokeWidth="2.4"
        strokeLinecap="round"
        pathLength="100"
      />

      {/* Suction curves from Neo4j edges pulling directly into the Hybrid Search bar */}
      <g className="bx-az-suction-guides">
        <path
          d={`M${x4 + 22},${cy - 14} C${x4 + 56},${cy - 15} ${mouthX - 24},${cy - 5} ${mouthX + 2},${cy}`}
          fill="none"
          stroke="#bae6fd"
          strokeWidth="1.3"
          strokeDasharray="3 3"
        />
        <path
          d={`M${x4 + 8},${cy} C${x4 + 44},${cy} ${mouthX - 22},${cy} ${mouthX + 2},${cy}`}
          fill="none"
          stroke="#bbf7d0"
          strokeWidth="1.3"
          strokeDasharray="3 3"
        />
        <path
          d={`M${x4 + 20},${cy + 15} C${x4 + 54},${cy + 15} ${mouthX - 24},${cy + 5} ${mouthX + 2},${cy}`}
          fill="none"
          stroke="#bae6fd"
          strokeWidth="1.3"
          strokeDasharray="3 3"
        />

        <path
          className="bx-az-anim bx-az-suck-filament bx-az-suck-filament--1"
          d={`M${x4 + 22},${cy - 14} C${x4 + 56},${cy - 15} ${mouthX - 24},${cy - 5} ${mouthX + 2},${cy}`}
          fill="none"
          stroke="#0284c7"
          strokeWidth="2.3"
          strokeLinecap="round"
          pathLength="100"
        />
        <path
          className="bx-az-anim bx-az-suck-filament bx-az-suck-filament--2"
          d={`M${x4 + 8},${cy} C${x4 + 44},${cy} ${mouthX - 22},${cy} ${mouthX + 2},${cy}`}
          fill="none"
          stroke="#12b76a"
          strokeWidth="2.4"
          strokeLinecap="round"
          pathLength="100"
        />
        <path
          className="bx-az-anim bx-az-suck-filament bx-az-suck-filament--3"
          d={`M${x4 + 20},${cy + 15} C${x4 + 54},${cy + 15} ${mouthX - 24},${cy + 5} ${mouthX + 2},${cy}`}
          fill="none"
          stroke="#0ea5e9"
          strokeWidth="2.3"
          strokeLinecap="round"
          pathLength="100"
        />
      </g>

      {/* Search -> APIM -> Answer trails */}
      <path
        d={`M${x5 + searchHalfW + 2},${cy} H${x6 - 20}`}
        fill="none"
        stroke="#cbd5e1"
        strokeWidth="1.4"
        strokeDasharray="3 3"
      />
      <path
        className="bx-az-anim bx-az-beam bx-az-beam--srch-apim"
        d={`M${x5 + searchHalfW + 2},${cy} H${x6 - 20}`}
        fill="none"
        stroke="#0ea5e9"
        strokeWidth="2.4"
        strokeLinecap="round"
        pathLength="100"
      />
      <path
        d={`M${x6 + 20},${cy} H${x7 - 36}`}
        fill="none"
        stroke="#cbd5e1"
        strokeWidth="1.4"
        strokeDasharray="3 3"
      />
      <path
        className="bx-az-anim bx-az-beam bx-az-beam--apim-ans"
        d={`M${x6 + 20},${cy} H${x7 - 36}`}
        fill="none"
        stroke="#12b76a"
        strokeWidth="2.4"
        strokeLinecap="round"
        pathLength="100"
      />

      {/* STATION 1: S3 document stack */}
      <g filter={`url(#${shadowId})`}>
        <rect x={x1 - 18} y={cy - 18} width="26" height="32" rx="3" fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1" />
        <rect x={x1 - 13} y={cy - 14} width="26" height="32" rx="3" fill="#ffffff" stroke="#94a3b8" strokeWidth="1.1" />
        <path d={`M${x1 + 6},${cy - 14} L${x1 + 13},${cy - 7} H${x1 + 6} Z`} fill="#fef3c7" stroke="#f59e0b" strokeWidth="0.9" />
        <rect x={x1 - 8} y={cy - 7} width="11" height="2.4" rx="1.2" fill="#f59e0b" />
        <rect x={x1 - 8} y={cy - 1} width="16" height="2" rx="1" fill="#94a3b8" />
        <rect x={x1 - 8} y={cy + 4} width="13" height="2" rx="1" fill="#cbd5e1" />
        <rect x={x1 - 8} y={cy + 9} width="15" height="2" rx="1" fill="#cbd5e1" />
      </g>

      {/* STATION 2: Yellow chunk blocks */}
      <g className="bx-az-chunks" filter={`url(#${shadowId})`}>
        {[
          { dx: -27, dy: -16, cls: 'bx-az-chunk--1' },
          { dx: 2, dy: -16, cls: 'bx-az-chunk--2' },
          { dx: -27, dy: 3, cls: 'bx-az-chunk--3' },
          { dx: 2, dy: 3, cls: 'bx-az-chunk--4' },
        ].map((block) => (
          <g key={block.cls} className={`bx-az-anim bx-az-chunk ${block.cls}`}>
            <rect
              x={x2 + block.dx}
              y={cy + block.dy}
              width="25"
              height="14"
              rx="3"
              fill="#fef08a"
              stroke="#d97706"
              strokeWidth="1.2"
            />
            <line
              x1={x2 + block.dx + 4.5}
              y1={cy + block.dy + 5}
              x2={x2 + block.dx + 20.5}
              y2={cy + block.dy + 5}
              stroke="#b45309"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
            <line
              x1={x2 + block.dx + 4.5}
              y1={cy + block.dy + 9.5}
              x2={x2 + block.dx + 15.5}
              y2={cy + block.dy + 9.5}
              stroke="#d97706"
              strokeWidth="1.3"
              strokeLinecap="round"
            />
          </g>
        ))}
        {/* Slice flash line when document splits */}
        <line
          className="bx-az-anim bx-az-particle bx-az-slice"
          x1={x2 - 22}
          y1={cy - 18}
          x2={x2 + 22}
          y2={cy + 18}
          stroke="#f59e0b"
          strokeWidth="2"
          strokeLinecap="round"
        />
      </g>

      {/* STATION 3: Vector Database cylinder */}
      <g filter={`url(#${shadowId})`}>
        {/* Cylinder body */}
        <path
          d={`M${x3 - 23},${cy - 14} V${cy + 14} A23,7.5 0 0,0 ${x3 + 23},${cy + 14} V${cy - 14} Z`}
          fill="#ffffff"
          stroke="#64748b"
          strokeWidth="1.3"
        />
        {/* Illuminated vector storage layers inside DB */}
        <path
          className="bx-az-anim bx-az-db-band bx-az-db-band--1"
          d={`M${x3 - 22},${cy - 4} A22,6.5 0 0,0 ${x3 + 22},${cy - 4} V${cy + 4} A22,6.5 0 0,1 ${x3 - 22},${cy + 4} Z`}
          fill="#fef08a"
        />
        <path
          className="bx-az-anim bx-az-db-band bx-az-db-band--2"
          d={`M${x3 - 22},${cy + 5} A22,6.5 0 0,0 ${x3 + 22},${cy + 5} V${cy + 13} A22,6.5 0 0,1 ${x3 - 22},${cy + 13} Z`}
          fill="#dcfce7"
        />
        {/* Cylinder ribs */}
        <path d={`M${x3 - 23},${cy - 4} A23,7 0 0,0 ${x3 + 23},${cy - 4}`} fill="none" stroke="#94a3b8" strokeWidth="1" />
        <path d={`M${x3 - 23},${cy + 5} A23,7 0 0,0 ${x3 + 23},${cy + 5}`} fill="none" stroke="#94a3b8" strokeWidth="1" />
        {/* Top ellipse rim */}
        <ellipse cx={x3} cy={cy - 14} rx="23" ry="7.5" fill="#f0f9ff" stroke="#0284c7" strokeWidth="1.3" />
        <ellipse
          className="bx-az-anim bx-az-db-rim"
          cx={x3}
          cy={cy - 14}
          rx="16"
          ry="4.5"
          fill="none"
          stroke="#12b76a"
          strokeWidth="1.6"
        />
        {/* Subtle vector ticks on cylinder front */}
        <text
          x={x3}
          y={cy + 8}
          textAnchor="middle"
          dominantBaseline="middle"
          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
          fontSize="7.5"
          fontWeight="600"
          fill="#0f7a4c"
        >
          [0.8, 0.2]
        </text>
      </g>

      {/* STATION 4: Neo4j mini network (nodes + edges) */}
      <g className="bx-az-neo">
        {[
          [x4 - 23, cy - 14, x4, cy],
          [x4 - 19, cy + 15, x4, cy],
          [x4, cy, x4 + 22, cy - 14],
          [x4, cy, x4 + 20, cy + 15],
          [x4 - 23, cy - 14, x4 - 19, cy + 15],
          [x4 + 22, cy - 14, x4 + 20, cy + 15],
        ].map(([ax, ay, bx, by], idx) => (
          <g key={idx}>
            <line x1={ax} y1={ay} x2={bx} y2={by} stroke="#cbd5e1" strokeWidth="1.5" />
            <line
              className={`bx-az-anim bx-az-neo-edge bx-az-neo-edge--${idx + 1}`}
              x1={ax}
              y1={ay}
              x2={bx}
              y2={by}
              stroke={idx >= 2 ? '#12b76a' : '#0284c7'}
              strokeWidth="1.9"
              pathLength="100"
            />
          </g>
        ))}
        <circle className="bx-az-anim bx-az-neo-node bx-az-neo-node--1" cx={x4 - 23} cy={cy - 14} r="5.2" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1.5" />
        <circle className="bx-az-anim bx-az-neo-node bx-az-neo-node--2" cx={x4 - 19} cy={cy + 15} r="5.2" fill="#fef3c7" stroke="#d97706" strokeWidth="1.5" />
        <circle className="bx-az-anim bx-az-neo-node bx-az-neo-node--3" cx={x4} cy={cy} r="6.8" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.7" />
        <circle className="bx-az-anim bx-az-neo-node bx-az-neo-node--4" cx={x4 + 22} cy={cy - 14} r="5.5" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1.5" />
        <circle className="bx-az-anim bx-az-neo-node bx-az-neo-node--5" cx={x4 + 20} cy={cy + 15} r="5.5" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.5" />
      </g>

      {/* STATION 5: Hybrid Search Bar */}
      <g filter={`url(#${shadowId})`}>
        <rect
          className="bx-az-anim bx-az-search-bar"
          x={mouthX}
          y={cy - 14}
          width={searchHalfW * 2}
          height="28"
          rx="14"
          fill="#ffffff"
          stroke="#94a3b8"
          strokeWidth="1.4"
        />
        {/* Magnifying glass */}
        <g className="bx-az-anim bx-az-search-lens">
          <circle cx={mouthX + 14} cy={cy - 1} r="5" fill="none" stroke="#0f7a4c" strokeWidth="1.7" />
          <line x1={mouthX + 17.8} y1={cy + 2.8} x2={mouthX + 21} y2={cy + 6} stroke="#0f7a4c" strokeWidth="1.8" strokeLinecap="round" />
        </g>
        {/* Hybrid match pills / query bars inside search bar */}
        <rect className="bx-az-anim bx-az-search-hit bx-az-search-hit--1" x={mouthX + 26} y={cy - 6} width="26" height="4.5" rx="2.2" fill="#dcfce7" stroke="#12b76a" strokeWidth="0.8" />
        <rect className="bx-az-anim bx-az-search-hit bx-az-search-hit--2" x={mouthX + 55} y={cy - 6} width="22" height="4.5" rx="2.2" fill="#e0f2fe" stroke="#0284c7" strokeWidth="0.8" />
        <rect x={mouthX + 26} y={cy + 2} width="46" height="3.2" rx="1.6" fill="#cbd5e1" />
      </g>

      {/* STATION 6: Azure APIM Gateway Router */}
      <g className="bx-az-anim bx-az-apim" filter={`url(#${shadowId})`}>
        <rect x={x6 - 19} y={cy - 17} width="38" height="34" rx="8" fill="#f0f9ff" stroke="#29b5e8" strokeWidth="1.4" />
        <path d={`M${x6 - 10},${cy} H${x6 + 10}`} stroke="#0284c7" strokeWidth="1.6" strokeLinecap="round" />
        <path d={`M${x6 - 2},${cy - 8} L${x6 + 8},${cy} L${x6 - 2},${cy + 8}`} fill="none" stroke="#0284c7" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx={x6 - 10} cy={cy} r="2.2" fill="#12b76a" />
      </g>

      {/* STATION 7: Grounded Answer Card */}
      <g className="bx-az-anim bx-az-answer" filter={`url(#${shadowId})`}>
        <rect x={x7 - 35} y={cy - 20} width="70" height="40" rx="7" fill="#ffffff" stroke="#12b76a" strokeWidth="1.4" />
        <circle cx={x7 - 24} cy={cy - 10} r="4.2" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.1" />
        <path d={`M${x7 - 26},${cy - 10} L${x7 - 24.4},${cy - 8.4} L${x7 - 21.8},${cy - 11.4}`} fill="none" stroke="#0f7a4c" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
        <rect className="bx-az-anim bx-az-ans-line bx-az-ans-line--1" x={x7 - 16} y={cy - 11.5} width="42" height="3.2" rx="1.6" fill="#1a1f2c" />
        <rect className="bx-az-anim bx-az-ans-line bx-az-ans-line--2" x={x7 - 26} y={cy - 1.5} width="52" height="3" rx="1.5" fill="#64748b" />
        <rect className="bx-az-anim bx-az-ans-line bx-az-ans-line--3" x={x7 - 26} y={cy + 6.5} width="32" height="3" rx="1.5" fill="#94a3b8" />
        {/* Tiny graph citation badge bottom-right */}
        <line x1={x7 + 14} y1={cy + 10} x2={x7 + 24} y2={cy + 8} stroke="#12b76a" strokeWidth="1.1" />
        <circle cx={x7 + 14} cy={cy + 10} r="2.3" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1" />
        <circle cx={x7 + 24} cy={cy + 8} r="2.3" fill="#dcfce7" stroke="#12b76a" strokeWidth="1" />
      </g>

      {/* FLYING PARTICLES (rendered on top so arcs and suction are crisp) */}
      {/* 1 -> 2: Document jumping from S3 over to chunker */}
      <g className="bx-az-anim bx-az-particle bx-az-jump-doc" filter={`url(#${shadowId})`}>
        <rect x={x1 - 11} y={cy - 14} width="22" height="28" rx="3" fill="#ffffff" stroke="#f59e0b" strokeWidth="1.3" />
        <rect x={x1 - 6.5} y={cy - 7} width="13" height="2" rx="1" fill="#f59e0b" />
        <rect x={x1 - 6.5} y={cy - 2} width="11" height="1.8" rx="0.9" fill="#94a3b8" />
        <rect x={x1 - 6.5} y={cy + 3} width="12" height="1.8" rx="0.9" fill="#cbd5e1" />
      </g>

      {/* 2 -> 3: Yellow chunk blocks flying into Vector DB cylinder */}
      <g className="bx-az-anim bx-az-particle bx-az-chunk-fly bx-az-chunk-fly--1">
        <rect x={x2 - 10} y={cy - 8} width="18" height="11" rx="2.5" fill="#fde047" stroke="#d97706" strokeWidth="1.2" />
      </g>
      <g className="bx-az-anim bx-az-particle bx-az-chunk-fly bx-az-chunk-fly--2">
        <rect x={x2 - 8} y={cy + 1} width="16" height="10" rx="2.5" fill="#fef08a" stroke="#ca8a04" strokeWidth="1.2" />
      </g>

      {/* 4 -> 5: Neo4j mini nodes + edge segment getting sucked into the Hybrid Search Bar */}
      <g className="bx-az-anim bx-az-particle bx-az-suck-node bx-az-suck-node--top">
        <line x1={x4 + 14} y1={cy - 10} x2={x4 + 22} y2={cy - 14} stroke="#0284c7" strokeWidth="1.6" />
        <circle cx={x4 + 22} cy={cy - 14} r="4.2" fill="#e0f2fe" stroke="#0284c7" strokeWidth="1.4" />
      </g>
      <g className="bx-az-anim bx-az-particle bx-az-suck-node bx-az-suck-node--mid">
        <circle cx={x4 + 16} cy={cy} r="3.8" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.4" />
      </g>
      <g className="bx-az-anim bx-az-particle bx-az-suck-node bx-az-suck-node--bot">
        <line x1={x4 + 12} y1={cy + 11} x2={x4 + 20} y2={cy + 15} stroke="#12b76a" strokeWidth="1.6" />
        <circle cx={x4 + 20} cy={cy + 15} r="4.2" fill="#dcfce7" stroke="#12b76a" strokeWidth="1.4" />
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
