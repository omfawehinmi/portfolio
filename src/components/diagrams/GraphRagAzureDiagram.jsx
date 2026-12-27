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

function flowWide(id, large, width) {
  liamPublicBegin(id)
  const W = diagramWidth(width, 1060)
  const pad = 8
  const gap = 16
  const n = AZURE_FLOW_STEPS.length
  const cw = (W - 2 * pad - (n - 1) * gap) / n
  const top = 28
  const boxH = large ? 96 : 88
  let o = flab(pad, 16, 'Process flow')
  let a = ''
  AZURE_FLOW_STEPS.forEach((step, i) => {
    const x = pad + i * (cw + gap)
    o += stepCard(id, x, top + 8, cw, boxH, step)
    if (i < n - 1) a += farrow(id, `M${x + cw + 2},${top + 8 + boxH / 2} H${x + cw + gap - 3}`, AZURE_FLOW_STEPS[i + 1].type === 'outcome')
  })
  return fwrap(id, W, top + boxH + 24, a + o, FLOW_ALT, large ? 'bx-azure-flow bx-f-diagram--large' : 'bx-azure-flow')
}

function flowMedium(id, large, width) {
  liamPublicBegin(id)
  const W = diagramWidth(width, 640)
  const pad = 8
  const gap = 14
  const cw = (W - 2 * pad - 2 * gap) / 3
  const rows = [AZURE_FLOW_STEPS.slice(0, 3), AZURE_FLOW_STEPS.slice(3, 5), AZURE_FLOW_STEPS.slice(5)]
  let o = flab(pad, 16, 'Process flow')
  let a = ''
  let y = 28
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

function flowStacked(id, W, large) {
  liamPublicBegin(id)
  const pad = 10
  const iw = W - 20
  let o = flab(pad, 16, 'Process flow')
  let a = ''
  let y = 28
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

export function azureProcessFlowSvg(inst, layout, large, width) {
  layout = width ? azureLayout(width, layout) : (layout || cardLayout())
  const id = `af${inst || ''}${large ? 'L' : ''}${layout}`
  if (layout === 'wide') return flowWide(id, !!large, width)
  if (layout === 'medium') return flowMedium(id, !!large, width)
  return flowStacked(id, diagramWidth(width, 330), !!large)
}

function GraphRagAzureFigure({ large = false, inst = 'tile' }) {
  const hostRef = useRef(null)
  const [flow, setFlow] = useState('')
  const [arch, setArch] = useState('')

  useLayoutEffect(() => {
    const render = () => {
      const width = Math.round(hostRef.current?.getBoundingClientRect().width || 0)
      if (width < 40) return
      const layout = azureLayout(width)
      setFlow(azureProcessFlowSvg(inst, layout, large, width))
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
