import { useLayoutEffect, useState } from 'react'
import { cardLayout } from './cardFigures.js'

// Card F Azure GraphRAG. Sibling Liam style, DESIGN.md diagram palette.
// Locked path: private S3 -> Container Apps Jobs (chunk + one-time BGE) ->
// Neo4j on Container Apps (minReplicas 0, graph + embeddings) + Snowflake
// Cortex Search linked by node_id. Models route through API Management
// Consumption. No Azure AI Search.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).
// Large variants are used when Show more is open.

const F6 = {
  green: '#12b76a',
  border: '#e2e5eb',
  ink: '#1a1f2c',
  conn: '#98a2b3',
  schema: '#5b6472',
  accInk: '#0f7a4c',
  tint: '#e8f8ef',
  snow: '#f4f7fb',
}
const FF = 'Poppins, sans-serif'
const fesc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
const FT = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'middle'}" dominant-baseline="middle" font-family="${FF}" font-size="${Math.max(12, o.sz || 12)}" font-weight="${o.w || 400}"${o.ls ? ` letter-spacing="${o.ls}"` : ''} fill="${o.c || F6.ink}">${fesc(t)}</text>`
const flab = (x, y, t, o = {}) => FT(x, y, String(t).toUpperCase(), { sz: Math.max(12, o.sz || 12), w: 500, ls: 0.4, c: o.c || F6.schema, a: o.a || 'start' })

function fdefs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter><marker id="${id}c" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="${F6.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>`
}
const farrow = (id, d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${F6.green}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}c)"/>`
const fline = (d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${F6.green}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>`

function fnode(id, x, y, w, h, title, subs, hero, o = {}) {
  subs = subs || []
  const ts = o.ts || 13
  const ss = Math.max(12, o.ss || 12)
  const lh = o.lh || 16
  let g = `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${hero ? F6.tint : '#ffffff'}" stroke="${hero ? F6.green : F6.border}" stroke-width="${hero ? 1.5 : 1}"/></g>`
  g += `<rect x="${x + 1}" y="${y + 8}" width="4" height="${Math.max(12, h - 16)}" rx="2" fill="${F6.green}"/>`
  const lines = Array.isArray(title) ? title : [title]
  const total = lines.length + subs.length
  let cy = y + h / 2 - ((total - 1) * lh) / 2
  lines.forEach((t) => {
    g += FT(x + w / 2 + 2, cy, t, { sz: ts, w: 600 })
    cy += lh
  })
  subs.forEach((t) => {
    g += FT(x + w / 2 + 2, cy, t, { sz: ss, c: F6.schema })
    cy += lh
  })
  return `${g}</g>`
}

function fgroup(x, y, w, h, t, o = {}) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${F6.border}" stroke-width="1.15" stroke-dasharray="3.5 3.5"/>${t ? flab(x + 10, y + 16, t, { sz: o.sz }) : ''}`
}

function fwrap(id, W, H, body, alt, cls) {
  return `<svg class="bx-arch bx-arch--liam ${cls}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${fesc(alt)}" xmlns="http://www.w3.org/2000/svg">${fdefs(id)}<title>${fesc(alt)}</title>${body}</svg>`
}

const ARCH_ALT =
  'Architecture diagram in five lanes, left to right. Source: a private S3 bucket. Jobs: Azure Container Apps Jobs chunk documents and build one-time BGE embeddings. Graph: Neo4j on Azure Container Apps, minReplicas 0, holds the knowledge graph and embeddings. Search: Snowflake Cortex Search is linked by node_id. Gateway: Azure API Management Consumption routes model calls. Snowflake sits underneath as Data Infrastructure.'

const FLOW_ALT =
  'Process flow. Files land in a private S3 bucket. Container Apps Jobs chunk the documents and build one-time BGE embeddings. Neo4j on Container Apps stores the graph and embeddings. Cortex Search links the same node_id. API Management routes the model, and GraphRAG answers from those linked rows.'

export const AZURE_FLOW_STEPS = [
  { n: 1, type: 'trigger', label: ['Files land in', 'private S3'] },
  { n: 2, type: 'action', label: ['Jobs chunk', 'the documents'] },
  { n: 3, type: 'action', label: ['One-time BGE', 'embeddings'] },
  { n: 4, type: 'action', label: ['Neo4j stores graph', 'and embeddings'] },
  { n: 5, type: 'action', label: ['Cortex Search', 'links node_id'] },
  { n: 6, type: 'action', label: ['APIM routes', 'the model'] },
  { n: 7, type: 'outcome', label: ['Answer from', 'linked rows'] },
]

const ARCH_LANES = [
  { label: 'Source', nodes: [{ t: 'Private S3 bucket', s: ['source documents'], hero: true }] },
  {
    label: 'Jobs',
    nodes: [{ t: 'Container Apps Jobs', s: ['chunk documents', 'one-time BGE'], hero: true }],
  },
  {
    label: 'Graph',
    nodes: [{ t: ['Neo4j on', 'Container Apps'], s: ['minReplicas 0', 'graph and embeddings'], hero: true }],
  },
  { label: 'Search', nodes: [{ t: 'Cortex Search', s: ['linked by node_id'], hero: true }] },
  { label: 'Gateway', nodes: [{ t: ['API Management', 'Consumption'], s: ['AI gateway for models'], hero: true }] },
]

function snowBar(W, y, bh, large) {
  let o = `<rect x="10" y="${y}" width="${W - 20}" height="${bh}" rx="8" fill="${F6.snow}" stroke="${F6.border}"/>`
  o += flab(22, y + bh / 2, 'Data Infrastructure')
  o += FT(W / 2 + 48, y + bh / 2, 'Snowflake · Cortex Search', { sz: large ? 14 : 12.5, w: 600 })
  return o
}

function drawLane(id, lane, x, y, cw, gh, large) {
  let o = fgroup(x, y, cw, gh, lane.label)
  let a = ''
  const nh = large ? 78 : 70
  if (lane.nodes.length === 1) {
    o += fnode(id, x + 8, y + 32, cw - 16, Math.max(nh, 78), lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero, {
      ts: large ? 14 : 13,
    })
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

function archWide(id, large) {
  const W = 1060
  const pad = 8
  const gap = 22
  const cw = (W - 2 * pad - 4 * gap) / 5
  const top = 6
  const gh = large ? 148 : 136
  let o = ''
  let a = ''
  ARCH_LANES.forEach((lane, i) => {
    const x = pad + i * (cw + gap)
    const drawn = drawLane(id, lane, x, top, cw, gh, large)
    o += drawn.o
    a += drawn.a
    if (i < ARCH_LANES.length - 1) a += farrow(id, `M${x + cw + 2},${top + gh / 2} H${x + cw + gap - 3}`)
  })
  const by = top + gh + 14
  const bh = large ? 48 : 42
  o += snowBar(W, by, bh, large)
  return fwrap(id, W, by + bh + 8, a + o, ARCH_ALT, large ? 'bx-f-diagram bx-f-diagram--large bx-azure-arch' : 'bx-f-diagram bx-azure-arch')
}

function archMedium(id, large) {
  const W = 640
  const pad = 8
  const gap = 16
  const top = 6
  const gh = large ? 148 : 136
  const cw3 = (W - 2 * pad - 2 * gap) / 3
  let o = ''
  let a = ''
  ARCH_LANES.slice(0, 3).forEach((lane, i) => {
    const x = pad + i * (cw3 + gap)
    const drawn = drawLane(id, lane, x, top, cw3, gh, large)
    o += drawn.o
    a += drawn.a
    if (i < 2) a += farrow(id, `M${x + cw3 + 2},${top + gh / 2} H${x + cw3 + gap - 3}`)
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
  const by = row2 + gh + 14
  const bh = large ? 52 : 46
  o += snowBar(W, by, bh, large)
  return fwrap(id, W, by + bh + 8, a + o, ARCH_ALT, large ? 'bx-f-diagram bx-f-diagram--large bx-azure-arch' : 'bx-f-diagram bx-azure-arch')
}

function archStacked(id, W, large) {
  const pad = 8
  const iw = W - 16
  let o = ''
  let a = ''
  let y = 4
  ARCH_LANES.forEach((lane, i) => {
    const h = large ? 124 : 114
    const drawn = drawLane(id, lane, pad, y, iw, h, large)
    o += drawn.o
    a += drawn.a
    if (i < ARCH_LANES.length - 1) a += farrow(id, `M${W / 2},${y + h + 2} V${y + h + 16}`)
    y += h + 20
  })
  const bh = large ? 56 : 50
  o += `<rect x="${pad}" y="${y}" width="${iw}" height="${bh}" rx="8" fill="${F6.snow}" stroke="${F6.border}"/>`
  o += flab(W / 2, y + 16, 'Data Infrastructure', { a: 'middle' })
  o += FT(W / 2, y + bh - 16, 'Snowflake · Cortex Search', { sz: large ? 14 : 12.5, w: 600 })
  return fwrap(id, W, y + bh + 8, a + o, ARCH_ALT, large ? 'bx-f-diagram bx-f-diagram--large bx-azure-arch' : 'bx-f-diagram bx-azure-arch')
}

function stepCard(id, x, y, w, h, step) {
  const hero = step.type === 'outcome'
  let g = `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${hero ? F6.tint : '#ffffff'}" stroke="${hero ? F6.green : F6.border}" stroke-width="${hero ? 1.5 : 1}"/></g>`
  g += `<rect x="${x + 1}" y="${y + 8}" width="4" height="${Math.max(12, h - 16)}" rx="2" fill="${F6.green}"/>`
  g += FT(x + 12, y + 16, `${step.n} · ${step.type}`, { sz: 12, w: 600, c: F6.schema, a: 'start' })
  step.label.forEach((t, i) => {
    g += FT(x + w / 2 + 2, y + 40 + i * 16, t, { sz: 13, w: 600 })
  })
  return `${g}</g>`
}

function flowWide(id, large) {
  const W = 1060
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
    if (i < n - 1) a += farrow(id, `M${x + cw + 2},${top + 8 + boxH / 2} H${x + cw + gap - 3}`)
  })
  return fwrap(id, W, top + boxH + 24, a + o, FLOW_ALT, large ? 'bx-azure-flow bx-f-diagram--large' : 'bx-azure-flow')
}

function flowMedium(id, large) {
  const W = 640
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
      if (i < row.length - 1) a += farrow(id, `M${x + cw + 2},${y + 58} H${x + cw + gap - 3}`)
    })
    if (ri < rows.length - 1) {
      const lastX = pad + (row.length - 1) * (cw + gap) + cw / 2
      const nextX = pad + cw / 2
      a += fline(`M${lastX},${y + rowH - 8} V${y + rowH + 8}`)
      a += fline(`M${nextX},${y + rowH + 8} H${lastX}`)
      a += farrow(id, `M${nextX},${y + rowH + 8} V${y + rowH + 22}`)
    }
    y += rowH + 28
  })
  return fwrap(id, W, y, a + o, FLOW_ALT, large ? 'bx-azure-flow bx-f-diagram--large' : 'bx-azure-flow')
}

function flowStacked(id, W, large) {
  const pad = 10
  const iw = W - 20
  let o = flab(pad, 16, 'Process flow')
  let a = ''
  let y = 28
  AZURE_FLOW_STEPS.forEach((step, i) => {
    o += stepCard(id, pad, y, iw, large ? 96 : 90, step)
    y += large ? 96 : 90
    if (i < AZURE_FLOW_STEPS.length - 1) {
      a += farrow(id, `M${W / 2},${y + 2} V${y + 18}`)
      y += 22
    }
  })
  return fwrap(id, W, y + 8, a + o, FLOW_ALT, large ? 'bx-azure-flow bx-f-diagram--large' : 'bx-azure-flow')
}

export function cardFSvg(inst, layout, large) {
  layout = layout || cardLayout()
  const id = `f${inst || ''}${large ? 'L' : ''}${layout}`
  if (layout === 'wide') return archWide(id, !!large)
  if (layout === 'medium') return archMedium(id, !!large)
  return archStacked(id, 330, !!large)
}

export function azureProcessFlowSvg(inst, layout, large) {
  layout = layout || cardLayout()
  const id = `af${inst || ''}${large ? 'L' : ''}${layout}`
  if (layout === 'wide') return flowWide(id, !!large)
  if (layout === 'medium') return flowMedium(id, !!large)
  return flowStacked(id, 330, !!large)
}

function GraphRagAzureFigure({ large = false, inst = 'tile' }) {
  const [flow, setFlow] = useState('')
  const [arch, setArch] = useState('')

  useLayoutEffect(() => {
    const render = () => {
      const layout = cardLayout()
      setFlow(azureProcessFlowSvg(inst, layout, large))
      setArch(cardFSvg(inst, layout, large))
    }
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(render)
    else render()
    window.addEventListener('resize', render)
    return () => window.removeEventListener('resize', render)
  }, [inst, large])

  if (!arch) return null
  return (
    <div className="bx-svg-wrap">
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
        <figcaption>Architecture</figcaption>
        <p className="bx-azure-desc">{ARCH_ALT}</p>
      </figure>
    </div>
  )
}

export default function GraphRagAzureDiagram({ large = false }) {
  return (
    <div className="bx-fig" data-diagram-slot="card-f">
      <div hidden={large}>
        <GraphRagAzureFigure large={false} inst="tile" />
      </div>
      <div hidden={!large}>
        <GraphRagAzureFigure large inst="open" />
      </div>
    </div>
  )
}
