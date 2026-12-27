// Azure GraphRAG architecture and process flow.
// Visual language matches the household data architecture card (Liam):
// white nodes, gray borders, dashed groups, green arrows.
// Process-flow structure follows the pipeline spec: trigger, decision,
// action, outcome, diamond decisions, and side paths.
// Layouts: horizontal at 1024+, 3+2 at 768-1023, stacked below 768.
// Text is at least 12px. Green is used for lines and bars only.

import { ONTOLOGY_COUNTS } from '../../data/ontologyLive.js'

const L = {
  green: '#12b76a',
  border: '#e2e5eb',
  ink: '#1a1f2c',
  schema: '#5b6472',
  tint: '#e8f8ef',
}
const F = 'Poppins, sans-serif'
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
const T = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'middle'}" dominant-baseline="middle" font-family="${F}" font-size="${Math.max(12, o.sz || 12)}" font-weight="${o.w || 400}"${o.ls ? ` letter-spacing="${o.ls}"` : ''} fill="${o.c || L.ink}">${esc(t)}</text>`
const lab = (x, y, t, o = {}) => T(x, y, String(t).toUpperCase(), { sz: 12, w: 500, ls: 0.4, c: L.schema, a: o.a || 'start' })

function wrapText(text, maxW, size = 12, weight = 400) {
  const words = String(text).split(/\s+/).filter(Boolean)
  const limit = Math.max(4, Math.floor(maxW / (size * (weight >= 600 ? 0.58 : 0.52))))
  const lines = []
  let cur = ''
  words.forEach((word) => {
    const next = cur ? `${cur} ${word}` : word
    if (next.length > limit && cur) {
      lines.push(cur)
      cur = word
    } else cur = next
  })
  if (cur) lines.push(cur)
  return lines.length ? lines : ['']
}

function wrapLines(items, maxW, size, weight) {
  return (Array.isArray(items) ? items : [items]).flatMap((item) => wrapText(item, maxW, size, weight))
}

function defs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter><marker id="${id}c" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="${L.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>`
}
const arrow = (id, d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${L.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}c)"/>`
const line = (d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${L.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>`

function bar(x, y, h) {
  return `<rect x="${x + 1}" y="${y + 8}" width="4" height="${Math.max(12, h - 16)}" rx="2" fill="${L.green}"/>`
}

function node(id, x, y, w, h, title, subs, hero) {
  subs = subs || []
  const lines = wrapLines(title, w - 22, 13, 600)
  const subLines = wrapLines(subs, w - 22, 12, 400)
  let g = `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${hero ? L.tint : '#ffffff'}" stroke="${hero ? L.green : L.border}" stroke-width="${hero ? 1.5 : 1}"/></g>`
  g += bar(x, y, h)
  const total = lines.length + subLines.length
  let cy = y + h / 2 - ((total - 1) * 16) / 2
  lines.forEach((t) => {
    g += T(x + w / 2 + 2, cy, t, { sz: 13, w: 600 })
    cy += 16
  })
  subLines.forEach((t) => {
    g += T(x + w / 2 + 2, cy, t, { sz: 12, c: L.schema })
    cy += 16
  })
  return `${g}</g>`
}

function group(x, y, w, h, t) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${L.border}" stroke-width="1.15" stroke-dasharray="3.5 3.5"/>${t ? lab(x + 10, y + 16, t) : ''}`
}

function wrap(id, W, H, body, alt, cls) {
  return `<svg class="bx-arch bx-arch--liam ${cls}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${esc(alt)}" xmlns="http://www.w3.org/2000/svg">${defs(id)}<title>${esc(alt)}</title>${body}</svg>`
}

export function azureCardLayout(width = typeof window !== 'undefined' ? window.innerWidth : 1440) {
  if (width >= 1024) return 'wide'
  if (width >= 768) return 'medium'
  return 'narrow'
}

const ARCH_ALT =
  'Architecture diagram: Snowflake holds six production databases, OpenMetadata catalogs those connections, the ontology holds 30 classes and 23 predicates in local Neo4j, GraphRAG answers from that graph, and the Azure reference path maps identity, gateway, and models around the same GraphRAG path.'

const ARCH_LANES = [
  { label: 'Warehouse', nodes: [{ t: 'Snowflake', s: ['six production databases'], hero: true }] },
  { label: 'Catalog', nodes: [{ t: 'OpenMetadata', s: ['catalog connections'], hero: true }] },
  {
    label: 'Graph',
    nodes: [
      { t: 'Ontology', s: [`${ONTOLOGY_COUNTS.classes} classes`, `${ONTOLOGY_COUNTS.predicates} predicates`], hero: true },
      { t: 'Local Neo4j', s: ['property graph'], hero: false },
    ],
  },
  { label: 'GraphRAG', nodes: [{ t: 'GraphRAG', s: ['kg-api answers'], hero: true }] },
  { label: 'Azure path', nodes: [{ t: 'Azure GraphRAG', s: ['identity, gateway, models'], hero: true }] },
]

function archWide(id, width) {
  const W = Math.max(320, Math.round(width || 1060))
  const pad = 8
  const gap = 28
  const cw = (W - 2 * pad - 4 * gap) / 5
  const top = 6
  const gh = 228
  let o = ''
  let a = ''
  ARCH_LANES.forEach((lane, i) => {
    const x = pad + i * (cw + gap)
    o += group(x, top, cw, gh, lane.label)
    if (lane.nodes.length === 1) {
      o += node(id, x + 8, top + 36, cw - 16, 100, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero)
    } else {
      o += node(id, x + 8, top + 32, cw - 16, 80, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero)
      a += arrow(id, `M${x + cw / 2},${top + 114} V${top + 124}`)
      o += node(id, x + 8, top + 126, cw - 16, 72, lane.nodes[1].t, lane.nodes[1].s, lane.nodes[1].hero)
    }
    if (i < ARCH_LANES.length - 1) {
      a += arrow(id, `M${x + cw + 3},${top + gh / 2} H${x + cw + gap - 4}`)
    }
  })
  return wrap(id, W, top + gh + 8, a + o, ARCH_ALT, 'bx-azure-arch')
}

function archMedium(id, width) {
  const W = Math.max(320, Math.round(width || 720))
  const pad = 8
  const gap = 24
  const top = 6
  const gh = 206
  const row2 = top + gh + 36
  let o = ''
  let a = ''
  const drawLane = (lane, x, y, cw) => {
    o += group(x, y, cw, gh, lane.label)
    if (lane.nodes.length === 1) {
      o += node(id, x + 8, y + 32, cw - 16, 88, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero)
    } else {
      o += node(id, x + 8, y + 30, cw - 16, 70, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero)
      a += arrow(id, `M${x + cw / 2},${y + 102} V${y + 112}`)
      o += node(id, x + 8, y + 114, cw - 16, 72, lane.nodes[1].t, lane.nodes[1].s, lane.nodes[1].hero)
    }
  }
  const cw3 = (W - 2 * pad - 2 * gap) / 3
  ARCH_LANES.slice(0, 3).forEach((lane, i) => {
    const x = pad + i * (cw3 + gap)
    drawLane(lane, x, top, cw3)
    if (i < 2) a += arrow(id, `M${x + cw3 + 3},${top + gh / 2} H${x + cw3 + gap - 4}`)
  })
  const cw2 = (W - 2 * pad - gap) / 2
  const x3 = pad + 2 * (cw3 + gap) + cw3 / 2
  a += line(`M${x3},${top + gh + 2} V${top + gh + 16}`)
  a += line(`M${pad + cw2 / 2},${top + gh + 16} H${x3}`)
  a += arrow(id, `M${pad + cw2 / 2},${top + gh + 16} V${row2 - 4}`)
  ARCH_LANES.slice(3).forEach((lane, i) => {
    const x = pad + i * (cw2 + gap)
    drawLane(lane, x, row2, cw2)
    if (i === 0) a += arrow(id, `M${x + cw2 + 3},${row2 + gh / 2} H${x + cw2 + gap - 4}`)
  })
  return wrap(id, W, row2 + gh + 8, a + o, ARCH_ALT, 'bx-azure-arch')
}

function archStacked(id, W) {
  const pad = 8
  const iw = W - 16
  let o = ''
  let a = ''
  let y = 4
  ARCH_LANES.forEach((lane, i) => {
    const h = lane.nodes.length === 1 ? 128 : 196
    o += group(pad, y, iw, h, lane.label)
    if (lane.nodes.length === 1) {
      o += node(id, pad + 10, y + 30, iw - 20, 84, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero)
    } else {
      o += node(id, pad + 10, y + 30, iw - 20, 72, lane.nodes[0].t, lane.nodes[0].s, lane.nodes[0].hero)
      a += arrow(id, `M${W / 2},${y + 104} V${y + 114}`)
      o += node(id, pad + 10, y + 116, iw - 20, 68, lane.nodes[1].t, lane.nodes[1].s, lane.nodes[1].hero)
    }
    if (i < ARCH_LANES.length - 1) a += arrow(id, `M${W / 2},${y + h + 2} V${y + h + 16}`)
    y += h + 20
  })
  return wrap(id, W, y, a + o, ARCH_ALT, 'bx-azure-arch')
}

export function azureArchitectureSvg(inst, layout, width) {
  const id = `aa${inst || ''}${layout || ''}`
  if (layout === 'wide') return archWide(id, width)
  if (layout === 'medium') return archMedium(id, width)
  return archStacked(id, Math.max(300, Math.round(width || 330)))
}

const FLOW_ALT =
  'Process flow. A question is submitted. If the query is not read-only or uses an unapproved label, it stops. GraphRAG retrieves a one-hop subgraph and templated Cypher returns the rows. If the selected model is not set up, the run stops with an error and does not switch models. Otherwise the model answers only from those rows, and the outcome is the answer with the four-step retrieval trace.'

export const AZURE_FLOW_STEPS = [
  { n: 1, type: 'trigger', label: ['Question', 'submitted'] },
  { n: 2, type: 'decision', label: ['Read-only', 'query?'], branch: { tag: 'No', text: ['Stop: write or', 'unapproved label'] } },
  { n: 3, type: 'action', label: ['Retrieve one-hop', 'subgraph'] },
  { n: 4, type: 'action', label: ['Templated Cypher', 'returns rows'] },
  { n: 5, type: 'decision', label: ['Model', 'set up?'], branch: { tag: 'No', text: ['Stop with an error,', 'no silent switch'] } },
  { n: 6, type: 'action', label: ['Answer only from', 'those rows'] },
  { n: 7, type: 'outcome', label: ['Answer and', 'four-step trace'] },
]

function stepCard(id, x, y, w, h, step) {
  const lines = wrapLines(step.label, w - 22, 13, 600)
  const hero = step.type === 'outcome'
  let g = `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${hero ? L.tint : '#ffffff'}" stroke="${hero ? L.green : L.border}" stroke-width="${hero ? 1.5 : 1}"/></g>`
  g += bar(x, y, h)
  g += T(x + 12, y + 16, `${step.n} · ${step.type}`, { sz: 12, w: 600, c: L.schema, a: 'start' })
  lines.forEach((t, i) => {
    g += T(x + w / 2 + 2, y + 40 + i * 16, t, { sz: 13, w: 600 })
  })
  return `${g}</g>`
}

function diamond(x, y, w, h, step) {
  const cx = x + w / 2
  const cy = y + h / 2
  const pts = `${cx},${y} ${x + w},${cy} ${cx},${y + h} ${x},${cy}`
  let g = `<g class="nd"><polygon points="${pts}" fill="#ffffff" stroke="${L.green}" stroke-width="1.6"/>`
  g += T(cx, cy - 18, String(step.n), { sz: 12, w: 600, c: L.schema })
  const lines = wrapLines(step.label, Math.max(48, w * 0.62), 12, 600)
  lines.forEach((t, i) => {
    g += T(cx, cy + 2 + i * 15, t, { sz: 12, w: 600 })
  })
  return `${g}</g>`
}

function sideCard(id, x, y, w, h, text) {
  const lines = wrapLines(text, w - 22, 12, 600)
  let g = `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="#ffffff" stroke="${L.border}"/></g>`
  g += bar(x, y, h)
  g += T(x + 12, y + 16, 'Side path', { sz: 12, w: 600, c: L.schema, a: 'start' })
  lines.forEach((t, i) => {
    g += T(x + w / 2 + 2, y + 38 + i * 15, t, { sz: 12, w: 600 })
  })
  return `${g}</g>`
}

function flowWide(id, width) {
  const W = Math.max(320, Math.round(width || 1060))
  const pad = 8
  const gap = W < 980 ? 14 : 22
  const n = AZURE_FLOW_STEPS.length
  const cw = (W - 2 * pad - (n - 1) * gap) / n
  const top = 28
  const tight = cw < 132
  const boxH = tight ? 112 : 88
  const diaH = tight ? 128 : 118
  const sideY = tight ? 214 : 196
  const sideH = tight ? 96 : 72
  let o = lab(pad, 16, 'Process flow')
  let a = ''
  AZURE_FLOW_STEPS.forEach((step, i) => {
    const x = pad + i * (cw + gap)
    if (step.type === 'decision') {
      o += diamond(x + 2, top - 8, cw - 4, diaH, step)
      a += arrow(id, `M${x + cw / 2},${top - 8 + diaH} V${sideY - 4}`)
      a += T(x + cw / 2 + 10, top - 8 + diaH + 16, step.branch.tag, { sz: 12, a: 'start', c: L.ink })
      o += sideCard(id, x, sideY, cw, sideH, step.branch.text)
    } else {
      o += stepCard(id, x, top + 8, cw, boxH, step)
    }
    if (i < n - 1) {
      const y = top + 8 + boxH / 2
      a += arrow(id, `M${x + cw + 2},${y} H${x + cw + gap - 3}`)
    }
  })
  return wrap(id, W, sideY + sideH + 12, a + o, FLOW_ALT, 'bx-azure-flow')
}

function flowMedium(id, width) {
  const W = Math.max(320, Math.round(width || 720))
  const pad = 8
  const gap = 16
  const cw = (W - 2 * pad - 2 * gap) / 3
  const rows = [AZURE_FLOW_STEPS.slice(0, 3), AZURE_FLOW_STEPS.slice(3, 5), AZURE_FLOW_STEPS.slice(5)]
  let o = lab(pad, 16, 'Process flow')
  let a = ''
  let y = 28
  rows.forEach((row, ri) => {
    const rowH = row.some((s) => s.type === 'decision') ? 248 : 108
    row.forEach((step, i) => {
      const x = pad + i * (cw + gap)
      if (step.type === 'decision') {
        o += diamond(x, y, cw, 118, step)
        a += arrow(id, `M${x + cw / 2},${y + 118} V${y + 142}`)
        a += T(x + cw / 2 + 10, y + 132, step.branch.tag, { sz: 12, a: 'start' })
        o += sideCard(id, x, y + 146, cw, 78, step.branch.text)
      } else {
        o += stepCard(id, x, y + 16, cw, 88, step)
      }
      if (i < row.length - 1) {
        a += arrow(id, `M${x + cw + 2},${y + 60} H${x + cw + gap - 3}`)
      }
    })
    if (ri < rows.length - 1) {
      const lastX = pad + (row.length - 1) * (cw + gap) + cw / 2
      const nextX = pad + cw / 2
      a += line(`M${lastX},${y + rowH - 8} V${y + rowH + 8}`)
      a += line(`M${nextX},${y + rowH + 8} H${lastX}`)
      a += arrow(id, `M${nextX},${y + rowH + 8} V${y + rowH + 22}`)
    }
    y += rowH + 28
  })
  return wrap(id, W, y, a + o, FLOW_ALT, 'bx-azure-flow')
}

function flowStacked(id, W) {
  const pad = 10
  const iw = W - 20
  const diaW = Math.max(220, iw - 24)
  const diaX = (W - diaW) / 2
  let o = lab(pad, 16, 'Process flow')
  let a = ''
  let y = 28
  AZURE_FLOW_STEPS.forEach((step, i) => {
    if (step.type === 'decision') {
      o += diamond(diaX, y, diaW, 124, step)
      a += arrow(id, `M${diaX},${y + 62} H${pad + 8} V${y + 148}`)
      a += T(pad + 14, y + 136, step.branch.tag, { sz: 12, a: 'start' })
      o += sideCard(id, pad + 18, y + 152, iw - 18, 78, step.branch.text)
      y += 242
    } else {
      o += stepCard(id, pad, y, iw, 92, step)
      y += 92
    }
    if (i < AZURE_FLOW_STEPS.length - 1) {
      a += arrow(id, `M${W / 2},${y + 2} V${y + 18}`)
      y += 22
    }
  })
  return wrap(id, W, y + 8, a + o, FLOW_ALT, 'bx-azure-flow')
}

export function azureProcessFlowSvg(inst, layout, width) {
  const id = `af${inst || ''}${layout || ''}`
  if (layout === 'wide') return flowWide(id, width)
  if (layout === 'medium') return flowMedium(id, width)
  return flowStacked(id, Math.max(300, Math.round(width || 330)))
}

export { FLOW_ALT, ARCH_ALT }
