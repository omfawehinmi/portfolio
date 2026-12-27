// Household path that Azure GraphRAG connects into. Sibling Liam style.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).
import { ONTOLOGY_COUNTS } from '../../data/ontologyLive.js'

const L = { green: '#12b76a', border: '#e2e5eb', ink: '#1a1f2c', schema: '#5b6472', accInk: '#0f7a4c', tint: '#e8f8ef' }
const F = 'Poppins, sans-serif'
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
const T = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'middle'}" dominant-baseline="middle" font-family="${F}" font-size="${o.sz || 12}" font-weight="${o.w || 400}"${o.ls ? ` letter-spacing="${o.ls}"` : ''} fill="${o.c || L.ink}">${esc(t)}</text>`
const lab = (x, y, t) => T(x, y, String(t).toUpperCase(), { sz: 11, w: 500, ls: 0.55, c: L.accInk, a: 'start' })
function defs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter><marker id="${id}c" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="${L.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>`
}
const arrow = (id, d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${L.green}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}c)"/>`
function node(id, x, y, w, h, title, subs, hero) {
  subs = subs || []
  let g = `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${hero ? L.tint : '#ffffff'}" stroke="${hero ? L.green : L.border}" stroke-width="${hero ? 1.5 : 1}"/></g>`
  const lines = Array.isArray(title) ? title : [title]
  const total = lines.length + subs.length
  let cy = y + h / 2 - (total - 1) * 8.5
  lines.forEach((t) => {
    g += T(x + w / 2, cy, t, { sz: 13, w: 600 })
    cy += 17
  })
  subs.forEach((t) => {
    g += T(x + w / 2, cy, t, { sz: 11.5, c: L.schema })
    cy += 17
  })
  return `${g}</g>`
}
function group(x, y, w, h, t) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${L.border}" stroke-width="1.15" stroke-dasharray="3.5 3.5"/>${lab(x + 10, y + 15, t)}`
}
function wrap(id, W, H, body, alt) {
  return `<svg class="bx-arch bx-arch--liam bx-azure-walk" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${esc(alt)}" xmlns="http://www.w3.org/2000/svg">${defs(id)}<title>${esc(alt)}</title>${body}</svg>`
}

const ALT =
  'Walkthrough diagram: household data lands in Snowflake, OpenMetadata catalogs the connections, the ontology holds 30 classes and 23 predicates, Neo4j stores the graph, GraphRAG answers from that graph, and Azure GraphRAG maps identity, gateway, and models around the same GraphRAG path.'

function wide(id) {
  const W = 1060
  const pad = 8
  const gap = 16
  const cw = (W - 2 * pad - 2 * gap) / 3
  const top = 6
  const gh = 190
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap)]
  let o = ''
  let a = ''
  o += group(xs[0], top, cw, gh, 'Warehouse and catalog')
  o += node(id, xs[0] + 10, top + 28, cw - 20, 72, 'Snowflake', ['six production databases'], true)
  a += arrow(id, `M${xs[0] + cw / 2},${top + 100} V${top + 110}`)
  o += node(id, xs[0] + 10, top + 110, cw - 20, 72, 'OpenMetadata', ['catalog connections'], true)
  o += group(xs[1], top, cw, gh, 'Ontology and graph')
  o += node(id, xs[1] + 10, top + 28, cw - 20, 72, 'Ontology', [`${ONTOLOGY_COUNTS.classes} classes`, `${ONTOLOGY_COUNTS.predicates} predicates`], true)
  a += arrow(id, `M${xs[1] + cw / 2},${top + 100} V${top + 110}`)
  o += node(id, xs[1] + 10, top + 110, cw - 20, 72, 'Local Neo4j', ['property graph'], false)
  o += group(xs[2], top, cw, gh, 'GraphRAG on Azure')
  o += node(id, xs[2] + 10, top + 28, cw - 20, 72, 'GraphRAG', ['kg-api answers'], true)
  a += arrow(id, `M${xs[2] + cw / 2},${top + 100} V${top + 110}`)
  o += node(id, xs[2] + 10, top + 110, cw - 20, 72, 'Azure GraphRAG', ['identity, gateway, models'], true)
  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 3},${my} H${xs[1] - 4}`)
  a += arrow(id, `M${xs[1] + cw + 3},${my} H${xs[2] - 4}`)
  return wrap(id, W, top + gh + 6, a + o, ALT)
}

function stacked(id, W) {
  const pad = 8
  const iw = W - 16
  const rows = [
    { label: 'Warehouse and catalog', t: 'Snowflake', s: 'six production databases', t2: 'OpenMetadata', s2: 'catalog connections' },
    { label: 'Ontology and graph', t: 'Ontology', s: `${ONTOLOGY_COUNTS.classes} classes, ${ONTOLOGY_COUNTS.predicates} predicates`, t2: 'Local Neo4j', s2: 'property graph' },
    { label: 'GraphRAG on Azure', t: 'GraphRAG', s: 'kg-api answers', t2: 'Azure GraphRAG', s2: 'identity, gateway, models' },
  ]
  let o = ''
  let a = ''
  let y = 4
  rows.forEach((row, i) => {
    o += group(pad, y, iw, 148, row.label)
    o += node(id, pad + 10, y + 26, iw - 20, 50, row.t, [row.s], true)
    a += arrow(id, `M${W / 2},${y + 76} V${y + 86}`)
    o += node(id, pad + 10, y + 88, iw - 20, 50, row.t2, [row.s2], i === 2)
    if (i < rows.length - 1) a += arrow(id, `M${W / 2},${y + 150} V${y + 162}`)
    y += 166
  })
  return wrap(id, W, y, a + o, ALT)
}

export function azureHouseholdWalkSvg(inst, layout) {
  const id = `ah${inst || ''}`
  if (layout === 'wide') return wide(id)
  return stacked(id, layout === 'medium' ? 520 : 330)
}
