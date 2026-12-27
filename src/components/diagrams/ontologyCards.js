// Card A, Card B, and Card F figures. Sibling "Liam" style.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).
import { ONTOLOGY_CLASSES, ONTOLOGY_CLUSTERS, ONTOLOGY_COUNTS, ONTOLOGY_PREDICATES } from '../../data/ontologyLive.js'

const L = { green: '#12b76a', border: '#e2e5eb', ink: '#1a1f2c', conn: '#98a2b3', schema: '#5b6472', accInk: '#0f7a4c', tint: '#e8f8ef' }
const F = 'Poppins, sans-serif'
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
const T = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'middle'}" dominant-baseline="middle" font-family="${F}" font-size="${o.sz || 12}" font-weight="${o.w || 400}"${o.ls ? ` letter-spacing="${o.ls}"` : ''} fill="${o.c || L.ink}">${esc(t)}</text>`
const lab = (x, y, t) => T(x, y, String(t).toUpperCase(), { sz: 12, w: 500, ls: 0.55, c: L.accInk, a: 'start' })
function defs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter><marker id="${id}c" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="${L.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>`
}
const arrow = (id, d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${L.green}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}c)"/>`
function node(id, x, y, w, h, title, subs, hero) {
  subs = subs || []
  let g = `<g class="nd" tabindex="0" role="button"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="#ffffff" stroke="${hero ? L.green : L.border}" stroke-width="${hero ? 1.5 : 1}"/></g>`
  g += `<path d="M${x + 1},${y + 24} V${y + 9} Q${x + 1},${y + 1} ${x + 9},${y + 1} H${x + w - 9} Q${x + w - 1},${y + 1} ${x + w - 1},${y + 9} V${y + 24} Z" fill="#f3f5f8"/>`
  const lines = Array.isArray(title) ? title : [title]
  const total = lines.length + subs.length
  let cy = y + 24 + (h - 24) / 2 - ((total - 1) * 16) / 2
  lines.forEach((t) => {
    g += T(x + w / 2, cy, t, { sz: 13, w: 600 })
    cy += 16
  })
  subs.forEach((t) => {
    g += T(x + w / 2, cy, t, { sz: 12, c: L.schema })
    cy += 16
  })
  return `${g}</g>`
}
function group(x, y, w, h, t) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${L.border}" stroke-width="1.15" stroke-dasharray="3.5 3.5"/>${lab(x + 10, y + 15, t)}`
}
function wrap(id, W, H, body, alt, cls) {
  return `<svg class="bx-arch bx-arch--liam ${cls}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="group" aria-label="${esc(alt)}" xmlns="http://www.w3.org/2000/svg">${defs(id)}<title>${esc(alt)}</title>${body}</svg>`
}

function cardCopy() {
  return {
    domains: ['Synthetic catalog', 'domains'],
    aAlt:
      'Diagram: the example ontology seeds the business glossary terms; the glossary is organized across the synthetic catalog; AI agents read the glossary through governed read only MCP access.',
    aOntology: 'Example ontology',
    aOntologySub: ['classes and predicates'],
    aDomainTitle: 'Catalog domains',
    bAlt:
      'Diagram: the example ontology node and edge views sync into a Neo4j property graph that runs locally, where classes become nodes and predicates become edges; agents follow those edges across several hops for multi-hop questions, and the graph is meant to ground GraphRAG retrieval.',
    bNodeSub: ['classes of business terms'],
    bEdgeSub: ['predicates relate terms'],
    bNote: 'Across the synthetic catalog',
    bNodeStack: ['classes'],
    bEdgeStack: ['predicates'],
    bTables: ['synthetic catalog'],
  }
}

function stacked(id, W, groups, alt, cls) {
  const pad = 8
  const iw = W - 2 * pad
  let o = ''
  let a = ''
  let y = 4
  groups.forEach((g, gi) => {
    const rows = g.rows
    let gh = 28
    rows.forEach((r) => {
      gh += r.h + 10
    })
    gh += 2
    o += group(pad, y, iw, gh, g.label)
    let ry = y + 28
    rows.forEach((r) => {
      const n = r.nodes.length
      const gap = r.arrow ? 26 : 10
      const nw = (iw - 24 - gap * (n - 1)) / n
      r.nodes.forEach((nd, k) => {
        const x = pad + 12 + k * (nw + gap)
        o += node(id, x, ry, nw, r.h, nd.t, nd.s, nd.hero)
        if (r.arrow && k < n - 1) a += arrow(id, `M${x + nw + 3},${ry + r.h / 2} H${x + nw + gap - 4}`)
      })
      ry += r.h + 10
    })
    if (gi < groups.length - 1) a += arrow(id, `M${W / 2},${y + gh + 2} V${y + gh + 21}`)
    y += gh + (gi < groups.length - 1 ? 24 : 4)
  })
  return wrap(id, W, y, a + o, alt, cls)
}

function aHonestWide(id, copy) {
  const W = 1060
  const pad = 10
  const gap = 44
  const cw = (W - 2 * pad - 2 * gap) / 3
  const top = 6
  const gh = 184
  const H = top + gh + 6
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap)]
  let o = ''
  let a = ''
  o += group(xs[0], top, cw, gh, 'Business glossary')
  o += node(id, xs[0] + 12, top + 30, cw - 24, 54, copy.aOntology, copy.aOntologySub, false)
  a += arrow(id, `M${xs[0] + cw / 2},${top + 84} V${top + 98}`)
  o += node(id, xs[0] + 12, top + 100, cw - 24, 54, 'Business glossary terms', ['one term per class and predicate'], true)
  o += group(xs[1], top, cw, gh, 'Business domains')
  o += node(id, xs[1] + 12, top + 30, cw - 24, 72, copy.aDomainTitle, copy.domains, true)
  o += T(xs[1] + cw / 2, top + 130, 'Domains group related terms', { sz: 11.5, c: L.schema })
  o += T(xs[1] + cw / 2, top + 150, 'by business area', { sz: 11.5, c: L.schema })
  o += group(xs[2], top, cw, gh, 'AI agents')
  o += node(id, xs[2] + 12, top + 30, cw - 24, 54, 'Governed MCP access', ['read only, writes denied'], true)
  a += arrow(id, `M${xs[2] + cw / 2},${top + 84} V${top + 98}`)
  o += node(id, xs[2] + 12, top + 100, cw - 24, 54, 'AI agents', ['look up terms and definitions'], false)
  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 4},${my} H${xs[1] - 6}`)
  a += arrow(id, `M${xs[1] + cw + 4},${my} H${xs[2] - 6}`)
  return wrap(id, W, H, a + o, copy.aAlt, 'bx-om-diagram')
}

function aHonestStacked(id, W, copy) {
  return stacked(
    id,
    W,
    [
      {
        label: 'Business glossary',
        rows: [
          {
            h: 58,
            arrow: true,
            nodes: [
              { t: copy.aOntology.split(' '), s: copy.aOntologySub },
              { t: ['Glossary', 'terms'], s: ['from the', 'ontology'], hero: true },
            ],
          },
        ],
      },
      { label: 'Business domains', rows: [{ h: 76, nodes: [{ t: copy.aDomainTitle, s: copy.domains, hero: true }] }] },
      {
        label: 'AI agents',
        rows: [{ h: 58, arrow: true, nodes: [{ t: ['Governed', 'MCP'], s: ['read only'], hero: true }, { t: 'AI agents', s: ['look up', 'terms'] }] }],
      },
    ],
    copy.aAlt,
    'bx-om-diagram',
  )
}

export function cardASvg(inst, layout) {
  const copy = cardCopy()
  const id = `as${inst || ''}`
  return layout === 'wide' ? aHonestWide(id, copy) : aHonestStacked(id, layout === 'medium' ? 520 : 330, copy)
}

const OM_WALK_ALT =
  'Walkthrough diagram: household source feeds land in Snowflake, OpenMetadata catalogs each connection, the business glossary names every ontology class and predicate, and agents look terms up through governed read only access.'

const OM_WALK_STEPS = [
  { t: 'Source feeds land', s: 'warehouse tables fill' },
  { t: 'Catalog connections', s: 'one card per service', hero: true },
  { t: 'Glossary names terms', s: `${ONTOLOGY_COUNTS.classes} classes, ${ONTOLOGY_COUNTS.predicates} predicates` },
  { t: 'Agents read only', s: 'writes denied' },
]

export function cardOmWalkSvg(inst, layout, width) {
  const id = `omw${inst || ''}`
  if (layout === 'wide') {
    const W = Math.max(280, Math.round(width || 1060))
    const pad = 8
    const gap = 16
    const cw = (W - 2 * pad - 3 * gap) / 4
    const top = 6
    const gh = 142
    let o = ''
    let a = ''
    OM_WALK_STEPS.forEach((step, i) => {
      const x = pad + i * (cw + gap)
      o += group(x, top, cw, gh, `Step ${i + 1}`)
      o += node(id, x + 10, top + 30, cw - 20, 96, step.t, [step.s], !!step.hero)
      if (i < OM_WALK_STEPS.length - 1) a += arrow(id, `M${x + cw + 3},${top + gh / 2} H${x + cw + gap - 4}`)
    })
    return wrap(id, W, top + gh + 6, a + o, OM_WALK_ALT, 'bx-om-diagram')
  }
  const W = Math.max(280, Math.round(width || (layout === 'medium' ? 520 : 330)))
  const pad = 8
  const iw = W - 16
  let o = ''
  let a = ''
  let y = 4
  OM_WALK_STEPS.forEach((step, i) => {
    o += group(pad, y, iw, 118, `Step ${i + 1}`)
    o += node(id, pad + 10, y + 22, iw - 20, 84, step.t, [step.s], !!step.hero)
    if (i < OM_WALK_STEPS.length - 1) a += arrow(id, `M${W / 2},${y + 120} V${y + 132}`)
    y += 136
  })
  return wrap(id, W, y, a + o, OM_WALK_ALT, 'bx-om-diagram')
}

const KG_ALT = `Diagram: the household ontology of ${ONTOLOGY_COUNTS.classes} classes and ${ONTOLOGY_COUNTS.predicates} predicates moves from Snowflake ontology tables into a local Neo4j graph, then into GraphRAG. The node graph draws every class as a node and every predicate as a green edge, grouped by Ledger, Moonshots, Workforce, Health, Control, and Audit.`

const HERO_CLASSES = new Set(['LedgerAccount', 'MoonshotVideo', 'DeskAgent', 'HealthPatient', 'ControlTestResult'])

const CLUSTER_LAYOUT = {
  wide: {
    ledger: [
      ['LedgerInstitution', 'LedgerAccount', 'LedgerTransaction', 'LedgerCategory'],
      ['LedgerLoan', 'RecurringStream', 'LedgerMerchant', 'LedgerHolding'],
      ['LedgerEntity', 'LedgerDocument', 'LedgerObligation', 'LedgerEmail'],
    ],
    moonshots: [
      ['MoonshotChannel', 'MoonshotVideo'],
      ['TranscriptSegment', 'VideoTopic'],
      ['TranscriptEmbedding', 'VideoEmbedding'],
    ],
    workforce: [
      ['DeskAgent', 'DeskMessage'],
      ['DeskChatMessage', 'ChatgptConversation'],
      ['ChatgptMessage'],
    ],
    health: [
      ['HealthPatient', 'HealthEncounter'],
      ['HealthCondition', 'HealthObservation'],
      ['HealthCoverage'],
    ],
    control: [['ControlTestResult']],
    audit: [['AuditPipelineEvent']],
  },
  compact: {
    ledger: [
      ['LedgerAccount', 'LedgerInstitution'],
      ['LedgerTransaction', 'LedgerCategory'],
      ['LedgerMerchant', 'RecurringStream'],
      ['LedgerHolding', 'LedgerLoan'],
      ['LedgerEntity', 'LedgerDocument'],
      ['LedgerObligation', 'LedgerEmail'],
    ],
    moonshots: [
      ['MoonshotChannel', 'MoonshotVideo'],
      ['TranscriptSegment', 'VideoTopic'],
      ['TranscriptEmbedding', 'VideoEmbedding'],
    ],
    workforce: [
      ['DeskAgent', 'DeskMessage'],
      ['DeskChatMessage', 'ChatgptConversation'],
      ['ChatgptMessage'],
    ],
    health: [
      ['HealthPatient', 'HealthEncounter'],
      ['HealthCondition', 'HealthObservation'],
      ['HealthCoverage'],
    ],
    control: [['ControlTestResult']],
    audit: [['AuditPipelineEvent']],
  },
}

function classById(id) {
  return ONTOLOGY_CLASSES.find((item) => item.id === id)
}

function placeGrid(rows, x, y, cw, nodeH, gapX, gapY) {
  const positions = {}
  const nodes = []
  rows.forEach((row, ri) => {
    const cols = row.length
    const nodeW = (cw - 24 - gapX * (cols - 1)) / cols
    const unique = [...new Set(row)]
    const span = unique.length === 1 && row.length > 1
    unique.forEach((id, ci) => {
      const item = classById(id)
      const w = span ? cw - 24 : nodeW
      const nx = span ? x + 12 : x + 12 + ci * (nodeW + gapX)
      const ny = y + 30 + ri * (nodeH + gapY)
      positions[id] = { x: nx + w / 2, y: ny + nodeH / 2, w, h: nodeH, nx, ny, label: item.label, hero: HERO_CLASSES.has(id) }
      nodes.push(id)
    })
  })
  return { positions, nodes, rows: rows.length }
}

function blockedCol(a, b, nodes) {
  const top = Math.min(a.y, b.y)
  const bot = Math.max(a.y, b.y)
  return nodes.some((n) => n !== a && n !== b && Math.abs(n.x - a.x) < 8 && n.y > top + 4 && n.y < bot - 4)
}

function routeEdge(id, a, b, nodes) {
  const sameRow = Math.abs(a.y - b.y) < 6
  const sameCol = Math.abs(a.x - b.x) < 6
  if (sameRow) {
    const dir = b.x >= a.x ? 1 : -1
    return arrow(id, `M${a.x + dir * (a.w / 2 + 1)},${a.y} H${b.x - dir * (b.w / 2 + 2)}`)
  }
  if (sameCol && !blockedCol(a, b, nodes)) {
    const dir = b.y >= a.y ? 1 : -1
    return arrow(id, `M${a.x},${a.y + dir * (a.h / 2 + 1)} V${b.y - dir * (b.h / 2 + 2)}`)
  }
  if (sameCol) {
    const side = Math.max(a.nx + a.w, b.nx + b.w) + 10
    return arrow(id, `M${a.nx + a.w + 1},${a.y} H${side} V${b.y} H${b.nx + b.w + 2}`)
  }
  const dir = b.x >= a.x ? 1 : -1
  const midX = (a.x + b.x) / 2
  const xExit = a.x + dir * (a.w / 2 + 1)
  const xEnter = b.x - dir * (b.w / 2 + 2)
  const yEnter = b.y > a.y ? b.ny - 2 : b.ny + b.h + 2
  if (b.w > a.w * 1.5) {
    const blocked = nodes.some((n) => n !== a && n !== b && Math.abs(n.x - a.x) < a.w && n.y > Math.min(a.y, b.y) && n.y < Math.max(a.y, b.y))
    if (!blocked) return arrow(id, `M${a.x},${b.y > a.y ? a.ny + a.h + 1 : a.ny - 1} V${yEnter}`)
    const side = Math.min(a.nx + a.w + 12, b.nx + b.w - 16)
    return arrow(id, `M${a.nx + a.w + 1},${a.y} H${side} V${b.ny + b.h / 2} H${b.nx + b.w + 2}`)
  }
  const crosses = nodes.some((n) => n !== a && n !== b && Math.abs(n.y - a.y) < 8 && n.x + n.w > Math.min(a.x, b.x) && n.x < Math.max(a.x, b.x))
  if (crosses) {
    const gutter = b.y < a.y ? a.ny - 10 : a.ny + a.h + 10
    return arrow(id, `M${a.x},${b.y < a.y ? a.ny - 1 : a.ny + a.h + 1} V${gutter} H${b.x} V${yEnter}`)
  }
  return arrow(id, `M${xExit},${a.y} H${midX} V${b.y} H${xEnter}`)
}

function kgNode(id, p) {
  return node(id, p.nx, p.ny, p.w, p.h, p.label, [], p.hero)
}

function kgWalkWide(id) {
  const W = 1060
  const pad = 10
  const gap = 44
  const cw = (W - 2 * pad - 2 * gap) / 3
  const top = 6
  const gh = 168
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap)]
  let o = ''
  let a = ''
  o += group(xs[0], top, cw, gh, 'Snowflake ontology')
  o += node(id, xs[0] + 12, top + 30, cw - 24, 54, 'Node rows', [`${ONTOLOGY_COUNTS.classes} classes`], false)
  a += arrow(id, `M${xs[0] + cw / 2},${top + 84} V${top + 96}`)
  o += node(id, xs[0] + 12, top + 98, cw - 24, 54, 'Edge rows', [`${ONTOLOGY_COUNTS.predicates} predicates`], true)
  o += group(xs[1], top, cw, gh, 'Neo4j property graph')
  o += node(id, xs[1] + 12, top + 30, cw - 24, 54, 'Sync into Neo4j', ['runs locally'], true)
  a += arrow(id, `M${xs[1] + cw / 2},${top + 84} V${top + 96}`)
  o += node(id, xs[1] + 12, top + 98, cw - 24, 54, 'Classes become nodes', ['predicates become edges'], false)
  o += group(xs[2], top, cw, gh, 'Graph consumers')
  o += node(id, xs[2] + 12, top + 30, cw - 24, 54, 'Multi-hop questions', ['agents follow edges'], true)
  a += arrow(id, `M${xs[2] + cw / 2},${top + 84} V${top + 96}`)
  o += node(id, xs[2] + 12, top + 98, cw - 24, 54, 'GraphRAG', ['answers from graph rows'], false)
  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 4},${my} H${xs[1] - 6}`)
  a += arrow(id, `M${xs[1] + cw + 4},${my} H${xs[2] - 6}`)
  return { o: a + o, bottom: top + gh, W }
}

function kgWalkStacked(id, W) {
  const pad = 8
  const iw = W - 16
  let o = ''
  let a = ''
  let y = 4
  const rows = [
    { label: 'Snowflake ontology', t: 'Node and edge rows', s: `${ONTOLOGY_COUNTS.classes} classes, ${ONTOLOGY_COUNTS.predicates} predicates`, hero: true },
    { label: 'Neo4j property graph', t: 'Sync into Neo4j, runs locally', s: 'classes become nodes', hero: true },
    { label: 'Graph consumers', t: 'GraphRAG', s: 'answers from graph rows', hero: false },
  ]
  rows.forEach((row, i) => {
    o += group(pad, y, iw, 86, row.label)
    o += node(id, pad + 10, y + 26, iw - 20, 50, row.t, [row.s], row.hero)
    if (i < rows.length - 1) a += arrow(id, `M${W / 2},${y + 88} V${y + 100}`)
    y += 104
  })
  return { o: a + o, bottom: y, W }
}

function drawCluster(id, key, label, x, y, cw, nodeH, gapX, gapY, positions, compact) {
  const rows = CLUSTER_LAYOUT[compact ? 'compact' : 'wide'][key]
  const placed = placeGrid(rows, x, y, cw, nodeH, gapX, gapY)
  Object.assign(positions, placed.positions)
  const gh = 30 + placed.rows * nodeH + (placed.rows - 1) * gapY + 12
  let nodes = ''
  placed.nodes.forEach((nid) => {
    nodes += kgNode(id, placed.positions[nid])
  })
  return { group: group(x, y, cw, gh, label), nodes, gh, positions: placed.positions }
}

function kgEdges(id, positions) {
  const nodes = Object.values(positions)
  let g = ''
  ONTOLOGY_PREDICATES.forEach((pred) => {
    const a = positions[pred.from]
    const b = positions[pred.to]
    if (!a || !b) return
    if (pred.from === pred.to) {
      g += arrow(id, `M${a.nx + a.w - 8},${a.ny} C${a.nx + a.w + 22},${a.ny - 18} ${a.nx + a.w + 22},${a.ny + a.h + 18} ${a.nx + a.w - 8},${a.ny + a.h}`)
      return
    }
    g += routeEdge(id, a, b, nodes)
  })
  return g
}

function kgGraphWide(id) {
  const walk = kgWalkWide(id)
  const W = walk.W
  const pad = 10
  const gap = 16
  let y = walk.bottom + 18
  const positions = {}
  let body = walk.o
  const ledger = drawCluster(id, 'ledger', 'Ledger', pad, y, W - 2 * pad, 44, 36, 28, positions, false)
  y += ledger.gh + gap
  const cw3 = (W - 2 * pad - 2 * gap) / 3
  const moon = drawCluster(id, 'moonshots', 'Moonshots', pad, y, cw3, 44, 28, 28, positions, false)
  const work = drawCluster(id, 'workforce', 'Workforce', pad + cw3 + gap, y, cw3, 44, 36, 28, positions, false)
  const health = drawCluster(id, 'health', 'Health', pad + 2 * (cw3 + gap), y, cw3, 44, 28, 28, positions, false)
  const rowH = Math.max(moon.gh, work.gh, health.gh)
  y += rowH + gap
  const half = (W - 2 * pad - gap) / 2
  const control = drawCluster(id, 'control', 'Control', pad, y, half, 44, 16, 22, positions, false)
  const audit = drawCluster(id, 'audit', 'Audit', pad + half + gap, y, half, 44, 16, 22, positions, false)
  y += Math.max(control.gh, audit.gh)
  const clusters = [ledger, moon, work, health, control, audit]
  body += clusters.map((item) => item.group).join('') + kgEdges(id, positions) + clusters.map((item) => item.nodes).join('')
  return wrap(id, W, y + 8, body, KG_ALT, 'bx-kg-diagram')
}

function kgGraphStacked(id, W) {
  const walk = kgWalkStacked(id, W)
  const pad = 8
  const gap = 14
  let y = walk.bottom + 8
  const positions = {}
  let body = walk.o
  const clusters = []
  ;['ledger', 'moonshots', 'workforce', 'health'].forEach((key) => {
    const cluster = ONTOLOGY_CLUSTERS.find((item) => item.id === key)
    const drawn = drawCluster(id, key, cluster.label, pad, y, W - 2 * pad, 42, 28, 26, positions, true)
    clusters.push(drawn)
    y += drawn.gh + gap
  })
  const half = (W - 2 * pad - gap) / 2
  const control = drawCluster(id, 'control', 'Control', pad, y, half, 42, 10, 18, positions, true)
  const audit = drawCluster(id, 'audit', 'Audit', pad + half + gap, y, half, 42, 10, 18, positions, true)
  clusters.push(control, audit)
  y += Math.max(control.gh, audit.gh)
  body += clusters.map((item) => item.group).join('') + kgEdges(id, positions) + clusters.map((item) => item.nodes).join('')
  return wrap(id, W, y + 8, body, KG_ALT, 'bx-kg-diagram')
}

export function cardBSvg(inst, layout) {
  const id = `bs${inst || ''}`
  if (layout === 'wide') return kgGraphWide(id)
  return kgGraphStacked(id, layout === 'medium' ? 520 : 330)
}
