// Card A, Card B, and Card F figures. Sibling "Liam" style.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).

const L = { green: '#12b76a', border: '#e2e5eb', ink: '#1a1f2c', conn: '#98a2b3', schema: '#5b6472', accInk: '#0f7a4c', tint: '#e8f8ef' }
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
function wrap(id, W, H, body, alt, cls) {
  return `<svg class="bx-arch bx-arch--liam ${cls}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${esc(alt)}" xmlns="http://www.w3.org/2000/svg">${defs(id)}<title>${esc(alt)}</title>${body}</svg>`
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

function graphSketch(x, y, w, h) {
  const cx = x + w / 2
  const cy = y + h / 2
  const P = [
    [cx - w * 0.32, cy - h * 0.22],
    [cx + w * 0.05, cy - h * 0.32],
    [cx + w * 0.33, cy - h * 0.05],
    [cx - w * 0.12, cy + h * 0.12],
    [cx + w * 0.2, cy + h * 0.32],
    [cx - w * 0.36, cy + h * 0.28],
  ]
  const E = [
    [0, 1, 1],
    [1, 2, 1],
    [0, 3, 0],
    [3, 4, 0],
    [2, 4, 0],
    [3, 5, 0],
    [1, 3, 0],
  ]
  let g = ''
  E.forEach((e) => {
    const a = P[e[0]]
    const b = P[e[1]]
    g += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${e[2] ? L.green : L.conn}" stroke-width="${e[2] ? 2.2 : 1.3}"/>`
  })
  P.forEach((p, i) => {
    g += `<circle cx="${p[0]}" cy="${p[1]}" r="11" fill="${i < 3 ? '#e8f8ef' : '#ffffff'}" stroke="${i < 3 ? L.green : L.border}" stroke-width="1.4"/>`
  })
  return g
}

function bWide(id, copy) {
  const W = 1060
  const pad = 10
  const gap = 44
  const cw = (W - 2 * pad - 2 * gap) / 3
  const top = 6
  const gh = 206
  const H = top + gh + 6
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap)]
  let o = ''
  let a = ''
  o += group(xs[0], top, cw, gh, 'Snowflake ontology views')
  o += node(id, xs[0] + 12, top + 30, cw - 24, 54, 'Node view', copy.bNodeSub, false)
  o += node(id, xs[0] + 12, top + 94, cw - 24, 54, 'Edge view', copy.bEdgeSub, false)
  o += T(xs[0] + cw / 2, top + 176, copy.bNote, { sz: 11.5, c: L.schema })
  o += group(xs[1], top, cw, gh, 'Neo4j property graph')
  o += node(id, xs[1] + 12, top + 30, cw - 24, 46, 'Sync into Neo4j, runs locally', [], true)
  o += `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${xs[1] + 12}" y="${top + 86}" width="${cw - 24}" height="104" rx="8" fill="#ffffff" stroke="${L.border}"/></g>`
  o += graphSketch(xs[1] + 12, top + 86, (cw - 24) * 0.55, 104)
  o += T(xs[1] + 12 + (cw - 24) * 0.76, top + 124, 'Classes', { sz: 12, w: 600 }) + T(xs[1] + 12 + (cw - 24) * 0.76, top + 140, 'become nodes', { sz: 11.5, c: L.schema })
  o += T(xs[1] + 12 + (cw - 24) * 0.76, top + 162, 'Predicates', { sz: 12, w: 600 }) + T(xs[1] + 12 + (cw - 24) * 0.76, top + 178, 'become edges', { sz: 11.5, c: L.schema })
  o += '</g>'
  o += group(xs[2], top, cw, gh, 'Graph consumers')
  o += node(id, xs[2] + 12, top + 30, cw - 24, 64, 'Multi-hop questions', ['agents traverse edges', 'across several hops'], true)
  o += node(id, xs[2] + 12, top + 106, cw - 24, 64, 'GraphRAG', ['meant to ground retrieval', 'in business meaning'], false)
  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 4},${my} H${xs[1] - 6}`)
  a += arrow(id, `M${xs[1] + cw + 4},${my} H${xs[2] - 6}`)
  return wrap(id, W, H, a + o, copy.bAlt, 'bx-kg-diagram')
}

function bStacked(id, W, copy) {
  const pad = 8
  const iw = W - 2 * pad
  let o = ''
  let a = ''
  let y = 4
  let gh = 28 + 58 + 10 + 58 + 10 + 2
  o += group(pad, y, iw, gh, 'Snowflake ontology views')
  const hw = (iw - 24 - 10) / 2
  o += node(id, pad + 12, y + 28, hw, 58, ['Node', 'view'], copy.bNodeStack, false)
  o += node(id, pad + 12 + hw + 10, y + 28, hw, 58, ['Edge', 'view'], copy.bEdgeStack, false)
  o += node(id, pad + 12, y + 96, iw - 24, 58, 'Ontology tables', copy.bTables, false)
  y += gh
  a += arrow(id, `M${W / 2},${y + 2} V${y + 21}`)
  y += 24
  gh = 28 + 50 + 10 + 120 + 12
  o += group(pad, y, iw, gh, 'Neo4j property graph')
  o += node(id, pad + 12, y + 28, iw - 24, 50, 'Sync into Neo4j, runs locally', [], true)
  o += `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${pad + 12}" y="${y + 88}" width="${iw - 24}" height="120" rx="8" fill="#ffffff" stroke="${L.border}"/></g>`
  o += graphSketch(pad + 12, y + 88, (iw - 24) * 0.55, 120)
  const tx = pad + 12 + (iw - 24) * 0.76
  o += T(tx, y + 120, 'Classes', { sz: 12, w: 600 }) + T(tx, y + 136, 'become nodes', { sz: 11.5, c: L.schema })
  o += T(tx, y + 166, 'Predicates', { sz: 12, w: 600 }) + T(tx, y + 182, 'become edges', { sz: 11.5, c: L.schema })
  o += '</g>'
  y += gh
  a += arrow(id, `M${W / 2},${y + 2} V${y + 21}`)
  y += 24
  gh = 28 + 64 + 10 + 64 + 12
  o += group(pad, y, iw, gh, 'Graph consumers')
  o += node(id, pad + 12, y + 28, iw - 24, 64, 'Multi-hop questions', ['agents traverse edges across several hops'], true)
  o += node(id, pad + 12, y + 102, iw - 24, 64, 'GraphRAG', ['meant to ground retrieval in business meaning'], false)
  y += gh + 4
  return wrap(id, W, y, a + o, copy.bAlt, 'bx-kg-diagram')
}

export function cardASvg(inst, layout) {
  const copy = cardCopy()
  const id = `as${inst || ''}`
  return layout === 'wide' ? aHonestWide(id, copy) : aHonestStacked(id, layout === 'medium' ? 520 : 330, copy)
}

export function cardBSvg(inst, layout) {
  const copy = cardCopy()
  const id = `bs${inst || ''}`
  return layout === 'wide' ? bWide(id, copy) : bStacked(id, layout === 'medium' ? 520 : 330, copy)
}
