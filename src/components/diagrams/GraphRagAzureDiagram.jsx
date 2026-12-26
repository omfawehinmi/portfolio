import { useLayoutEffect, useState } from 'react'
import { cardLayout } from './cardFigures.js'

// Card F reference architecture. Sibling Liam style, DESIGN.md diagram palette.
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
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'middle'}" dominant-baseline="middle" font-family="${FF}" font-size="${o.sz || 12}" font-weight="${o.w || 400}"${o.ls ? ` letter-spacing="${o.ls}"` : ''} fill="${o.c || F6.ink}">${fesc(t)}</text>`
const flab = (x, y, t, o = {}) => FT(x, y, String(t).toUpperCase(), { sz: o.sz || 11, w: 500, ls: 0.55, c: o.c || F6.accInk, a: o.a || 'start' })

function fdefs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter><marker id="${id}c" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="${F6.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker><marker id="${id}g" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="${F6.conn}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>`
}
const farrow = (id, d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${F6.green}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}c)"/>`
const fline = (d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${F6.green}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>`
const ftunnel = (id, d) =>
  `<path class="edge edge--tunnel" d="${d}" fill="none" stroke="${F6.green}" stroke-width="1.6" stroke-dasharray="6 4" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}c)"/>`
const fpromo = (id, d) =>
  `<path class="edge edge--promo" d="${d}" fill="none" stroke="${F6.conn}" stroke-width="1.5" stroke-dasharray="6 4" stroke-linecap="round" marker-end="url(#${id}g)"/>`
const fplain = (id, x, y, w, h) =>
  `<g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="#ffffff" stroke="${F6.border}"/></g>`

function fnode(id, x, y, w, h, title, subs, hero, o = {}) {
  subs = subs || []
  const ts = o.ts || 13
  const ss = o.ss || 11.5
  const lh = o.lh || 17
  let g = `<g class="nd"><g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${hero ? F6.tint : '#ffffff'}" stroke="${hero ? F6.green : F6.border}" stroke-width="${hero ? 1.5 : 1}"${o.dash ? ' stroke-dasharray="6 4"' : ''}/></g>`
  const lines = Array.isArray(title) ? title : [title]
  const total = lines.length + subs.length
  let cy = y + h / 2 - ((total - 1) * lh) / 2
  lines.forEach((t) => {
    g += FT(x + w / 2, cy, t, { sz: ts, w: 600 })
    cy += lh
  })
  subs.forEach((t) => {
    g += FT(x + w / 2, cy, t, { sz: ss, c: F6.schema })
    cy += lh
  })
  return `${g}</g>`
}

function fswitch(id, x, y, w, h, o = {}) {
  const ts = o.ts || 13
  const ss = o.ss || 11.5
  const lh = o.slh || 16
  let g = fplain(id, x, y, w, h)
  const rows = ['Azure OpenAI', 'local Qwen', 'Grok', 'OpenAI']
  const head = lh + 6
  const top = y + (h - head - rows.length * lh) / 2
  g += FT(x + w / 2, top + lh / 2, 'Model switch', { sz: ts, w: 600 })
  rows.forEach((r, i) => {
    g += FT(x + w / 2, top + head + lh / 2 + i * lh, r, { sz: ss, c: F6.schema })
  })
  return g
}

function fgroup(x, y, w, h, t, o = {}) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${F6.border}" stroke-width="1.15" stroke-dasharray="3.5 3.5"/>${t ? flab(x + 10, y + 15, t, { sz: o.sz }) : ''}`
}

function fwrap(id, W, H, body, alt, cls) {
  return `<svg class="bx-arch bx-arch--liam ${cls}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${fesc(alt)}" xmlns="http://www.w3.org/2000/svg">${fdefs(id)}<title>${fesc(alt)}</title>${body}</svg>`
}

const F_ALT =
  'Reference architecture diagram with two lanes. Lane 1, agents: Microsoft Entra ID to a read-only MCP server on Azure Container Apps, which scales to zero. Lane 2, apps: API Management Consumption to the kg-api REST endpoints. API Management does not front the MCP server. From kg-api, the model switch lists Azure OpenAI, local Qwen, Grok and OpenAI, and Azure AI Search holds a synthetic-data index. The local Neo4j graph, not on Azure, is reached on demand through a Cloudflare Access tunnel, drawn as a dashed link labeled on-demand Cloudflare Access tunnel. A separate promotion step takes tuned models from MLflow to the Azure Machine Learning registry through an approval gate. Snowflake sits underneath as Data Infrastructure.'

function fWide(id, large) {
  const W = 1060
  const o_ = large ? { ts: 15, ss: 13, lh: 20, slh: 18 } : { slh: 16 }
  const ls = large ? 12.5 : 11
  const L = { x: 70, w: 180 }
  const M = { x: 280, w: 200 }
  const P = { x: 584, w: 196 }
  const R = { x: 826, w: 224 }
  let o = ''
  let a = ''
  const g1 = 6
  const h1 = large ? 112 : 102
  const n1h = large ? 76 : 68
  const n1y = g1 + (h1 - n1h) / 2 + 6
  o += fgroup(L.x, g1, L.w, h1, 'Lane 1 · Agents')
  o += fnode(id, L.x + 10, n1y, L.w - 20, n1h, 'Microsoft Entra ID', ['identity for agents'], false, o_)
  o += fgroup(M.x, g1, M.w, h1, '')
  o += fnode(id, M.x + 10, n1y, M.w - 20, n1h, 'Azure Container Apps', ['read-only MCP server', 'scales to zero'], true, o_)
  const c1 = n1y + n1h / 2
  a += farrow(id, `M${L.x + L.w + 3},${c1} H${M.x + 7}`)
  const neo = { x: P.x, w: R.x + R.w - P.x }
  o += fgroup(P.x, g1, neo.w, h1, 'Local, not on Azure')
  o += fnode(id, P.x + 12, n1y, neo.w - 24, n1h, 'Local Neo4j', ['property graph'], false, { dash: true, ...o_ })
  a += ftunnel(id, `M${M.x + M.w + 3},${c1} H${P.x + 9}`)
  const tmx = (M.x + M.w + P.x) / 2
  a += FT(tmx, c1 - 12, 'on-demand', { sz: ls, c: F6.accInk })
  a += FT(tmx, c1 + 14, 'Cloudflare', { sz: ls, c: F6.accInk })
  a += FT(tmx, c1 + 28, 'Access tunnel', { sz: ls, c: F6.accInk })
  const g2 = g1 + h1 + (large ? 22 : 18)
  const h2 = large ? 176 : 160
  const n2h = large ? 76 : 68
  o += fgroup(L.x, g2, L.w, h2, 'Lane 2 · Apps')
  const apY = g2 + (h2 - n2h) / 2 + 6
  o += fnode(id, L.x + 10, apY, L.w - 20, n2h, ['API Management', 'Consumption'], ['gateway for apps'], true, o_)
  o += fgroup(M.x, g2, M.w, h2, '')
  const kgY = g2 + (h2 - n2h) / 2 + 6
  o += fnode(id, M.x + 10, kgY, M.w - 20, n2h, 'kg-api', ['REST endpoints'], true, o_)
  const c2 = apY + n2h / 2
  a += farrow(id, `M${L.x + L.w + 3},${c2} H${M.x + 7}`)
  const sh = large ? 124 : 112
  const sY = g2 + (h2 - sh) / 2 + 4
  o += fgroup(P.x, g2, P.w, h2, 'Models')
  o += fswitch(id, P.x + 10, sY, P.w - 20, sh, o_)
  const ah = large ? 76 : 68
  const aY = g2 + (h2 - ah) / 2 + 4
  o += fgroup(R.x, g2, R.w, h2, 'Retrieval tool')
  o += fnode(id, R.x + 10, aY, R.w - 20, ah, 'Azure AI Search', ['synthetic-data index', 'hybrid retrieval'], false, o_)
  const jx = M.x + M.w + 22
  a += fline(`M${M.x + M.w + 2},${kgY + n2h / 2} H${jx}`)
  a += farrow(id, `M${jx},${sY + sh / 2} V${sY + sh / 2} H${P.x + 7}`)
  const kx = (P.x + P.w + R.x) / 2
  a += fline(`M${jx},${kgY + n2h / 2} V${g2 + h2 - 8} H${kx} V${aY + ah / 2}`)
  a += farrow(id, `M${kx},${aY + ah / 2} H${R.x + 7}`)
  const g3 = g2 + h2 + (large ? 22 : 18)
  const h3 = large ? 96 : 86
  const p3h = large ? 60 : 54
  const p3y = g3 + (h3 - p3h) / 2 + 5
  o += fgroup(L.x, g3, R.x + R.w - L.x, h3, 'Promotion step, separate from requests')
  const ml = { x: L.x + 16, w: 200 }
  const reg = { x: R.x + R.w - 16 - 260, w: 260 }
  o += fnode(id, ml.x, p3y, ml.w, p3h, 'MLflow', ['tuned model records'], false, o_)
  o += fnode(id, reg.x, p3y, reg.w, p3h, 'Azure Machine Learning registry', ['promoted models'], false, o_)
  const pc = p3y + p3h / 2
  const gs = (ml.x + ml.w + reg.x) / 2
  a += fpromo(id, `M${ml.x + ml.w + 3},${pc} H${reg.x - 4}`)
  a += `<path d="M${gs - 4},${pc - 11} V${pc + 11} M${gs + 4},${pc - 11} V${pc + 11}" stroke="${F6.schema}" stroke-width="1.6"/>`
  a += FT(gs, pc - 22, 'approval gate', { sz: ls, c: F6.schema })
  const by = g3 + h3 + (large ? 18 : 14)
  const bh = large ? 48 : 42
  o += `<rect x="10" y="${by}" width="${W - 20}" height="${bh}" rx="8" fill="${F6.snow}" stroke="${F6.border}"/>`
  o += flab(22, by + bh / 2, 'Data Infrastructure', o_)
  o += FT(W / 2 + 40, by + bh / 2, 'Snowflake', { sz: large ? 14 : 12.5, w: 600 })
  return fwrap(id, W, by + bh + 6, a + o, F_ALT, large ? 'bx-f-diagram bx-f-diagram--large' : 'bx-f-diagram')
}

function fStacked(id, W, large) {
  const narrow = W < 400
  const o_ = large
    ? { ts: narrow ? 16 : 15, ss: narrow ? 14 : 13, lh: 20, slh: 18 }
    : narrow
      ? { ts: 14, ss: 13, lh: 18, slh: 17 }
      : { slh: 16 }
  const labelSz = large ? (narrow ? 13.5 : 12.5) : narrow ? 13 : 11
  const pad = 8
  const iw = W - 2 * pad
  const x = pad + 12
  const nw = iw - 24
  let o = ''
  let a = ''
  let y = 4
  const nh = large ? 72 : narrow ? 68 : 64
  const gap = 24
  const hd = 28
  const grp = (label, h) => {
    o += fgroup(pad, y, iw, h, label, { sz: labelSz })
  }
  let h1 = hd + nh + 10
  grp('Lane 1 · Agents', h1)
  y += hd
  o += fnode(id, x, y, nw, nh, 'Microsoft Entra ID', ['identity for agents'], false, o_)
  y += nh
  a += farrow(id, `M${W / 2},${y + 2} V${y + gap - 3}`)
  y += gap
  o += fnode(id, x, y, nw, nh, 'Azure Container Apps', ['read-only MCP server', 'scales to zero'], true, o_)
  const mcpBottom = y + nh
  y += nh + 10
  const tgap = large ? 58 : 52
  const neoTop = y + tgap
  a += ftunnel(id, `M${W / 2},${mcpBottom + 2} V${neoTop - 3}`)
  a += FT(W / 2 + 10, mcpBottom + tgap / 2, narrow ? 'on-demand Cloudflare' : 'on-demand Cloudflare Access tunnel', {
    sz: labelSz,
    c: F6.accInk,
    a: 'start',
  })
  if (narrow) a += FT(W / 2 + 10, mcpBottom + tgap / 2 + 14, 'Access tunnel', { sz: labelSz, c: F6.accInk, a: 'start' })
  y = neoTop
  const hN = hd + nh + 10
  grp('Local, not on Azure', hN)
  y += hd
  o += fnode(id, x, y, nw, nh, 'Local Neo4j', ['property graph'], false, { dash: true, ...o_ })
  y += nh + 10
  y += large ? 22 : 18
  const h2 = hd + nh + gap + nh + 10
  grp('Lane 2 · Apps', h2)
  y += hd
  o += fnode(id, x, y, nw, nh, ['API Management Consumption'], ['gateway for apps'], true, o_)
  y += nh
  a += farrow(id, `M${W / 2},${y + 2} V${y + gap - 3}`)
  y += gap
  o += fnode(id, x, y, nw, nh, 'kg-api', ['REST endpoints'], true, o_)
  const kgB = y + nh
  y += nh + 10
  if (!narrow) {
    const cw0 = (iw - 12) / 2
    const cA = pad + cw0 / 2
    const cB = pad + cw0 + 12 + cw0 / 2
    const ym = kgB + gap / 2
    a += fline(`M${W / 2},${kgB + 2} V${ym} M${cA},${ym} H${cB}`)
    a += farrow(id, `M${cA},${ym} V${kgB + gap - 3}`)
    a += farrow(id, `M${cB},${ym} V${kgB + gap - 3}`)
  } else a += farrow(id, `M${W / 2},${kgB + 2} V${kgB + gap - 3}`)
  y = kgB + gap
  const sh = large ? 124 : 112
  if (narrow) {
    o += fgroup(pad, y, iw, hd + sh + 10, 'Models', { sz: labelSz })
    y += hd
    o += fswitch(id, x, y, nw, sh, o_)
    y += sh + 10
    const mg = large ? 14 : 12
    a += farrow(id, `M${W / 2},${y + 2} V${y + mg - 3}`)
    y += mg
    o += fgroup(pad, y, iw, hd + nh + 10, 'Retrieval tool', { sz: labelSz })
    y += hd
    o += fnode(id, x, y, nw, nh, 'Azure AI Search', ['synthetic-data index', 'hybrid retrieval'], false, o_)
    y += nh + 10
  } else {
    const cw = (iw - 12) / 2
    const bh2 = hd + sh + 10
    o += fgroup(pad, y, cw, bh2, 'Models', { sz: labelSz })
    o += fgroup(pad + cw + 12, y, cw, bh2, 'Retrieval tool', { sz: labelSz })
    o += fswitch(id, pad + 10, y + hd, cw - 20, sh, o_)
    o += fnode(id, pad + cw + 12 + 10, y + hd + (sh - nh) / 2, cw - 20, nh, 'Azure AI Search', ['synthetic-data index', 'hybrid retrieval'], false, o_)
    y += bh2
  }
  y += large ? 22 : 18
  const ph = large ? 60 : 56
  const h3 = hd + ph + (narrow ? 40 : 34) + ph + 10
  grp('Promotion step, separate from requests', h3)
  y += hd
  o += fnode(id, x, y, nw, ph, 'MLflow', ['tuned model records'], false, o_)
  y += ph
  const pgap = narrow ? 40 : 34
  a += fpromo(id, `M${W / 2},${y + 2} V${y + pgap - 3}`)
  const gm = y + pgap / 2
  a += `<path d="M${W / 2 - 11},${gm - 4} H${W / 2 + 11} M${W / 2 - 11},${gm + 4} H${W / 2 + 11}" stroke="${F6.schema}" stroke-width="1.6"/>`
  a += FT(W / 2 + 18, gm, 'approval gate', { sz: labelSz, c: F6.schema, a: 'start' })
  y += pgap
  o += fnode(id, x, y, nw, ph, narrow ? ['Azure Machine', 'Learning registry'] : ['Azure Machine Learning registry'], ['promoted models'], false, o_)
  y += ph + 10
  y += large ? 18 : 14
  const bh = large ? 56 : 50
  o += `<rect x="${pad}" y="${y}" width="${iw}" height="${bh}" rx="8" fill="${F6.snow}" stroke="${F6.border}"/>`
  o += flab(W / 2, y + 18, 'Data Infrastructure', { a: 'middle', sz: labelSz })
  o += FT(W / 2, y + bh - 16, 'Snowflake', { sz: large ? 14 : narrow ? 13 : 12.5, w: 600 })
  return fwrap(id, W, y + bh + 6, a + o, F_ALT, large ? 'bx-f-diagram bx-f-diagram--large' : 'bx-f-diagram')
}

export function cardFSvg(inst, layout, large) {
  layout = layout || cardLayout()
  const id = `f${inst || ''}${large ? 'L' : ''}${layout}`
  if (layout === 'wide') return fWide(id, !!large)
  return fStacked(id, layout === 'medium' ? 520 : 330, !!large)
}

function GraphRagAzureFigure({ large = false, inst = 'tile' }) {
  const [markup, setMarkup] = useState('')

  useLayoutEffect(() => {
    const render = () => setMarkup(cardFSvg(inst, cardLayout(), large))
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(render)
    else render()
    window.addEventListener('resize', render)
    return () => window.removeEventListener('resize', render)
  }, [inst, large])

  if (!markup) return null
  return <div className="bx-svg-wrap" dangerouslySetInnerHTML={{ __html: markup }} />
}

export default function GraphRagAzureDiagram({ large = false }) {
  return (
    <figure className="bx-fig" data-diagram-slot="card-f">
      <div hidden={large}>
        <GraphRagAzureFigure large={false} inst="tile" />
      </div>
      <div hidden={!large}>
        <GraphRagAzureFigure large inst="open" />
      </div>
      <figcaption>Reference architecture</figcaption>
    </figure>
  )
}
