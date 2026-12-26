// Card C GraphRAG workflow and Card D Chat UI figures.
// Sibling "Liam" style. Synthetic demo data only.

const C = { green: '#12b76a', border: '#e2e5eb', ink: '#1a1f2c', schema: '#5b6472', accInk: '#0f7a4c', tint: '#e8f8ef' }
const CF = 'Poppins, sans-serif'
const cesc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
const CT = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'middle'}" dominant-baseline="middle" font-family="${CF}" font-size="${o.sz || 12}" font-weight="${o.w || 400}"${o.ls ? ` letter-spacing="${o.ls}"` : ''} fill="${o.c || C.ink}">${cesc(t)}</text>`
const clab = (x, y, t) => CT(x, y, t.toUpperCase(), { sz: 11, w: 500, ls: 0.55, c: C.accInk, a: 'start' })
function cdefs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter><marker id="${id}c" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="${C.green}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>`
}
const carrow = (id, d) =>
  `<path class="edge" d="${d}" fill="none" stroke="${C.green}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}c)"/>`
function cbox(id, x, y, w, h, hero) {
  return `<g class="nd-face" filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${hero ? C.tint : '#ffffff'}" stroke="${hero ? C.green : C.border}" stroke-width="${hero ? 1.5 : 1}"/></g>`
}
function cnode(id, x, y, w, h, title, subs, hero, num) {
  subs = subs || []
  let g = `<g class="nd">${cbox(id, x, y, w, h, hero)}`
  const lines = Array.isArray(title) ? title : [title]
  const total = lines.length + subs.length
  let cy = y + h / 2 - (total - 1) * 8.5
  lines.forEach((t) => {
    g += CT(x + w / 2, cy, t, { sz: 13, w: 600 })
    cy += 17
  })
  subs.forEach((t) => {
    g += CT(x + w / 2, cy, t, { sz: 11.5, c: C.schema })
    cy += 17
  })
  if (num) {
    g += `<circle cx="${x + 14}" cy="${y + 14}" r="9" fill="#ffffff" stroke="${C.green}" stroke-width="1.3"/>${CT(x + 14, y + 14.5, String(num), { sz: 11, w: 600, c: C.accInk })}`
  }
  return `${g}</g>`
}
function tnode(id, x, y, w, h, title, subs, num) {
  let g = `<g class="nd">${cbox(id, x, y, w, h, false)}`
  g += `<circle cx="${x + 15}" cy="${y + h / 2}" r="9" fill="#ffffff" stroke="${C.green}" stroke-width="1.3"/>${CT(x + 15, y + h / 2 + 0.5, String(num), { sz: 11, w: 600, c: C.accInk })}`
  const cx = x + 28 + (w - 28) / 2
  g += CT(cx, y + h / 2 - 8, title, { sz: 12.5, w: 600 }) + CT(cx, y + h / 2 + 9, subs[0], { sz: 11.5, c: C.schema })
  return `${g}</g>`
}
function cgroup(x, y, w, h, t) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${C.border}" stroke-width="1.15" stroke-dasharray="3.5 3.5"/>${t ? clab(x + 10, y + 15, t) : ''}`
}
const C_ALT =
  'Diagram: a natural language question, the synthetic example "Which shows does Northwind Studio host?", goes to one hop retrieval, where templated Cypher finds the named terms and expands them by one hop; the four step retrieval trace records the retrieved subgraph, the Cypher with params, the result rows and the model answer; the answer comes only from those rows.'
function cwrap(id, W, H, body) {
  return `<svg class="bx-arch bx-arch--liam bx-gr-diagram" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${cesc(C_ALT)}" xmlns="http://www.w3.org/2000/svg">${cdefs(id)}<title>${cesc(C_ALT)}</title>${body}</svg>`
}
const TRACE = [
  ['Retrieved subgraph', ['nodes and edges']],
  ['Cypher with params', ['templated, read only']],
  ['Result rows', ['from the graph']],
  ['Model answer', ['with the model name']],
]
function chop(x, y, w, h) {
  const cx = x + w / 2
  const cy = y + h / 2
  const P = [
    [cx, cy],
    [cx - w * 0.3, cy - h * 0.28],
    [cx + w * 0.3, cy - h * 0.26],
    [cx - w * 0.28, cy + h * 0.3],
    [cx + w * 0.3, cy + h * 0.3],
  ]
  let g = ''
  for (let i = 1; i < 5; i += 1) {
    g += `<line x1="${P[0][0]}" y1="${P[0][1]}" x2="${P[i][0]}" y2="${P[i][1]}" stroke="${C.green}" stroke-width="1.8"/>`
  }
  P.forEach((p, i) => {
    g += `<circle cx="${p[0]}" cy="${p[1]}" r="${i === 0 ? 11 : 8}" fill="${i === 0 ? C.green : '#e8f8ef'}" stroke="${C.green}" stroke-width="1.4"/>`
  })
  return g
}
function questionCard(id, x, y, w, h, lines) {
  let g = `<g class="nd">${cbox(id, x, y, w, h, false)}`
  g += CT(x + w / 2, y + 22, 'Question', { sz: 13, w: 600 })
  let cy = y + h / 2 + 8 - (lines.length - 1) * 8
  lines.forEach((t) => {
    g += CT(x + w / 2, cy, t, { sz: 11.5, c: C.schema })
    cy += 16
  })
  return `${g}</g>`
}
function cWide(id) {
  const W = 1060
  const pad = 10
  const top = 6
  const gh = 206
  const H = top + gh + 6
  let o = ''
  let a = ''
  const gap = 34
  const qW = 220
  const rW = 220
  const tW = 330
  const aW = W - 2 * pad - 3 * gap - qW - rW - tW
  const qx = pad
  const rx = qx + qW + gap
  const tx = rx + rW + gap
  const ax = tx + tW + gap
  o += questionCard(id, qx, top + 30, qW, gh - 60, ['Which shows does', 'Northwind Studio host?'])
  o += CT(qx + qW / 2, top + gh - 14, 'Synthetic example', { sz: 11.5, c: C.schema })
  o += cgroup(rx, top, rW, gh, 'One hop retrieval')
  o += cnode(id, rx + 12, top + 30, rW - 24, 56, 'Templated Cypher', ['finds named terms'], false)
  o += `<g class="nd">${cbox(id, rx + 12, top + 96, rW - 24, 96, false)}${chop(rx + 12, top + 96, rW - 24, 96)}</g>`
  o += cgroup(tx, top, tW, gh, 'Four step retrieval trace')
  const iw = tW - 24
  const g2 = 12
  const cw = (iw - g2) / 2
  const ch = 76
  TRACE.forEach((s, i) => {
    const col = i % 2
    const row = Math.floor(i / 2)
    o += tnode(id, tx + 12 + col * (cw + g2), top + 30 + row * (ch + 12), cw, ch, s[0], s[1], i + 1)
  })
  o += cnode(id, ax, top + 30, aW, gh - 60, 'Answer', ['only from the', 'result rows'], true)
  const my = top + gh / 2
  a += carrow(id, `M${qx + qW + 4},${my} H${rx - 6}`)
  a += carrow(id, `M${rx + rW + 4},${my} H${tx - 6}`)
  a += carrow(id, `M${tx + tW + 4},${my} H${ax - 6}`)
  return cwrap(id, W, H, a + o)
}
function cStacked(id, W) {
  const pad = 8
  const iw = W - 2 * pad
  let o = ''
  let a = ''
  let y = 4
  o += questionCard(id, pad, y, iw, 84, ['Which shows does Northwind Studio host?'])
  y += 84
  a += carrow(id, `M${W / 2},${y + 2} V${y + 21}`)
  y += 24
  let gh = 28 + 50 + 10 + 110 + 12
  o += cgroup(pad, y, iw, gh, 'One hop retrieval')
  o += cnode(id, pad + 12, y + 28, iw - 24, 50, 'Templated Cypher', ['finds named terms, expands one hop'], false)
  o += `<g class="nd">${cbox(id, pad + 12, y + 88, iw - 24, 110, false)}${chop(pad + 12, y + 88, iw - 24, 110)}</g>`
  y += gh
  a += carrow(id, `M${W / 2},${y + 2} V${y + 21}`)
  y += 24
  const two = W >= 480
  if (two) {
    const g2 = 12
    const cw = (iw - 24 - g2) / 2
    const ch = 70
    gh = 28 + 2 * ch + 12 + 12
    o += cgroup(pad, y, iw, gh, 'Four step retrieval trace')
    TRACE.forEach((s, i) => {
      const col = i % 2
      const row = Math.floor(i / 2)
      o += cnode(id, pad + 12 + col * (cw + g2), y + 28 + row * (ch + 12), cw, ch, s[0], s[1], false, i + 1)
    })
  } else {
    const ch = 58
    gh = 28 + 4 * ch + 3 * 10 + 12
    o += cgroup(pad, y, iw, gh, 'Four step retrieval trace')
    TRACE.forEach((s, i) => {
      o += cnode(id, pad + 12, y + 28 + i * (ch + 10), iw - 24, ch, s[0], s[1], false, i + 1)
    })
  }
  y += gh
  a += carrow(id, `M${W / 2},${y + 2} V${y + 21}`)
  y += 24
  o += cnode(id, pad, y, iw, 64, 'Answer', ['only from the result rows'], true)
  y += 64 + 4
  return cwrap(id, W, y, a + o)
}

const D = { green: '#12b76a', border: '#e2e5eb', ink: '#1a1f2c', schema: '#5b6472', accInk: '#0f7a4c', accent: '#2f57c9' }
const DF = 'Poppins, sans-serif'
const desc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
const DT = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'start'}" dominant-baseline="middle" font-family="${DF}" font-size="${o.sz || 12}" font-weight="${o.w || 400}" fill="${o.c || D.ink}">${desc(t)}</text>`
function ddefs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter></defs>`
}
const D_ALT =
  'Preview of the Chat UI pop-up in one column: a model choice showing Local Qwen at the top, the question "Which shows does Northwind Studio host, and what topics are they tagged with?", an answer naming Harbor Notes and Cedar Briefing, a "Show steps" line, four stacked trace cards (retrieved subgraph, Cypher with params, result rows, model answer), and at the bottom the Ask the graph box with a Run trace button.'
function dwrap(id, W, H, body) {
  return `<svg class="bx-arch bx-arch--liam bx-chat-diagram" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${desc(D_ALT)}" xmlns="http://www.w3.org/2000/svg">${ddefs(id)}<title>${desc(D_ALT)}</title>${body}</svg>`
}
function card(id, x, y, w, h, fill, stroke) {
  return `<g filter="url(#${id}sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="1"/></g>`
}
const DTRACE = [
  ['Retrieved subgraph', '3.1 s'],
  ['Cypher with params', '0.2 s'],
  ['Result rows', '0.4 s'],
  ['Model answer', '74.9 s'],
]
function modelRow(x, y, w) {
  let g = DT(x, y + 16, 'Model', { sz: 12, c: D.schema })
  g += `<rect x="${x + 52}" y="${y}" width="170" height="32" rx="6" fill="#ffffff" stroke="#7f8c99"/>`
  g += DT(x + 64, y + 16, 'Local Qwen', { sz: 12.5 })
  g += `<path d="M${x + 200} ${y + 13} l5 6 l5 -6" fill="none" stroke="${D.ink}" stroke-width="1.5" stroke-linecap="round"/>`
  if (w >= 300) g += DT(x + 234, y + 16, 'answers today', { sz: 11.5, c: D.accInk })
  return g
}
function composer(id, x, y, w, btnW) {
  let g = `<rect x="${x}" y="${y}" width="${w - btnW - 8}" height="40" rx="8" fill="#ffffff" stroke="#7f8c99"/>`
  g += DT(x + 12, y + 20, 'Ask the graph', { sz: 12.5, c: D.schema })
  g += `<rect x="${x + w - btnW}" y="${y}" width="${btnW}" height="40" rx="8" fill="${D.accent}"/>`
  g += DT(x + w - btnW / 2, y + 20, 'Run trace', { sz: 12.5, w: 600, c: '#ffffff', a: 'middle' })
  return g
}
function showSteps(x, y) {
  return `<path d="M${x} ${y - 5} l6 5 l-6 5" fill="none" stroke="${D.accInk}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>${DT(x + 14, y, 'Show steps', { sz: 12, w: 600, c: D.accInk })}${DT(x + 92, y, 'four step retrieval trace', { sz: 12, c: D.schema })}`
}
function chatWide(id) {
  const W = 1060
  const fw = 720
  const fx = (W - fw) / 2
  let o = ''
  const x = fx + 16
  const w = fw - 32
  let y = 18
  o += modelRow(x, y, w)
  y += 44
  const uw = 480
  const ux = fx + fw - 16 - uw
  o += card(id, ux, y, uw, 38, '#eef1f4', '#e2e5eb') + DT(ux + 14, y + 19, 'Which shows does Northwind Studio host, and what topics are they tagged with?', { sz: 12.5 })
  y += 50
  const aw = 580
  o += card(id, x, y, aw, 76, '#ffffff', D.border)
  o += DT(x + 14, y + 20, 'Northwind Studio hosts Harbor Notes and Cedar Briefing.', { sz: 12.5 })
  o += DT(x + 14, y + 40, 'Harbor Notes is tagged with Local Graphs, and Cedar Briefing with Eval Cards.', { sz: 12.5 })
  o += DT(x + 14, y + 60, 'Synthetic example answer, local Qwen', { sz: 11, c: D.schema })
  y += 86
  o += showSteps(x + 2, y + 8)
  y += 26
  DTRACE.forEach((t, i) => {
    o += card(id, x, y, aw, 34, '#ffffff', D.border)
    o += `<circle cx="${x + 18}" cy="${y + 17}" r="9" fill="#ffffff" stroke="${D.green}" stroke-width="1.3"/>${DT(x + 18, y + 17.5, String(i + 1), { sz: 11, w: 600, c: D.accInk, a: 'middle' })}`
    o += DT(x + 36, y + 17, t[0], { sz: 12.5, w: 600 })
    o += DT(x + aw - 14, y + 17, t[1], { sz: 11.5, c: D.schema, a: 'end' })
    y += 40
  })
  y += 6
  o += composer(id, x, y, w, 96)
  y += 40 + 14
  o = `<rect x="${fx}" y="6" width="${fw}" height="${y - 12}" rx="12" fill="#fbfcfd" stroke="${D.border}"/>${o}`
  return dwrap(id, W, y, o)
}
function chatNarrow(id, W) {
  const fx = 6
  const fw = W - 12
  const narrow = W < 400
  let o = ''
  const x = fx + 12
  const w = fw - 24
  let y = 18
  o += modelRow(x, y, w)
  y += 44
  const q = narrow
    ? ['Which shows does Northwind', 'Studio host, and what topics', 'are they tagged with?']
    : ['Which shows does Northwind Studio host,', 'and what topics are they tagged with?']
  const uw = w - 28
  const ux = x + w - uw
  const uh = 14 + q.length * 18
  o += card(id, ux, y, uw, uh, '#eef1f4', '#e2e5eb')
  q.forEach((t, i) => {
    o += DT(ux + 12, y + 16 + i * 18, t, { sz: 12.5 })
  })
  y += uh + 12
  const a = narrow
    ? ['Northwind Studio hosts', 'Harbor Notes and Cedar', 'Briefing. Harbor Notes is', 'tagged with Local Graphs,', 'and Cedar Briefing with', 'Eval Cards.']
    : ['Northwind Studio hosts Harbor Notes and Cedar Briefing.', 'Harbor Notes is tagged with Local Graphs, and Cedar', 'Briefing with Eval Cards.']
  const ah = 12 + a.length * 18 + 20
  o += card(id, x, y, w, ah, '#ffffff', D.border)
  a.forEach((t, i) => {
    o += DT(x + 12, y + 17 + i * 18, t, { sz: 12.5 })
  })
  o += DT(x + 12, y + ah - 13, 'Synthetic example answer, local Qwen', { sz: 11, c: D.schema })
  y += ah + 10
  o += showSteps(x + 2, y + 8)
  y += 26
  DTRACE.forEach((t, i) => {
    o += card(id, x, y, w, 34, '#ffffff', D.border)
    o += `<circle cx="${x + 18}" cy="${y + 17}" r="9" fill="#ffffff" stroke="${D.green}" stroke-width="1.3"/>${DT(x + 18, y + 17.5, String(i + 1), { sz: 11, w: 600, c: D.accInk, a: 'middle' })}`
    o += DT(x + 36, y + 17, t[0], { sz: 12.5, w: 600 })
    o += DT(x + w - 12, y + 17, t[1], { sz: 11.5, c: D.schema, a: 'end' })
    y += 40
  })
  y += 6
  if (narrow) {
    o += `<rect x="${x}" y="${y}" width="${w}" height="40" rx="8" fill="#ffffff" stroke="#7f8c99"/>${DT(x + 12, y + 20, 'Ask the graph', { sz: 12.5, c: D.schema })}`
    y += 48
    o += `<rect x="${x}" y="${y}" width="${w}" height="40" rx="8" fill="${D.accent}"/>${DT(x + w / 2, y + 20, 'Run trace', { sz: 12.5, w: 600, c: '#ffffff', a: 'middle' })}`
    y += 40 + 12
  } else {
    o += composer(id, x, y, w, 96)
    y += 40 + 12
  }
  o = `<rect x="${fx}" y="6" width="${fw}" height="${y - 12}" rx="12" fill="#fbfcfd" stroke="${D.border}"/>${o}`
  return dwrap(id, W, y, o)
}

export function cardLayout(width = typeof window !== 'undefined' ? window.innerWidth : 1440) {
  if (width >= 1200) return 'wide'
  if (width >= 600) return 'medium'
  return 'narrow'
}

export function cardCSvg(inst, layout) {
  layout = layout || cardLayout()
  const id = `c${inst || ''}`
  return layout === 'wide' ? cWide(id) : cStacked(id, layout === 'medium' ? 520 : 330)
}

export function cardDSvg(inst, layout) {
  layout = layout || cardLayout()
  const id = `d${inst || ''}`
  return layout === 'wide' ? chatWide(id) : chatNarrow(id, layout === 'medium' ? 520 : 330)
}
