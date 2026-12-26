// Agent orchestration card figure. Sibling "Liam" style.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).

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
function wrap(id, W, H, body, alt, cls) {
  return `<svg class="bx-arch bx-arch--liam ${cls}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${esc(alt)}" xmlns="http://www.w3.org/2000/svg">${defs(id)}<title>${esc(alt)}</title>${body}</svg>`
}

const ALT =
  'Diagram: open SKILL.md domain skills in the repo load on Cursor, Grok Bot, and other platforms. A desk label lookup in Snowflake returns the profile, rules, skills, roles, allowed and denied actions, and routines. Hard role limits stay in force. The repo is the source, and Snowflake is kept in step.'

function stacked(id, W) {
  const pad = 6
  const iw = W - 2 * pad
  const rows = [
    { t: 'Open SKILL.md skills', s: 'any platform can load them', hero: true },
    { t: 'One desk label lookup', s: 'profile, rules, skills, actions', hero: true },
    { t: 'Hard role limits', s: 'repo stays the source', hero: false },
  ]
  const rowH = 46
  const gap = 14
  let o = ''
  let a = ''
  rows.forEach((row, i) => {
    const y = 4 + i * (rowH + gap)
    o += node(id, pad, y, iw, rowH, row.t, [row.s], row.hero)
    if (i < rows.length - 1) a += arrow(id, `M${W / 2},${y + rowH + 1} V${y + rowH + gap - 2}`)
  })
  const H = 4 + rows.length * rowH + (rows.length - 1) * gap + 4
  return wrap(id, W, H, a + o, ALT, 'bx-orch-diagram')
}

function medium(id) {
  const W = 700
  const pad = 8
  const gap = 18
  const cw = (W - 2 * pad - 2 * gap) / 3
  const top = 4
  const gh = 148
  const H = top + gh + 4
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap)]
  let o = ''
  let a = ''
  const cols = [
    { label: 'Repo source', a: ['Open SKILL.md', 'skills'], as: ['any platform'], b: ['Shared rules', 'first'], bs: ['then the desk map'] },
    { label: 'Desk label lookup', a: ['One Snowflake', 'lookup'], as: ['profile and rules'], b: ['Actions and', 'routines'], bs: ['allowed or denied'] },
    { label: 'Hard role limits', a: ['Role to action', 'map'], as: ['hard limits'], b: ['Cursor Project', 'work'], bs: ['repo is the source'] },
  ]
  cols.forEach((col, i) => {
    o += group(xs[i], top, cw, gh, col.label)
    o += node(id, xs[i] + 8, top + 26, cw - 16, 52, col.a, col.as, true)
    a += arrow(id, `M${xs[i] + cw / 2},${top + 78} V${top + 90}`)
    o += node(id, xs[i] + 8, top + 90, cw - 16, 50, col.b, col.bs, false)
  })
  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 3},${my} H${xs[1] - 4}`)
  a += arrow(id, `M${xs[1] + cw + 3},${my} H${xs[2] - 4}`)
  return wrap(id, W, H, a + o, ALT, 'bx-orch-diagram')
}

function wide(id) {
  const W = 1060
  const pad = 10
  const gap = 28
  const cw = (W - 2 * pad - 2 * gap) / 3
  const top = 6
  const gh = 196
  const H = top + gh + 6
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap)]
  let o = ''
  let a = ''
  o += group(xs[0], top, cw, gh, 'Repo source')
  o += node(id, xs[0] + 12, top + 30, cw - 24, 64, 'Open SKILL.md skills', ['any platform can load them'], true)
  a += arrow(id, `M${xs[0] + cw / 2},${top + 94} V${top + 110}`)
  o += node(id, xs[0] + 12, top + 112, cw - 24, 64, 'Shared rules first', ['then the desk skill map'], false)
  o += group(xs[1], top, cw, gh, 'Desk label lookup')
  o += node(id, xs[1] + 12, top + 30, cw - 24, 64, 'One Snowflake lookup', ['profile, rules, skills, roles'], true)
  a += arrow(id, `M${xs[1] + cw / 2},${top + 94} V${top + 110}`)
  o += node(id, xs[1] + 12, top + 112, cw - 24, 64, 'Actions and routines', ['allowed, denied, and scheduled'], false)
  o += group(xs[2], top, cw, gh, 'Hard role limits')
  o += node(id, xs[2] + 12, top + 30, cw - 24, 64, 'Role to action map', ['hard limits on each role'], true)
  a += arrow(id, `M${xs[2] + cw / 2},${top + 94} V${top + 110}`)
  o += node(id, xs[2] + 12, top + 112, cw - 24, 64, 'Cursor Project work', ['repo source, Snowflake in step'], false)
  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 4},${my} H${xs[1] - 6}`)
  a += arrow(id, `M${xs[1] + cw + 4},${my} H${xs[2] - 6}`)
  return wrap(id, W, H, a + o, ALT, 'bx-orch-diagram')
}

export function cardOrchSvg(inst, layout) {
  const id = `o${inst || ''}`
  if (layout === 'wide') return wide(id)
  if (layout === 'medium') return medium(id)
  return stacked(id, 330)
}
