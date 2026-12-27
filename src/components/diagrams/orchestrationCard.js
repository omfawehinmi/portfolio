// Agent orchestration card figure. Liam ERD Style A primitives from architectureSvg.js.
// Layouts: wide (GitHub side rail), medium, narrow.

import { LIAM, platformBadge } from './architectureSvg.js'

const F = 'Poppins, sans-serif'
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
const T = (x, y, t, o = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${o.a || 'middle'}" dominant-baseline="middle" font-family="${F}" font-size="${o.sz || 12}" font-weight="${o.w || 400}"${o.ls ? ` letter-spacing="${o.ls}"` : ''} fill="${o.c || LIAM.ink}">${esc(t)}</text>`
const lab = (x, y, t) => T(x, y, String(t).toUpperCase(), { sz: 12, w: 500, ls: 0.45, c: LIAM.schema, a: 'start' })

function defs(id) {
  return `<defs><filter id="${id}sh" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#101828" flood-opacity="0.10"/></filter><filter id="${id}shH" x="-50%" y="-50%" width="200%" height="220%"><feDropShadow dx="0" dy="3" stdDeviation="3.2" flood-color="#101828" flood-opacity="0.14"/></filter><marker id="${id}a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M1.5,1.5 L8.5,5 L1.5,8.5 Z" fill="${LIAM.conn}"/></marker><marker id="${id}c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M1.5,1.5 L8.5,5 L1.5,8.5 Z" fill="${LIAM.green}"/></marker></defs>`
}

const arrow = (id, d, hero) => {
  const col = hero ? LIAM.green : LIAM.conn
  const mk = hero ? 'c' : 'a'
  return `<path class="edge" d="${d}" fill="none" stroke="${col}" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#${id}${mk})"/>`
}

function node(id, x, y, w, h, title, sub, hero, plat) {
  const headH = Math.min(22, Math.max(18, Math.round(h * 0.38)))
  const stroke = hero ? LIAM.green : LIAM.border
  const sw = hero ? 1.5 : 1
  const filt = hero ? `${id}shH` : `${id}sh`
  const nid = Array.isArray(title) ? title.join(' ') : title
  const badge = plat ? Math.min(22, Math.max(14, Math.min(w, h) >= 96 ? 22 : Math.min(w, h) >= 80 ? 20 : Math.min(w, h) >= 64 ? 18 : Math.min(w, h) >= 50 ? 16 : 14)) : 0
  const reserve = plat ? badge + 7 : 0
  let g = `<g class="nd" data-node="${esc(nid)}" data-b="${x},${y},${w},${h},8,6" data-shape="box">`
  g += `<g class="nd-face" filter="url(#${filt})"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="#fff" stroke="${stroke}" stroke-width="${sw}"/></g>`
  g += `<rect x="${x}" y="${y}" width="${w}" height="${headH}" rx="8" fill="${LIAM.header}"/>`
  g += `<rect x="${x}" y="${y + headH - 8}" width="${w}" height="8" fill="${LIAM.header}"/>`
  g += `<path d="M${x},${y + headH} H${x + w}" stroke="${LIAM.border}"/>`
  g += T(x + (w - reserve) / 2, y + headH / 2, nid, { sz: 12, w: 600 })
  if (sub) g += T(x + (w - reserve) / 2, y + headH + (h - headH) / 2, sub, { sz: 12, c: LIAM.schema })
  g += platformBadge(x, y, w, h, plat)
  return `${g}</g>`
}

function group(x, y, w, h, t) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${LIAM.border}" stroke-width="1.15" stroke-dasharray="3.5 3.5"/>${lab(x + 10, y + 16, t)}`
}

function wrap(id, W, H, body, alt) {
  return `<svg class="bx-arch bx-arch--liam bx-orch-diagram" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMin meet" text-rendering="geometricPrecision" role="img" aria-label="${esc(alt)}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">${defs(id)}<title>${esc(alt)}</title>${body}</svg>`
}

const ALT =
  'Diagram: GitHub holds the open SKILL.md skills and runs pull request and Actions orchestration. Snowflake keeps the desk label index, role to action guardrails, and unified daily gold-layer transcripts. Cursor, Grok Bot, OpenAI Codex, Google Antigravity, and Cortex Code load the same skills and obey the same hard role limits.'

const GITHUB = [
  { t: 'Open SKILL.md skills', s: 'repo source of truth', plat: 'github', hero: true },
  { t: 'Pull requests and Actions', s: 'review and ship path', plat: 'github', hero: false },
]
const SNOW = [
  { t: 'Desk label index', s: 'profile, rules, and skills', plat: 'snowflake', hero: true },
  { t: 'Role to action guardrails', s: 'allowed and denied work', plat: 'snowflake', hero: true },
  { t: 'Daily gold-layer transcripts', s: 'one unified daily load', plat: 'snowflake', hero: false },
]
const RUNTIMES = [
  { t: 'Cursor', s: 'Projects and parallel agents', plat: 'cursor', hero: true },
  { t: 'Grok Bot', s: 'COO and desk routing', plat: 'grokbot', hero: true },
  { t: 'OpenAI Codex', s: 'same skills and limits', plat: 'openai', hero: false },
  { t: 'Google Antigravity', s: 'same skills and limits', plat: 'google', hero: false },
  { t: 'Cortex Code', s: 'same skills and limits', plat: 'snowflake', hero: false },
]

function stackNodes(id, x, y, w, items, h, gap, heroFlow) {
  let o = ''
  let a = ''
  items.forEach((item, i) => {
    const yy = y + i * (h + gap)
    o += node(id, x, yy, w, h, item.t, item.s, item.hero, item.plat)
    if (i < items.length - 1) a += arrow(id, `M${x + w / 2},${yy + h + 1} V${yy + h + gap - 2}`, false)
  })
  return { o, a }
}

function wide(id) {
  const W = 1060
  const pad = 8
  const gap = 22
  const gh = 248
  const top = 6
  const H = top + gh + 8
  const gw = 248
  const sw = 292
  const rw = W - 2 * pad - 2 * gap - gw - sw
  const gx = pad
  const sx = gx + gw + gap
  const rx = sx + sw + gap
  let o = ''
  let a = ''
  o += group(gx, top, gw, gh, 'GitHub')
  const gStack = stackNodes(id, gx + 12, top + 36, gw - 24, GITHUB, 84, 18, false)
  o += gStack.o
  a += gStack.a
  o += group(sx, top, sw, gh, 'Snowflake')
  const sStack = stackNodes(id, sx + 12, top + 30, sw - 24, SNOW, 60, 10, false)
  o += sStack.o
  a += sStack.a
  o += group(rx, top, rw, gh, 'Parallel agent runtimes')
  RUNTIMES.forEach((item, i) => {
    const yy = top + 30 + i * 42
    o += node(id, rx + 12, yy, rw - 24, 40, item.t, item.s, item.hero, item.plat)
  })
  const my = top + gh / 2
  a += arrow(id, `M${gx + gw + 3},${my} H${sx - 4}`, true)
  a += arrow(id, `M${sx + sw + 3},${my} H${rx - 4}`, true)
  return wrap(id, W, H, a + o, ALT)
}

function medium(id) {
  const W = 700
  const pad = 8
  let o = ''
  let a = ''
  const top = 6
  const gH = 128
  o += group(pad, top, W - 2 * pad, gH, 'GitHub')
  const half = (W - 2 * pad - 36) / 2
  o += node(id, pad + 12, top + 32, half, 80, GITHUB[0].t, GITHUB[0].s, true, 'github')
  o += node(id, pad + 24 + half, top + 32, half, 80, GITHUB[1].t, GITHUB[1].s, false, 'github')
  a += arrow(id, `M${W / 2},${top + gH + 2} V${top + gH + 16}`, true)
  const sTop = top + gH + 18
  const sH = 128
  o += group(pad, sTop, W - 2 * pad, sH, 'Snowflake')
  const cw = (W - 2 * pad - 36) / 3
  SNOW.forEach((item, i) => {
    o += node(id, pad + 12 + i * (cw + 6), sTop + 32, cw, 80, item.t, item.s, item.hero, item.plat)
  })
  a += arrow(id, `M${W / 2},${sTop + sH + 2} V${sTop + sH + 16}`, true)
  const rTop = sTop + sH + 18
  const rH = 180
  o += group(pad, rTop, W - 2 * pad, rH, 'Parallel agent runtimes')
  const rw = (W - 2 * pad - 36) / 3
  RUNTIMES.forEach((item, i) => {
    const col = i % 3
    const row = Math.floor(i / 3)
    const x = pad + 12 + col * (rw + 6)
    const y = rTop + 32 + row * 68
    o += node(id, x, y, rw, 60, item.t, item.s, item.hero, item.plat)
  })
  const H = rTop + rH + 8
  return wrap(id, W, H, a + o, ALT)
}

function stacked(id, W) {
  const pad = 6
  const iw = W - 2 * pad
  let o = ''
  let a = ''
  let y = 4
  const drawGroup = (label, items, h) => {
    const innerH = 28 + items.length * h + (items.length - 1) * 10 + 10
    o += group(pad, y, iw, innerH, label)
    items.forEach((item, i) => {
      const yy = y + 28 + i * (h + 10)
      o += node(id, pad + 10, yy, iw - 20, h, item.t, item.s, item.hero, item.plat)
      if (i < items.length - 1) a += arrow(id, `M${W / 2},${yy + h + 1} V${yy + h + 8}`, false)
    })
    y += innerH
    return innerH
  }
  drawGroup('GitHub', GITHUB, 56)
  a += arrow(id, `M${W / 2},${y + 2} V${y + 14}`, true)
  y += 16
  drawGroup('Snowflake', SNOW, 56)
  a += arrow(id, `M${W / 2},${y + 2} V${y + 14}`, true)
  y += 16
  drawGroup('Parallel agent runtimes', RUNTIMES, 52)
  return wrap(id, W, y + 6, a + o, ALT)
}

export function cardOrchSvg(inst, layout) {
  const id = `o${inst || ''}`
  if (layout === 'wide') return wide(id)
  if (layout === 'medium') return medium(id)
  return stacked(id, 330)
}
