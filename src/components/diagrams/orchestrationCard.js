// Agent orchestration card figure. Liam ERD Style A primitives from architectureSvg.js.
// Hub and spoke. GitHub and Snowflake sit together as the top hub. Parallel
// agent runtimes line up on the row below, with spokes from the hub.

import {
  liamPublicArrow,
  liamPublicBegin,
  liamPublicGroup,
  liamPublicLine,
  liamPublicNode,
  liamPublicSvg,
} from './architectureSvg.js'

const ALT =
  'Hub and spoke diagram. GitHub and Snowflake sit together as the shared source of truth. The hub holds open SKILL.md skills, AGENTS.md markdowns, shared operating rules, pull requests and Actions, the desk label index, role guardrails, and daily gold-layer transcripts. Cursor, Grok Bot, OpenAI Codex, Google Antigravity, and Cortex Code load that same pack.'

const GITHUB = [
  { t: ['Open SKILL.md', 'skills'], s: ['GitHub source of truth'], plat: 'github', hero: true },
  { t: ['AGENTS.md', 'markdowns'], s: ['GitHub agent notes'], plat: 'github', hero: false },
  { t: ['Shared operating', 'rules'], s: ['GitHub rules load first'], plat: 'github', hero: false },
  { t: ['Pull requests', 'and Actions'], s: ['GitHub review path'], plat: 'github', hero: false },
]
const SNOW = [
  { t: ['Desk label', 'index'], s: ['Snowflake desk lookup'], plat: 'snowflake', hero: true },
  { t: ['Role to action', 'guardrails'], s: ['Snowflake role limits'], plat: 'snowflake', hero: true },
  { t: ['Daily gold-layer', 'transcripts'], s: ['Snowflake daily load'], plat: 'snowflake', hero: false },
]
const RUNTIMES = [
  { t: 'Cursor', s: ['Projects and agents'], plat: 'cursor', hero: true },
  { t: 'Grok Bot', s: ['COO and desk routing'], plat: 'grokbot', hero: true },
  { t: ['OpenAI', 'Codex'], s: ['same skills and limits'], plat: 'openai', hero: false },
  { t: ['Google', 'Antigravity'], s: ['same skills and limits'], plat: 'google', hero: false },
  { t: ['Cortex', 'Code'], s: ['same skills and limits'], plat: 'snowflake', hero: false },
]

function node(x, y, w, h, item) {
  return liamPublicNode(x, y, w, h, item.t, item.s, {
    hero: item.hero,
    header: item.header,
    platform: item.plat,
    id: Array.isArray(item.t) ? item.t.join(' ') : item.t,
  })
}

function hubHeight(cols, rows, nodeH) {
  return 28 + rows * nodeH + Math.max(0, rows - 1) * 10 + 12
}

function drawHub(x, y, w, cols, nodeH) {
  const items = [...GITHUB, ...SNOW]
  const rows = Math.ceil(items.length / cols)
  const h = hubHeight(cols, rows, nodeH)
  const gap = 10
  const inner = w - 24
  const nw = Math.floor((inner - gap * (cols - 1)) / cols)
  let o = liamPublicGroup(x, y, w, h, 'GitHub and Snowflake hub')
  items.forEach((item, i) => {
    const col = i % cols
    const row = Math.floor(i / cols)
    const rowCount = Math.min(cols, items.length - row * cols)
    const rowSpan = rowCount * nw + gap * (rowCount - 1)
    const rowStart = x + 12 + (inner - rowSpan) / 2
    const nx = rowStart + col * (nw + gap)
    const ny = y + 28 + row * (nodeH + 10)
    o += node(nx, ny, nw, nodeH, item)
  })
  return { o, h, cx: x + w / 2, bottom: y + h }
}

function drawSpokes(hub, runtimes, busY) {
  let a = liamPublicArrow(`M${hub.cx},${hub.bottom + 2} V${busY}`, true)
  if (runtimes.length > 1) {
    a += liamPublicLine(`M${runtimes[0].cx},${busY} H${runtimes[runtimes.length - 1].cx}`)
  }
  runtimes.forEach((item) => {
    a += liamPublicArrow(`M${item.cx},${busY} V${item.top - 3}`, true)
  })
  return a
}

function wide(W) {
  const pad = 8
  const hubW = Math.min(W - 2 * pad, 920)
  const hubX = Math.round((W - hubW) / 2)
  const hubY = 6
  const hub = drawHub(hubX, hubY, hubW, 4, 78)
  const runY = hub.bottom + 52
  const gap = 12
  const rw = Math.floor((W - 2 * pad - gap * 4) / 5)
  const rh = 86
  const placed = RUNTIMES.map((item, i) => {
    const x = pad + i * (rw + gap)
    return { item, x, y: runY, w: rw, h: rh, cx: x + rw / 2, top: runY }
  })
  let o = hub.o
  let a = drawSpokes(hub, placed, hub.bottom + 24)
  placed.forEach((slot) => {
    o += node(slot.x, slot.y, slot.w, slot.h, slot.item)
  })
  return liamPublicSvg(W, runY + rh + 8, ALT, a + o, 'bx-orch-diagram')
}

function medium(W) {
  const pad = 8
  const hub = drawHub(pad, 6, W - 2 * pad, 2, 76)
  const gap = 10
  const top = hub.bottom + 52
  const cols = 3
  const rw = Math.floor((W - 2 * pad - gap * (cols - 1)) / cols)
  const rh = 82
  const placed = RUNTIMES.map((item, i) => {
    const col = i % cols
    const row = Math.floor(i / cols)
    const x = pad + col * (rw + gap)
    const y = top + row * (rh + 28)
    return { item, x, y, w: rw, h: rh, cx: x + rw / 2, top: y, row }
  })
  let o = hub.o
  const first = placed.filter((slot) => slot.row === 0)
  let a = drawSpokes(hub, first, hub.bottom + 24)
  const second = placed.filter((slot) => slot.row === 1)
  if (second.length) {
    const from = first[1] || first[0]
    const bus = second[0].top - 16
    a += liamPublicLine(`M${from.cx},${from.y + from.h + 2} V${bus}`)
    a += liamPublicLine(`M${second[0].cx},${bus} H${second[second.length - 1].cx}`)
    second.forEach((slot) => {
      a += liamPublicArrow(`M${slot.cx},${bus} V${slot.top - 3}`, true)
    })
  }
  placed.forEach((slot) => {
    o += node(slot.x, slot.y, slot.w, slot.h, slot.item)
  })
  const last = placed[placed.length - 1]
  return liamPublicSvg(W, last.y + last.h + 8, ALT, a + o, 'bx-orch-diagram')
}

function stacked(W) {
  const pad = 8
  const inset = 22
  const rail = pad + 6
  const hub = drawHub(pad + inset, 6, W - 2 * pad - inset, 1, 72)
  const y0 = hub.bottom + 16
  const rh = 72
  const gap = 12
  const placed = RUNTIMES.map((item, i) => ({ item, y: y0 + i * (rh + gap) }))
  const lastMid = placed[placed.length - 1].y + rh / 2
  let a = liamPublicLine(`M${hub.cx},${hub.bottom + 2} V${hub.bottom + 10} H${rail} V${lastMid}`)
  placed.forEach((slot) => {
    a += liamPublicArrow(`M${rail},${slot.y + rh / 2} H${pad + inset - 3}`, true)
  })
  let o = hub.o
  placed.forEach((slot) => {
    o += node(pad + inset, slot.y, W - 2 * pad - inset, rh, slot.item)
  })
  const last = placed[placed.length - 1]
  return liamPublicSvg(W, last.y + rh + 8, ALT, a + o, 'bx-orch-diagram')
}

export function cardOrchSvg(inst, layout, width) {
  liamPublicBegin(`o${inst || ''}`)
  const measured = Math.round(width || 0)
  const fallback = typeof window !== 'undefined' ? Math.max(280, Math.round(window.innerWidth - 80)) : layout === 'wide' ? 1060 : layout === 'medium' ? 700 : 330
  const W = Math.max(280, measured >= 280 ? measured : fallback)
  if (W >= 900) return wide(W)
  if (W >= 560) return medium(W)
  return stacked(W)
}
