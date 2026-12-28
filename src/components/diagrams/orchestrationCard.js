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

function hubHeight(rows, nodeH) {
  return 54 + rows * nodeH + Math.max(0, rows - 1) * 10 + 14
}

function drawHub(x, y, w, cols, nodeH) {
  const twoSide = cols >= 4
  const gap = 10
  if (twoSide) {
    const innerPad = 14
    const colGap = 20
    const halfW = Math.floor((w - innerPad * 2 - colGap) / 2)
    const nw = Math.floor((halfW - gap) / 2)
    const rows = 2
    const h = hubHeight(rows, nodeH)
    let o = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="#f4fbf7" stroke="#12b76a" stroke-width="1.6" stroke-dasharray="5 4"/>`
    o += `<text x="${x + w / 2}" y="${y + 18}" text-anchor="middle" dominant-baseline="middle" font-family="Poppins, sans-serif" font-size="12" font-weight="600" letter-spacing="0.5" fill="#0f7a4c">CENTRAL HUB · GITHUB AND SNOWFLAKE HUB</text>`
    const leftX = x + innerPad
    const rightX = leftX + halfW + colGap
    const subY = y + 36
    o += `<text x="${leftX}" y="${subY}" text-anchor="start" dominant-baseline="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" font-weight="600" fill="#5b6472">GITHUB · SKILLS, RULES &amp; PRS</text>`
    o += `<text x="${rightX}" y="${subY}" text-anchor="start" dominant-baseline="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" font-weight="600" fill="#5b6472">SNOWFLAKE · INDEX, GUARDRAILS &amp; LOGS</text>`
    o += `<line x1="${leftX + halfW + colGap / 2}" y1="${y + 30}" x2="${leftX + halfW + colGap / 2}" y2="${y + h - 12}" stroke="#c9e9d7" stroke-width="1.2" stroke-dasharray="3 3"/>`
    GITHUB.forEach((item, i) => {
      const col = i % 2
      const row = Math.floor(i / 2)
      o += node(leftX + col * (nw + gap), y + 48 + row * (nodeH + 10), nw, nodeH, item)
    })
    SNOW.forEach((item, i) => {
      const col = i % 2
      const row = Math.floor(i / 2)
      const sw = row === 1 ? halfW : nw
      o += node(rightX + (row === 1 ? 0 : col * (nw + gap)), y + 48 + row * (nodeH + 10), sw, nodeH, item)
    })
    return { o, h, cx: x + w / 2, bottom: y + h }
  }
  const items = [...GITHUB, ...SNOW]
  const rows = Math.ceil(items.length / cols)
  const h = 28 + rows * nodeH + Math.max(0, rows - 1) * 10 + 12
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

function drawSpokes(hub, runtimes, busY, radial = false) {
  if (radial) {
    const anchorY = hub.bottom + 14
    let a = `<circle cx="${hub.cx}" cy="${anchorY}" r="5.5" fill="#12b76a" stroke="#ffffff" stroke-width="2"/>`
    a += liamPublicLine(`M${hub.cx},${hub.bottom} V${anchorY - 5}`)
    runtimes.forEach((item) => {
      const dx = item.cx - hub.cx
      const c1x = hub.cx + dx * 0.45
      const c1y = anchorY + 12
      const c2x = item.cx
      const c2y = item.top - 30
      a += liamPublicArrow(`M${hub.cx},${anchorY + 5} C${c1x},${c1y} ${c2x},${c2y} ${item.cx},${item.top - 4}`, true)
    })
    return a
  }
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
  const hubW = Math.min(W - 2 * pad, 860)
  const hubX = Math.round((W - hubW) / 2)
  const hubY = 6
  const hub = drawHub(hubX, hubY, hubW, 4, 74)
  const spokeGroupY = hub.bottom + 56
  const gap = 12
  const innerPad = 12
  const rw = Math.floor((W - 2 * pad - innerPad * 2 - gap * 4) / 5)
  const rh = 84
  const runY = spokeGroupY + 14
  const spokeGroupH = 14 + rh + 34
  const placed = RUNTIMES.map((item, i) => {
    const x = pad + innerPad + i * (rw + gap)
    return { item, x, y: runY, w: rw, h: rh, cx: x + rw / 2, top: runY }
  })
  let o = hub.o
  o += `<rect x="${pad}" y="${spokeGroupY}" width="${W - 2 * pad}" height="${spokeGroupH}" rx="10" fill="none" stroke="#e2e5eb" stroke-width="1" stroke-dasharray="4 3"/>`
  o += `<text x="${W / 2}" y="${runY + rh + 20}" text-anchor="middle" dominant-baseline="middle" font-family="Poppins, sans-serif" font-size="11.5" font-weight="500" letter-spacing="0.4" fill="#5b6472">SPOKES · 5 AGENT RUNTIMES LOADING THE SAME HUB PACK</text>`
  let a = drawSpokes(hub, placed, hub.bottom + 28, true)
  placed.forEach((slot) => {
    o += node(slot.x, slot.y, slot.w, slot.h, slot.item)
  })
  return liamPublicSvg(W, spokeGroupY + spokeGroupH + 8, ALT, a + o, 'bx-orch-diagram')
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
