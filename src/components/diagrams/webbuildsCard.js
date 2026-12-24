// Web and application builds card figure. Sibling "Liam" style.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).
// Labels stay generic. No brand names, hostnames, or account ids.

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
  'Diagram: two public sites, a financial services firm site and a data and AI consultancy site, plus contact APIs. Route 53 and ACM certificates sit in front of CloudFront. Private release buckets use origin access control. Staging flips first. Production waits for a manual promote. Contact APIs run on App Runner from images in ECR, write to DynamoDB, and send mail through SES. A Fargate task definition remains unused by any workflow.'

function stacked(id, W) {
  const pad = 6
  const iw = W - 2 * pad
  const rows = [
    { t: 'Two public sites', s: 'firm site and consultancy site', hero: true },
    { t: 'Route 53, ACM, CloudFront', s: 'S3 origins, staging then prod', hero: true },
    { t: 'Promote and App Runner APIs', s: 'DynamoDB, SES, ECR images', hero: true },
  ]
  const rowH = 42
  const gap = 10
  let o = ''
  let a = ''
  rows.forEach((row, i) => {
    const y = 4 + i * (rowH + gap)
    o += node(id, pad, y, iw, rowH, row.t, [row.s], row.hero)
    if (i < rows.length - 1) a += arrow(id, `M${W / 2},${y + rowH + 1} V${y + rowH + gap - 2}`)
  })
  const H = 4 + rows.length * rowH + (rows.length - 1) * gap + 4
  return wrap(id, W, H, a + o, ALT, 'bx-web-diagram')
}

function medium(id) {
  const W = 700
  const pad = 8
  const gap = 14
  const cw = (W - 2 * pad - 2 * gap) / 3
  const top = 4
  const gh = 156
  const H = top + gh + 4
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap)]
  let o = ''
  let a = ''
  const cols = [
    {
      label: 'Public sites',
      a: ['Financial services', 'firm site'],
      as: ['static frontend'],
      b: ['Data and AI', 'consultancy site'],
      bs: ['static frontend'],
    },
    {
      label: 'Edge and origins',
      a: ['CloudFront staging', 'and production'],
      as: ['Route 53 and ACM'],
      b: ['S3 release origins', 'with access control'],
      bs: ['versioning on'],
    },
    {
      label: 'Delivery',
      a: ['Staging release', 'on main'],
      as: ['then a site smoke'],
      b: ['Manual prod', 'promote'],
      bs: ['App Runner APIs'],
    },
  ]
  cols.forEach((col, i) => {
    o += group(xs[i], top, cw, gh, col.label)
    o += node(id, xs[i] + 8, top + 26, cw - 16, 56, col.a, col.as, true)
    a += arrow(id, `M${xs[i] + cw / 2},${top + 82} V${top + 94}`)
    o += node(id, xs[i] + 8, top + 94, cw - 16, 54, col.b, col.bs, false)
  })
  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 2},${my} H${xs[1] - 3}`)
  a += arrow(id, `M${xs[1] + cw + 2},${my} H${xs[2] - 3}`)
  return wrap(id, W, H, a + o, ALT, 'bx-web-diagram')
}

function wide(id) {
  const W = 1060
  const pad = 8
  const gap = 16
  const cw = (W - 2 * pad - 3 * gap) / 4
  const top = 6
  const gh = 190
  const H = top + gh + 6
  const xs = [pad, pad + cw + gap, pad + 2 * (cw + gap), pad + 3 * (cw + gap)]
  let o = ''
  let a = ''
  o += group(xs[0], top, cw, gh, 'Public sites')
  o += node(id, xs[0] + 10, top + 28, cw - 20, 72, ['Financial services', 'firm site'], ['static pages', 'contact API'], true)
  a += arrow(id, `M${xs[0] + cw / 2},${top + 100} V${top + 110}`)
  o += node(id, xs[0] + 10, top + 110, cw - 20, 72, ['Data and AI', 'consultancy site'], ['static pages', 'contact API'], true)

  o += group(xs[1], top, cw, gh, 'Edge')
  o += node(id, xs[1] + 10, top + 28, cw - 20, 72, ['Route 53 aliases'], ['existing public zones', 'no health checks'], true)
  a += arrow(id, `M${xs[1] + cw / 2},${top + 100} V${top + 110}`)
  o += node(id, xs[1] + 10, top + 110, cw - 20, 72, ['ACM and CloudFront'], ['DNS validation', 'staging and prod'], true)

  o += group(xs[2], top, cw, gh, 'Origins')
  o += node(id, xs[2] + 10, top + 28, cw - 20, 72, ['S3 release buckets'], ['versioning, lifecycle', 'origin access control'], false)
  a += arrow(id, `M${xs[2] + cw / 2},${top + 100} V${top + 110}`)
  o += node(id, xs[2] + 10, top + 110, cw - 20, 72, ['SSM release pointers'], ['GitHub OIDC roles', 'no stored keys'], false)

  o += group(xs[3], top, cw, gh, 'Delivery and APIs')
  o += node(id, xs[3] + 10, top + 28, cw - 20, 72, ['Staging on main'], ['immutable release', 'then smoke'], true)
  a += arrow(id, `M${xs[3] + cw / 2},${top + 100} V${top + 110}`)
  o += node(id, xs[3] + 10, top + 110, cw - 20, 72, ['Manual prod promote'], ['App Runner, DynamoDB', 'SES mail, ECR images'], true)

  const my = top + gh / 2
  a += arrow(id, `M${xs[0] + cw + 3},${my} H${xs[1] - 4}`)
  a += arrow(id, `M${xs[1] + cw + 3},${my} H${xs[2] - 4}`)
  a += arrow(id, `M${xs[2] + cw + 3},${my} H${xs[3] - 4}`)
  return wrap(id, W, H, a + o, ALT, 'bx-web-diagram')
}

export function cardWebBuildsSvg(inst, layout) {
  const id = `w${inst || ''}`
  if (layout === 'wide') return wide(id)
  if (layout === 'medium') return medium(id)
  return stacked(id, 330)
}
