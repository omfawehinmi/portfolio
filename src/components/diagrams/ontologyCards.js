// OpenMetadata walkthrough figure. Liam ERD Style A primitives from architectureSvg.js.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).
import { ONTOLOGY_COUNTS } from '../../data/ontologyLive.js'
import { liamPublicArrow, liamPublicBegin, liamPublicGroup, liamPublicNode, liamPublicSvg } from './architectureSvg.js'

const OM_WALK_ALT =
  'Walkthrough diagram: household source feeds land in Snowflake, OpenMetadata catalogs each connection, the business glossary names every ontology class and predicate, and agents look terms up through governed read only access.'

const OM_WALK_STEPS = [
  { t: 'Source feeds land', s: 'warehouse tables fill', header: 'Snowflake', platform: 'snowflake', note: 'Household source feeds land in the Snowflake warehouse tables.' },
  { t: 'Catalog connections', s: 'one row per service', hero: true, header: 'OpenMetadata', platform: 'openmetadata', note: 'OpenMetadata catalogs each connected service.' },
  { t: 'Glossary names terms', s: `${ONTOLOGY_COUNTS.classes} classes, ${ONTOLOGY_COUNTS.predicates} predicates`, header: 'Glossary', platform: 'openmetadata', note: 'The business glossary names every ontology class and predicate.' },
  { t: 'Agents read only', s: 'writes denied', header: 'MCP', platform: 'mcp', note: 'Agents look terms up through governed read only access.' },
]

function stepNode(step, i, x, y, w, h) {
  return liamPublicNode(x, y, w, h, step.t, [step.s], {
    id: `om-step-${i + 1}`,
    hero: !!step.hero,
    header: step.header,
    platform: step.platform,
    noteTitle: step.t,
    noteText: step.note,
  })
}

export function cardOmWalkSvg(inst, layout, width) {
  liamPublicBegin(`omw${inst || ''}`)
  const W = Math.max(280, Math.round(width || (layout === 'wide' ? 1060 : layout === 'medium' ? 620 : 330)))
  if (W >= 660) {
    const pad = 8
    const gap = W >= 900 ? 16 : 10
    const cw = (W - 2 * pad - 3 * gap) / 4
    const top = 6
    const gh = W >= 900 ? 142 : 126
    let o = ''
    let a = ''
    OM_WALK_STEPS.forEach((step, i) => {
      const x = pad + i * (cw + gap)
      o += liamPublicGroup(x, top, cw, gh, `Step ${i + 1}`)
      o += stepNode(step, i, x + 8, top + 28, cw - 16, gh - 38)
      if (i < OM_WALK_STEPS.length - 1) a += liamPublicArrow(`M${x + cw + 2},${top + gh / 2} H${x + cw + gap - 3}`, !!OM_WALK_STEPS[i + 1].hero)
    })
    return liamPublicSvg(W, top + gh + 6, OM_WALK_ALT, a + o, 'bx-om-diagram')
  }
  if (W >= 480) {
    const pad = 8
    const gapX = 18
    const gapY = 18
    const cw = Math.floor((W - 2 * pad - gapX) / 2)
    const gh = 110
    const top = 6
    const row2 = top + gh + gapY
    let o = ''
    let a = ''
    OM_WALK_STEPS.forEach((step, i) => {
      const col = i % 2
      const row = Math.floor(i / 2)
      const x = pad + col * (cw + gapX)
      const y = row === 0 ? top : row2
      o += liamPublicGroup(x, y, cw, gh, `Step ${i + 1}`)
      o += stepNode(step, i, x + 10, y + 26, cw - 20, 74)
    })
    a += liamPublicArrow(`M${pad + cw + 2},${top + gh / 2} H${pad + cw + gapX - 3}`, true)
    const midY = top + gh + gapY / 2
    a += liamPublicArrow(`M${pad + cw + gapX + cw / 2},${top + gh + 2} V${midY} H${pad + cw / 2} V${row2 - 3}`, false)
    a += liamPublicArrow(`M${pad + cw + 2},${row2 + gh / 2} H${pad + cw + gapX - 3}`, false)
    return liamPublicSvg(W, row2 + gh + 6, OM_WALK_ALT, a + o, 'bx-om-diagram')
  }
  const pad = 8
  const iw = W - 16
  let o = ''
  let a = ''
  let y = 4
  OM_WALK_STEPS.forEach((step, i) => {
    o += liamPublicGroup(pad, y, iw, 118, `Step ${i + 1}`)
    o += stepNode(step, i, pad + 10, y + 28, iw - 20, 80)
    if (i < OM_WALK_STEPS.length - 1) a += liamPublicArrow(`M${W / 2},${y + 120} V${y + 132}`, !!OM_WALK_STEPS[i + 1].hero)
    y += 136
  })
  return liamPublicSvg(W, y, OM_WALK_ALT, a + o, 'bx-om-diagram')
}
