import { chromium } from '@playwright/test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'

const BASE = process.env.QA_BASE || 'http://127.0.0.1:5175'
const OUT = process.env.QA_OUT || path.join(process.cwd(), 'qa-artifacts', 'ontology-cards')
const TAG = process.env.QA_TAG || 'locked'
const IDS = ['openmetadata', 'knowledge', 'graphragazure', 'orchestration']
const TITLES = ['OpenMetadata & Business Glossary', 'Knowledge Graph', 'Azure GraphRAG', 'Agent Orchestration']
const WIDTHS = [
  { width: 1440, height: 900 },
  { width: 1280, height: 800 },
  { width: 768, height: 1024 },
  { width: 390, height: 844 },
  { width: 375, height: 812 },
]
const SHOTS = new Set([1440, 768, 390])

fs.mkdirSync(OUT, { recursive: true })
const browser = await chromium.launch()
const report = { base: BASE, widths: {}, errors: [] }

try {
  for (const vp of WIDTHS) {
    const page = await browser.newPage({ viewport: vp, reducedMotion: 'reduce' })
    page.on('pageerror', (error) => report.errors.push(`${vp.width}: ${error.message}`))
    await page.goto(BASE, { waitUntil: 'networkidle' })
    await page.evaluate(() => document.fonts.ready)
    await page.locator('#project-orchestration svg').first().waitFor()
    await page.locator('#project-graphragazure .bx-azure-arch').first().waitFor()
    await page.locator('#project-openmetadata .bx-om-diagram').waitFor()
    assert.equal(await page.locator('body').isVisible(), true, `${vp.width}: body hidden`)

    const order = await page.evaluate(() => {
      const grid = document.querySelector('#projects .bx-grid')
      const out = []
      for (const el of grid.children) {
        if (el.classList.contains('bx-layer-head')) break
        if (el.matches('article')) out.push({ id: el.id.replace('project-', ''), title: el.querySelector('.bx-h2').textContent.trim() })
      }
      return out
    })
    assert.deepEqual(order.map((item) => item.id), IDS, `${vp.width}: order`)
    assert.deepEqual(order.map((item) => item.title), TITLES, `${vp.width}: titles`)
    assert.equal(await page.locator('#project-chatui, #project-graphrag, [data-testid="chat-ui-open"]').count(), 0)
    const titles = await page.locator('#projects .bx-h2').allTextContents()
    assert.ok(!titles.some((title) => /transfer learning|chat ui/i.test(title)), `${vp.width}: removed card rendered`)

    await page.addStyleTag({ content: '.header, .nav, .nav__menu, .scrollup { visibility: hidden !important; pointer-events: none !important; }' })
    const cards = {}
    for (const id of IDS) {
      const card = page.locator(`#project-${id}`)
      await card.evaluate((node) => window.scrollTo(0, Math.max(0, node.getBoundingClientRect().top + window.scrollY - 64)))
      await page.waitForTimeout(150)
      if (SHOTS.has(vp.width)) await card.screenshot({ path: path.join(OUT, `${TAG}-${id}-${vp.width}.png`) })
      cards[id] = await card.evaluate((node) => {
        const r = node.getBoundingClientRect()
        const visible = (el) => {
          const b = el.getBoundingClientRect()
          return b.width > 0 && b.height > 0 && !el.closest('[hidden], .bx-azure-desc')
        }
        const bands = [...node.querySelectorAll('h3,h4,h5,p,button,input,select,figure,svg,table,ul,li,.bx-conn-detail,.bx-kg-detail')]
          .filter(visible)
          .map((el) => {
            const b = el.getBoundingClientRect()
            return [Math.max(r.top, b.top), Math.min(r.bottom, b.bottom)]
          })
          .filter(([a, b]) => b > a)
          .sort((a, b) => a[0] - b[0])
        let occupied = 0
        let end = r.top
        for (const [a, b] of bands) {
          occupied += Math.max(0, b - Math.max(a, end))
          end = Math.max(end, b)
        }
        const texts = [...node.querySelectorAll('svg.bx-arch text')].filter(visible)
        const clipping = texts
          .filter((el) => {
            const b = el.getBoundingClientRect()
            const s = el.ownerSVGElement.getBoundingClientRect()
            return b.left < s.left - 2 || b.right > s.right + 2 || b.top < s.top - 2 || b.bottom > s.bottom + 2
          })
          .map((el) => el.textContent)
        const spill = texts
          .filter((el) => {
            const face = el.closest('.nd')?.querySelector('.nd-face rect')
            if (!face) return false
            const b = el.getBoundingClientRect()
            const f = face.getBoundingClientRect()
            return b.left < f.left - 1 || b.right > f.right + 1 || b.top < f.top - 3 || b.bottom > f.bottom + 3
          })
          .map((el) => el.textContent)
        const outside = [...node.querySelectorAll('h3,h4,h5,p,li,button,input,svg,img')]
          .filter(visible)
          .filter((el) => {
            const b = el.getBoundingClientRect()
            return b.left < r.left - 1 || b.right > r.right + 1
          })
          .map((el) => el.className?.baseVal ?? el.className)
        const clone = node.cloneNode(true)
        clone.querySelectorAll('code,[hidden],.bx-azure-desc,title').forEach((el) => el.remove())
        const snake = clone.textContent.match(/\b[a-z]+_[a-z0-9_]+\b/g) || []
        const minFont = Math.min(...texts.map((el) => parseFloat(getComputedStyle(el).fontSize)))
        const broken = [...node.querySelectorAll('img')].filter((img) => !img.complete || !img.naturalWidth).length
        return {
          height: Math.round(r.height),
          width: Math.round(r.width),
          deadVoid: Number((1 - occupied / r.height).toFixed(3)),
          minFont,
          clipping,
          spill,
          outside,
          snake,
          broken,
          badges: node.querySelectorAll('.nd-plat, .bx-conn-card__icon img, .bx-kg-logo').length,
          nodes: node.querySelectorAll('.nd').length,
        }
      })
    }

    // OpenMetadata: mouse and keyboard selection, walkthrough popover.
    const om = page.locator('#project-openmetadata')
    const conns = om.locator('.bx-conn-card')
    await conns.nth(3).click()
    assert.match(await om.locator('.bx-conn-detail h5').innerText(), /Airflow/)
    assert.equal(await om.locator('.bx-node-pop').count(), 1)
    await conns.nth(1).focus()
    await page.keyboard.press('Enter')
    assert.match(await om.locator('.bx-conn-detail h5').innerText(), /Dev Snowflake/)
    await om.locator('.bx-om-diagram .nd').first().click()
    assert.match(await om.locator('.bx-node-pop').innerText(), /Source feeds land/)
    assert.equal(await om.evaluate((node) => node.classList.contains('is-expanded')), false)
    await page.keyboard.press('Escape')

    // Knowledge Graph: selection, keyboard, search.
    const kg = page.locator('#project-knowledge')
    await kg.locator('.bx-kg-svgnode[aria-label="Account"]').click()
    assert.match(await kg.locator('.bx-kg-detail').innerText(), /posted to/)
    if (vp.width === 1440 || vp.width === 390) {
      await kg.locator('.bx-kg-svgnode[aria-label="Account"]').scrollIntoViewIfNeeded()
      await page.screenshot({ path: path.join(OUT, `${TAG}-knowledge-click-${vp.width}.png`) })
    }
    await kg.locator('.bx-kg-svgnode[aria-label="Video"]').focus()
    await page.keyboard.press('Enter')
    assert.match(await kg.locator('.bx-kg-detail').innerText(), /has video/)
    await page.keyboard.press('Escape')
    await kg.locator('input[type="search"]').fill('zzzz')
    assert.match(await kg.locator('.bx-kg-detail').innerText(), /No class matches/)
    await kg.locator('input[type="search"]').fill('')

    // Azure GraphRAG and Agent Orchestration popovers.
    const az = page.locator('#project-graphragazure')
    await az.locator('.bx-azure-arch:visible .nd').nth(2).click()
    assert.match(await az.locator('.bx-node-pop').innerText(), /Neo4j on Container Apps/)
    await page.keyboard.press('Escape')
    await az.getByRole('button', { name: 'Show more' }).click()
    await az.locator('.bx-azure-arch.bx-f-diagram--large').waitFor()
    await az.getByRole('button', { name: 'Show less' }).click()
    const orch = page.locator('#project-orchestration')
    await orch.locator('.nd.has-note').first().click()
    assert.equal(await orch.locator('.bx-node-pop').count(), 1)

    const layout = await page.evaluate(() => {
      const grid = document.querySelector('#projects .bx-grid').getBoundingClientRect()
      const all = [...document.querySelectorAll('#projects .bx-grid > article')].map((el) => ({ id: el.id, r: el.getBoundingClientRect() }))
      const imbalance = []
      all.forEach((a, i) => all.slice(i + 1).forEach((b) => {
        if (Math.abs(a.r.top - b.r.top) < 3 && Math.max(a.r.height, b.r.height) / Math.min(a.r.height, b.r.height) > 2) imbalance.push([a.id, b.id])
      }))
      const rail = document.querySelector('.bx-rail__list')
      return {
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        gridWidth: Math.round(grid.width),
        imbalance,
        rail: rail ? { height: Math.round(rail.getBoundingClientRect().height), chars: rail.innerText.trim().length } : null,
      }
    })
    report.widths[vp.width] = { order, cards, ...layout }
    await page.close()
  }
} finally {
  await browser.close()
  fs.writeFileSync(path.join(OUT, `${TAG}-qa.json`), JSON.stringify(report, null, 2))
}

for (const [width, result] of Object.entries(report.widths)) {
  assert.ok(result.overflow <= 1, `${width}: viewport overflow ${result.overflow}`)
  assert.deepEqual(result.imbalance, [], `${width}: sibling height imbalance`)
  if (result.rail) assert.ok(result.rail.height <= 400 || result.rail.chars >= 150, `${width}: underfilled side rail`)
  for (const [id, card] of Object.entries(result.cards)) {
    const at = `${width}/${id}`
    assert.ok(Math.abs(card.width - result.gridWidth) < 3, `${at}: not full width`)
    assert.ok(card.height <= 240 || card.deadVoid <= 0.35, `${at}: dead void ${card.deadVoid}`)
    assert.deepEqual(card.clipping, [], `${at}: SVG clipping`)
    assert.deepEqual(card.spill, [], `${at}: label spills out of node`)
    assert.deepEqual(card.outside, [], `${at}: content outside card`)
    assert.deepEqual(card.snake, [], `${at}: raw identifiers`)
    assert.equal(card.broken, 0, `${at}: broken icon`)
    assert.ok(card.badges > 0 && card.nodes > 0, `${at}: missing Style A nodes or badges`)
    assert.ok(card.minFont >= 12, `${at}: min font ${card.minFont}`)
  }
}
assert.deepEqual(report.errors, [])
console.log(`Ontology visual and interaction checks passed at ${WIDTHS.map((vp) => vp.width).join(', ')}px.`)
