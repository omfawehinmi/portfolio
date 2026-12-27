import { chromium } from '@playwright/test'
import fs from 'node:fs'
import path from 'node:path'

const BASE = process.env.QA_BASE || 'http://127.0.0.1:5192'
const OUT = process.env.QA_OUT || path.join(process.cwd(), 'qa-artifacts', 'ontology-cards')
const TAG = process.env.QA_TAG || 'before'
const WIDTHS = [
  { name: '1440', width: 1440, height: 900 },
  { name: '768', width: 768, height: 1024 },
  { name: '390', width: 390, height: 844 },
]
const CARDS = ['openmetadata', 'knowledge', 'graphragazure']

fs.mkdirSync(OUT, { recursive: true })

const browser = await chromium.launch()
const report = { base: BASE, tag: TAG, widths: {} }

for (const vp of WIDTHS) {
  const page = await browser.newPage({ viewport: { width: vp.width, height: vp.height } })
  await page.goto(`${BASE}/#projects`, { waitUntil: 'networkidle' })
  await page.waitForSelector('#project-openmetadata')
  await page.addStyleTag({
    content: '.header, .nav, .nav__menu, .scrollup { visibility: hidden !important; pointer-events: none !important; }',
  })
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  const cards = {}
  for (const id of CARDS) {
    const el = page.locator(`#project-${id}`)
    await el.evaluate((node) => {
      const top = node.getBoundingClientRect().top + window.scrollY - 64
      window.scrollTo(0, Math.max(0, top))
    })
    await page.waitForTimeout(200)
    const box = await el.boundingBox()
    const file = path.join(OUT, `${TAG}-${id}-${vp.name}.png`)
    await el.screenshot({ path: file })
    const density = await el.evaluate((node) => {
      const rect = node.getBoundingClientRect()
      const texts = [...node.querySelectorAll('h3, h4, p, li, button, figcaption, text, span, strong')]
      const filled = texts.reduce((sum, item) => {
        const r = item.getBoundingClientRect()
        return sum + Math.max(0, r.width) * Math.max(0, r.height)
      }, 0)
      const area = Math.max(1, rect.width * rect.height)
      const emptyRatio = Math.max(0, 1 - Math.min(1, filled / area))
      const minFont = Math.min(
        ...[...node.querySelectorAll('text, p, span, h3, h4, button, figcaption, strong')]
          .map((item) => parseFloat(getComputedStyle(item).fontSize))
          .filter((n) => Number.isFinite(n) && n > 0),
      )
      const snake = (node.innerText.match(/\b[a-z]+_[a-z0-9_]+\b/g) || []).filter((token) => token !== 'kg_api')
      return {
        height: Math.round(rect.height),
        width: Math.round(rect.width),
        emptyRatio: Number(emptyRatio.toFixed(3)),
        minFont,
        snake,
        text: node.innerText.slice(0, 1200),
      }
    })
    cards[id] = { file, box, density }
  }
  if (vp.name === '1440') {
    const airflow = page.locator('#project-openmetadata .bx-conn-card').nth(2)
    await airflow.click()
    await page.waitForTimeout(200)
    const detail = await page.locator('#project-openmetadata .bx-conn-detail').innerText()
    await page.locator('#project-openmetadata').screenshot({ path: path.join(OUT, `${TAG}-openmetadata-airflow-1440.png`) })
    report.connectionClick = { detail }
  }
  const webbuilds = await page.locator('#project-webbuilds').count()
  report.widths[vp.name] = { overflow, cards, webbuilds }
  await page.close()
}

await browser.close()
fs.writeFileSync(path.join(OUT, `${TAG}-layout.json`), JSON.stringify(report, null, 2))
console.log(JSON.stringify({ tag: TAG, out: OUT, overflow: Object.fromEntries(Object.entries(report.widths).map(([k, v]) => [k, v.overflow])) }, null, 2))
