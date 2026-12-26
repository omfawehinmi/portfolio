import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'e2e', 'package.json'));
const { chromium } = require('playwright');
const AxeBuilder = require('@axe-core/playwright').default;

const outDir = process.argv[2];
const bases = [
  { name: 'public', url: 'http://127.0.0.1:5184' },
  { name: 'preview-5180', url: 'http://127.0.0.1:5180' },
];
const viewports = [
  { name: '1440', width: 1440, height: 900 },
  { name: '1280', width: 1280, height: 800 },
  { name: '768', width: 768, height: 1024 },
  { name: '390', width: 390, height: 844 },
  { name: '375', width: 375, height: 812 },
];

function relLuminance(rgb) {
  const parts = rgb.map((value) => {
    const channel = value / 255;
    return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2];
}

function contrast(a, b) {
  const l1 = relLuminance(a);
  const l2 = relLuminance(b);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

function parseRgb(value) {
  const match = String(value).match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
  return match ? [Number(match[1]), Number(match[2]), Number(match[3])] : null;
}

fs.mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch();
const report = { bases: {} };

for (const base of bases) {
  report.bases[base.name] = {};
  for (const vp of viewports) {
    const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
    const page = await context.newPage();
    const issues = [];
    await page.goto(`${base.url}/#project-webbuilds`, { waitUntil: 'networkidle' });
    await page.waitForSelector('#project-webbuilds');
    await page.locator('#project-webbuilds').scrollIntoViewIfNeeded();
    await page.waitForTimeout(400);

    const metrics = await page.evaluate(() => {
      const card = document.querySelector('#project-webbuilds');
      const title = card.querySelector('.bx-h2');
      const body = card.querySelector('.project-tile__outcome');
      const svg = card.querySelector('svg');
      const cardRect = card.getBoundingClientRect();
      const svgRect = svg ? svg.getBoundingClientRect() : null;
      const tiles = [...document.querySelectorAll('#projects .bx-tile, #projects .bx-lead')].map((el) => el.id);
      const text = card.innerText;
      const overflowX = card.scrollWidth - card.clientWidth;
      const svgOverflow = svgRect
        ? svgRect.right > cardRect.right + 1 || svgRect.left < cardRect.left - 1 || svgRect.bottom > cardRect.bottom + 1
        : true;
      const pills = card.querySelectorAll('.bx-pill, .pill, [class*="badge"]').length;
      const visibleLead = (() => {
        const clone = body.cloneNode(true);
        const range = document.createRange();
        range.selectNodeContents(body);
        const full = body.textContent || '';
        const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
        let node = walker.nextNode();
        let shown = '';
        while (node) {
          shown += node.textContent;
          node = walker.nextNode();
        }
        const rects = range.getClientRects();
        const lineTops = [...new Set([...rects].map((rect) => Math.round(rect.top)))];
        return { full, lineCount: lineTops.length, height: body.getBoundingClientRect().height, scrollHeight: body.scrollHeight };
      })();
      const styleTitle = getComputedStyle(title);
      const styleBody = getComputedStyle(body);
      const styleCard = getComputedStyle(card);
      const children = [...card.children];
      const contentBottom = Math.max(...children.map((child) => child.getBoundingClientRect().bottom));
      const deadSpace = cardRect.height > 0 ? Math.max(0, cardRect.bottom - contentBottom) / cardRect.height : 1;
      return {
        width: cardRect.width,
        height: cardRect.height,
        overflowX,
        svgOverflow,
        svgHeight: svgRect ? svgRect.height : 0,
        svgWidth: svgRect ? svgRect.width : 0,
        pills,
        text,
        tiles,
        deadSpace,
        titleColor: styleTitle.color,
        bodyColor: styleBody.color,
        cardBg: styleCard.backgroundColor,
        titleFont: styleTitle.fontFamily,
        bodyFont: styleBody.fontFamily,
        leadWords: (body.textContent || '').trim().split(/\s+/).filter(Boolean).length,
        leadClipped: visibleLead.scrollHeight > visibleLead.height + 2,
        leadText: visibleLead.full,
      };
    });

    const titleRgb = parseRgb(metrics.titleColor);
    const bodyRgb = parseRgb(metrics.bodyColor);
    const bgRgb = parseRgb(metrics.cardBg) || [255, 255, 255];
    const titleContrast = titleRgb ? contrast(titleRgb, bgRgb) : 0;
    const bodyContrast = bodyRgb ? contrast(bodyRgb, bgRgb) : 0;

    if (metrics.overflowX > 1) issues.push(`card overflow-x ${metrics.overflowX}`);
    if (metrics.svgOverflow) issues.push('diagram overflows the card');
    if (metrics.height > 520) {
      issues.push(`card height ${metrics.height.toFixed(1)} exceeds 520`);
    }
    if (bodyContrast < 4.5) issues.push(`body contrast ${bodyContrast.toFixed(2)}`);
    if (titleContrast < 4.5) issues.push(`title contrast ${titleContrast.toFixed(2)}`);
    if (metrics.pills) issues.push(`pill or badge count ${metrics.pills}`);
    if (/\b[a-z]+_[a-z0-9_]+\b/.test(metrics.text)) issues.push('snake_case in visible card text');
    if (/myorglab|soffinancial|courtland|sendra/i.test(metrics.text)) issues.push('brand name in visible card text');
    if (!metrics.text.includes('Web and application builds')) issues.push('missing card title');
    if (!metrics.text.includes('Delivery:')) issues.push('missing Delivery line');
    if (!metrics.text.includes('Caveats:')) issues.push('missing Caveats line');
    if (metrics.leadClipped) issues.push('lead clamp hides Delivery or Caveats');
    if (!metrics.leadText.includes('manual gate') || !metrics.leadText.includes('Caveats:')) {
      issues.push('lead missing Delivery or Caveats');
    }
    if (metrics.tiles[0] !== 'project-openmetadata') issues.push(`ontology not first: ${metrics.tiles[0]}`);
    if (metrics.tiles[metrics.tiles.length - 1] !== 'project-webbuilds') {
      issues.push(`card not last: ${metrics.tiles[metrics.tiles.length - 1]}`);
    }
    const ontology = base.name === 'preview-5180'
      ? ['project-openmetadata', 'project-knowledge', 'project-azuregraph', 'project-transfer']
      : ['project-openmetadata', 'project-knowledge', 'project-graphrag', 'project-chatui'];
    if (ontology.some((id, index) => metrics.tiles[index] !== id)) issues.push('ontology order changed');

    const axe = await new AxeBuilder({ page }).include('#project-webbuilds').analyze();
    const serious = axe.violations.filter((item) => item.impact === 'serious' || item.impact === 'critical');
    if (serious.length) issues.push(`axe ${serious.map((item) => item.id).join(', ')}`);

    const shot = path.join(outDir, `${base.name}-${vp.name}.png`);
    await page.locator('#project-webbuilds').screenshot({ path: shot });

    report.bases[base.name][vp.name] = {
      issues,
      metrics: {
        width: metrics.width,
        height: metrics.height,
        leadWords: metrics.leadWords,
        deadSpace: metrics.deadSpace,
        svgHeight: metrics.svgHeight,
        svgWidth: metrics.svgWidth,
        titleContrast,
        bodyContrast,
        tiles: metrics.tiles,
      },
      shot,
    };
    await context.close();
  }
}

await browser.close();
const reportPath = path.join(outDir, 'layout-report.json');
fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
const failed = [];
for (const [base, views] of Object.entries(report.bases)) {
  for (const [vp, result] of Object.entries(views)) {
    if (result.issues.length) failed.push(`${base} ${vp}: ${result.issues.join('; ')}`);
  }
}
if (failed.length) {
  console.error(failed.join('\n'));
  process.exit(1);
}
console.log(`qa ok ${reportPath}`);
