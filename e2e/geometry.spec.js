// DOM geometry checks for project tile media and open-dialog figures.
// Same-row media must share a height, sit in the center of their frame,
// keep the intended aspect, and stay inside the tile and the viewport.
const { test, expect, openRoute } = require('./fixtures');

const TOL = 2;
const ASPECT_TOL = 0.02;

function formatIssues(issues) {
  return issues
    .map((item) => {
      const bits = [item.type, item.title || '', item.detail || '']
        .filter(Boolean)
        .join(' | ');
      return bits;
    })
    .join('\n');
}

async function collectClosedIssues(page) {
  return page.evaluate(({ TOL, ASPECT_TOL }) => {
    const issues = [];
    const vw = document.documentElement.clientWidth;
    const tiles = [...document.querySelectorAll('.bx-tile, .bx-feat-block')];

    const records = tiles.map((tile, index) => {
      const media = tile.querySelector('.bx-media, .bx-fig');
      const inner = media
        ? media.querySelector('img, svg, .bx-svg')
        : null;
      const titleEl = tile.querySelector('.bx-h1, .bx-h2, .bx-h3, .bx-kicker');
      const title = (titleEl && titleEl.textContent.trim()) || `tile-${index}`;
      const tr = tile.getBoundingClientRect();
      const mr = media ? media.getBoundingClientRect() : null;
      const ir = inner ? inner.getBoundingClientRect() : null;
      return { tile, media, inner, title, tr, mr, ir };
    });

    const used = new Set();
    const withMedia = records.filter((row) => row.mr);
    for (let i = 0; i < withMedia.length; i += 1) {
      if (used.has(i)) continue;
      const group = [withMedia[i]];
      used.add(i);
      for (let j = i + 1; j < withMedia.length; j += 1) {
        if (used.has(j)) continue;
        if (Math.abs(withMedia[j].mr.top - withMedia[i].mr.top) <= TOL) {
          group.push(withMedia[j]);
          used.add(j);
        }
      }
      if (group.length < 2) continue;
      // Architecture diagram tiles intentionally size SVG media to content
      // (top-aligned, variable height). Equal-row checks apply to raster
      // peers, not mixed diagram rows.
      const allRaster = group.every((row) => {
        const tag = row.inner && row.inner.tagName && row.inner.tagName.toLowerCase();
        return tag === 'img' || tag === 'video';
      });
      if (!allRaster) continue;
      const heights = group.map((row) => row.mr.height);
      const delta = Math.max(...heights) - Math.min(...heights);
      if (delta > TOL) {
        issues.push({
          type: 'unequal-row-media-height',
          title: group.map((row) => row.title).join(', '),
          detail: `delta ${delta.toFixed(2)}px (limit ${TOL}px)`,
        });
      }
    }

    const aspectOk = (actual, expected, title, label) => {
      if (!expected || !actual || actual <= 0) return;
      if (Math.abs(actual - expected) / expected > ASPECT_TOL) {
        issues.push({
          type: 'aspect-ratio',
          title,
          detail: `${label} ${actual.toFixed(4)} vs ${expected.toFixed(4)}`,
        });
      }
    };

    for (const row of records) {
      const { tile, title, tr, mr, ir, inner, media } = row;
      if (tile.scrollWidth > tile.clientWidth + TOL) {
        issues.push({
          type: 'overflow',
          title,
          detail: `tile scrollWidth ${tile.scrollWidth} clientWidth ${tile.clientWidth}`,
        });
      }
      if (mr && (mr.left < -TOL || mr.right > vw + TOL)) {
        issues.push({
          type: 'overflow',
          title,
          detail: `media x ${mr.left.toFixed(1)}-${mr.right.toFixed(1)} vw ${vw}`,
        });
      }
      // Centering applies to raster card media (.bx-media). Diagram
      // figures (.bx-fig) top-align variable-height SVGs / MCP HTML on purpose.
      if (mr && ir && media.classList.contains('bx-media')) {
        const dx = Math.abs((mr.left + mr.width / 2) - (ir.left + ir.width / 2));
        const dy = Math.abs((mr.top + mr.height / 2) - (ir.top + ir.height / 2));
        if (mr.width - ir.width > TOL * 2 && dx > TOL) {
          issues.push({
            type: 'off-center',
            title,
            detail: `horizontal ${dx.toFixed(2)}px`,
          });
        }
        if (mr.height - ir.height > TOL * 2 && dy > TOL) {
          issues.push({
            type: 'off-center',
            title,
            detail: `vertical ${dy.toFixed(2)}px`,
          });
        }
        if (ir.width > mr.width + TOL || ir.height > mr.height + TOL) {
          issues.push({
            type: 'overflow',
            title,
            detail: `inner ${ir.width.toFixed(1)}x${ir.height.toFixed(1)} in media ${mr.width.toFixed(1)}x${mr.height.toFixed(1)}`,
          });
        }
      } else if (mr && ir) {
        const cs = getComputedStyle(media);
        const scrollsX = cs.overflowX === 'auto' || cs.overflowX === 'scroll';
        const scrollsY = cs.overflowY === 'auto' || cs.overflowY === 'scroll';
        if ((!scrollsX && ir.width > mr.width + TOL) || (!scrollsY && ir.height > mr.height + TOL)) {
          issues.push({
            type: 'overflow',
            title,
            detail: `inner ${ir.width.toFixed(1)}x${ir.height.toFixed(1)} in media ${mr.width.toFixed(1)}x${mr.height.toFixed(1)}`,
          });
        }
      }

      if (media && media.classList.contains('bx-feat') === false && tile.classList.contains('bx-feat') && mr) {
        aspectOk(mr.width / mr.height, 16 / 9, title, 'featured media');
      }
      if (tile.className.includes('bx-feat') && media && media.classList.contains('bx-media') && mr) {
        aspectOk(mr.width / mr.height, 16 / 9, title, 'featured media');
      }
      if (tile.className.includes('bx-row') && mr && mr.width > 80 && mr.width < 130) {
        aspectOk(mr.width / mr.height, 104 / 70, title, 'row thumb');
      }
      if (inner && inner.tagName && inner.tagName.toLowerCase() === 'svg' && ir && ir.width > 8 && ir.height > 8) {
        const vb = inner.viewBox && inner.viewBox.baseVal;
        if (vb && vb.width > 0 && vb.height > 0) {
          aspectOk(ir.width / ir.height, vb.width / vb.height, title, 'svg viewBox');
        }
      }
    }

    if (document.documentElement.scrollWidth > vw + TOL) {
      issues.push({
        type: 'overflow',
        title: 'page',
        detail: `scrollWidth ${document.documentElement.scrollWidth} vw ${vw}`,
      });
    }
    return issues;
  }, { TOL, ASPECT_TOL });
}

async function collectExpandedIssues(page, selector) {
  return page.evaluate(({ TOL, selector }) => {
    const issues = [];
    const tile = document.querySelector(`${selector}.is-expanded, ${selector}`);
    const expanded = document.querySelector('.bx-tile.is-expanded');
    const root = (tile && tile.classList.contains('is-expanded') ? tile : null) || expanded;
    if (!root) {
      return [{ type: 'expand-missing', title: selector, detail: 'no expanded tile' }];
    }
    const vw = document.documentElement.clientWidth;
    const fig = root.querySelector('.bx-fig-big, .bx-fig, .bx-media, .bx-big');
    const inner = fig ? fig.querySelector('img, svg') : null;
    const titleEl = root.querySelector('.bx-h1, .bx-h2, .bx-h3, .bx-kicker');
    const title = (titleEl && titleEl.textContent.trim()) || selector;
    if (!fig) return issues;
    const fr = fig.getBoundingClientRect();
    const tr = root.getBoundingClientRect();
    if (fr.left < -TOL || fr.right > vw + TOL) {
      issues.push({
        type: 'overflow',
        title,
        detail: `figure x ${fr.left.toFixed(1)}-${fr.right.toFixed(1)} vw ${vw}`,
      });
    }
    if (root.scrollWidth > root.clientWidth + TOL) {
      issues.push({
        type: 'overflow',
        title,
        detail: `tile scrollWidth ${root.scrollWidth} clientWidth ${root.clientWidth}`,
      });
    }
    if (fr.right > tr.right + TOL + 1 || fr.left < tr.left - TOL - 1) {
      issues.push({
        type: 'overflow',
        title,
        detail: `figure spills tile x ${fr.left.toFixed(1)}-${fr.right.toFixed(1)} tile ${tr.left.toFixed(1)}-${tr.right.toFixed(1)}`,
      });
    }
    if (inner) {
      const ir = inner.getBoundingClientRect();
      const figScrollsX = fig.scrollWidth > fig.clientWidth + TOL;
      if (!figScrollsX && (ir.width > fr.width + TOL || ir.right > vw + TOL || ir.left < -TOL)) {
        issues.push({
          type: 'overflow',
          title,
          detail: `inner ${ir.width.toFixed(1)} at x ${ir.left.toFixed(1)}-${ir.right.toFixed(1)} fig ${fr.width.toFixed(1)} vw ${vw}`,
        });
      }
    }
    return issues;
  }, { TOL, selector });
}

test.describe('Tile media geometry', () => {
  test('closed tiles keep even row heights, centering, aspect, and no overflow', async ({ page }) => {
    await openRoute(page, '/#projects');
    // The bento tiles exist on the redesign. Main still uses .project-tile,
    // so this check waits until that build is the page under test.
    const tiles = page.locator('.bx-tile');
    test.skip((await tiles.count()) === 0, 'bento project tiles are not in this build');
    await expect(tiles.first()).toBeVisible();
    const issues = await collectClosedIssues(page);
    expect(issues, formatIssues(issues)).toEqual([]);
  });

  test('expanded tile figures stay in frame and do not overflow', async ({ page }) => {
    await openRoute(page, '/#projects');
    const tiles = page.locator('.bx-tile');
    test.skip((await tiles.count()) === 0, 'bento project tiles are not in this build');
    // Lead is always open (no expand). Hero / ship-path tiles expand in place.
    const selectors = ['.bx-t-mcp', '.bx-t-domains', '.bx-t-workflow'];
    const all = [];
    for (const sel of selectors) {
      const tile = page.locator(sel).first();
      if (!(await tile.count())) continue;
      await tile.scrollIntoViewIfNeeded();
      // Prefer the expand control so nested interactive diagram chrome cannot steal the click.
      const expand = tile.getByRole('button', { name: /Expand / });
      if (await expand.count()) await expand.click();
      else await tile.click();
      await expect(tile).toHaveClass(/is-expanded/);
      const issues = await collectExpandedIssues(page, sel);
      for (const item of issues) {
        item.detail = `${sel}: ${item.detail || ''}`.trim();
        all.push(item);
      }
      await page.keyboard.press('Escape');
      await expect(tile).not.toHaveClass(/is-expanded/);
    }
    expect(all, formatIssues(all)).toEqual([]);
  });
});
