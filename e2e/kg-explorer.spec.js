// Hop depth and source caption checks for the local explorer.
// The default portfolio build omits kg-explorer.html, so this spec skips
// unless E2E_KG_URL points at a flagged build.
const { test, expect } = require('@playwright/test');
const { AxeBuilder } = require('@axe-core/playwright');

const kgUrl = process.env.E2E_KG_URL || '';

async function openExplorer(page, path = '/kg-explorer.html') {
  test.skip(!kgUrl, 'E2E_KG_URL is unset; explorer checks run against a flagged build');
  await page.goto(new URL(path, kgUrl).toString());
  await expect(page.locator('.kg-shell')).toBeVisible();
}

async function openLineage(page) {
  const width = page.viewportSize()?.width || 1280;
  if (width < 1024) await page.getByRole('button', { name: 'Menu' }).click();
  await page.getByRole('button', { name: 'Lineage' }).click();
  await expect(page.getByRole('group', { name: 'Hop depth' })).toBeVisible();
}

function serious(results) {
  return results.violations.filter((item) => item.impact === 'serious' || item.impact === 'critical');
}

test.describe('Knowledge Graph explorer', () => {
  test('hop control uses square buttons and disables at 1 and 3', async ({ page }) => {
    await openExplorer(page);
    await openLineage(page);
    const group = page.getByRole('group', { name: 'Hop depth' });
    const fewer = group.getByRole('button', { name: 'Fewer hops' });
    const more = group.getByRole('button', { name: 'More hops' });
    const live = group.locator('[aria-live="polite"]');

    for (const button of [fewer, more]) {
      const box = await button.boundingBox();
      expect(box.width).toBeGreaterThanOrEqual(43);
      expect(box.width).toBeLessThanOrEqual(45);
      expect(box.height).toBeGreaterThanOrEqual(43);
      expect(box.height).toBeLessThanOrEqual(45);
      const style = await button.evaluate((el) => {
        const css = getComputedStyle(el);
        return {
          radius: css.borderRadius,
          border: css.borderTopWidth,
          background: css.backgroundColor,
        };
      });
      expect(style.radius).toBe('4px');
      expect(style.border).toBe('1px');
      expect(style.background === 'rgba(0, 0, 0, 0)' || style.background === 'transparent').toBeTruthy();
    }

    await expect(page.getByRole('radio', { name: /hop/i })).toHaveCount(0);
    await expect(live).toHaveText(/\d hops?/);

    while ((await more.getAttribute('aria-disabled')) !== 'true') await more.click();
    await expect(live).toHaveText('3 hops');
    await expect(more).toHaveAttribute('aria-disabled', 'true');
    const moreOpacity = await more.locator('svg').evaluate((el) => getComputedStyle(el).opacity);
    expect(Number(moreOpacity)).toBeCloseTo(0.4, 1);

    while ((await fewer.getAttribute('aria-disabled')) !== 'true') await fewer.click();
    await expect(live).toHaveText('1 hop');
    await expect(fewer).toHaveAttribute('aria-disabled', 'true');
    const fewerOpacity = await fewer.locator('svg').evaluate((el) => getComputedStyle(el).opacity);
    expect(Number(fewerOpacity)).toBeCloseTo(0.4, 1);
  });

  test('source label is a plain caption, not a chip', async ({ page }) => {
    await openExplorer(page);
    const caption = page.locator('.kg-entity .kg-source-caption');
    await expect(caption).toBeVisible();
    const style = await caption.evaluate((el) => {
      const css = getComputedStyle(el);
      return {
        size: css.fontSize,
        background: css.backgroundColor,
        border: css.borderTopWidth,
        radius: css.borderRadius,
        text: el.textContent.trim(),
      };
    });
    expect(style.size).toBe('12px');
    expect(style.border).toBe('0px');
    expect(style.radius).toBe('0px');
    expect(style.background === 'rgba(0, 0, 0, 0)' || style.background === 'transparent').toBeTruthy();
    expect(style.text.length).toBeGreaterThan(0);
  });

  test('overview and lineage have no serious or critical axe issues', async ({ page }) => {
    await openExplorer(page);
    const overview = await new AxeBuilder({ page }).include('.kg-shell').analyze();
    expect(serious(overview), JSON.stringify(serious(overview), null, 2)).toEqual([]);
    await openLineage(page);
    const lineage = await new AxeBuilder({ page }).include('.kg-shell').analyze();
    expect(serious(lineage), JSON.stringify(serious(lineage), null, 2)).toEqual([]);
  });
});
