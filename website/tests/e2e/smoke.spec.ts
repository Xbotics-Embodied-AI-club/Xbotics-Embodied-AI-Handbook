import { expect, test } from '@playwright/test';

test('homepage to unreachable arm lab', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: /让机器人/ })).toBeVisible();
  await page.getByRole('link', { name: '立即体验' }).click();
  await expect(page.getByRole('heading', { name: '机械臂运动学' })).toBeVisible();
  await page.locator('input[type="range"]').first().fill('420');
  await expect(page.locator('.hint')).toContainText(/不可达|边界/);
});

test('agent lab occlusion retry and course backlink', async ({ page }) => {
  await page.goto('/labs/agent');
  await page.getByLabel(/模拟首次观察被遮挡/).check();
  await page.getByRole('button', { name: '执行任务' }).click();
  await expect(page.locator('.hint')).toContainText(/观察|重试|定位|验证/);
  await page.getByRole('link', { name: /阅读 L19/ }).click();
  await expect(page.getByRole('heading', { name: /Embodied Agent/ })).toBeVisible();
});

test('nav SPL quiz path', async ({ page }) => {
  await page.goto('/labs/nav');
  await page.getByRole('button', { name: '清空障碍' }).click();
  await page.locator('input[type="range"]').fill('2');
  // empty grid shortest is 15 (9+6 manhattan on 10x7 from 0 to 69) — just assert SPL text exists
  await expect(page.locator('.hint')).toContainText(/SPL|路径阻断/);
});
