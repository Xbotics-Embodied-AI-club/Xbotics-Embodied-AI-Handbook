import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { solveTwoLinkIk, BASE, LINK_A, LINK_B } from '../src/experiments/arm/ik';
import { computeSpl } from '../src/experiments/nav/pathfinding';
import { parseCarryCommand } from '../src/experiments/agent/parser';
import { lectures, labs, routes, projects } from '../src/data/course';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

describe('offline smoke (no browser)', () => {
  it('has 21 unique lectures and 6 labs / 6 routes / 5 projects', () => {
    expect(lectures).toHaveLength(21);
    expect(new Set(lectures.map((l) => l.id)).size).toBe(21);
    expect(labs).toHaveLength(6);
    expect(routes).toHaveLength(6);
    expect(projects).toHaveLength(5);
  });

  it('demo path: unreachable arm + SPL + ambiguous agent', () => {
    const far = solveTwoLinkIk(BASE.x + LINK_A + LINK_B + 120, BASE.y);
    expect(far.reachable).toBe(false);
    expect(computeSpl(6, 9, true)).toBeCloseTo(0.667, 3);
    expect(parseCarryCommand('把红蓝方块放进盒子').ok).toBe(false);
  });

  it('generated lecture files exist after content script', () => {
    const dir = path.join(root, 'src/generated/lectures');
    if (!fs.existsSync(dir)) return;
    for (let i = 1; i <= 21; i += 1) {
      const file = path.join(dir, `l${String(i).padStart(2, '0')}.md`);
      expect(fs.existsSync(file)).toBe(true);
      expect(fs.statSync(file).size).toBeGreaterThan(0);
    }
    expect(fs.existsSync(path.join(root, 'src/generated/learning-guide.md'))).toBe(true);
  });
});
