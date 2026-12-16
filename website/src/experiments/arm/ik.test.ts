import { describe, expect, it } from 'vitest';
import { BASE, LINK_A, LINK_B, solveTwoLinkIk } from './ik';

describe('solveTwoLinkIk', () => {
  it('marks far targets as unreachable and clamps to boundary', () => {
    const result = solveTwoLinkIk(BASE.x + LINK_A + LINK_B + 80, BASE.y);
    expect(result.reachable).toBe(false);
    expect(result.message).toContain('不可达');
    expect(Math.hypot(result.wrist.x - BASE.x, result.wrist.y - BASE.y)).toBeLessThan(
      LINK_A + LINK_B + 1,
    );
  });

  it('solves a reachable target', () => {
    const result = solveTwoLinkIk(BASE.x + 200, BASE.y - 80);
    expect(result.reachable).toBe(true);
    expect(result.distance).toBeGreaterThan(0);
  });
});
