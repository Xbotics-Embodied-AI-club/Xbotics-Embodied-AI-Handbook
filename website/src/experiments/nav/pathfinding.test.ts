import { describe, expect, it } from 'vitest';
import { bfsShortestPath, computeSpl } from './pathfinding';

describe('navigation metrics', () => {
  it('computes SPL ≈ 0.667 for shortest 6 and actual 9', () => {
    expect(computeSpl(6, 9, true)).toBeCloseTo(0.667, 3);
    expect(computeSpl(6, 9, false)).toBe(0);
  });

  it('returns empty path when blocked', () => {
    const walls = new Set(Array.from({ length: 10 }, (_, i) => 10 + i));
    expect(bfsShortestPath(walls)).toEqual([]);
  });
});
