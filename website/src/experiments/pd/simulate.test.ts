import { describe, expect, it } from 'vitest';
import { simulatePdStep } from './simulate';

describe('simulatePdStep', () => {
  it('reduces overshoot when damping increases', () => {
    const soft = simulatePdStep(40, 1);
    const damped = simulatePdStep(40, 12);
    expect(damped.overshootPct).toBeLessThan(soft.overshootPct);
  });
});
