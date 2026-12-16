import { describe, expect, it } from 'vitest';
import { buildSkillSteps, parseCarryCommand } from './parser';

describe('parseCarryCommand', () => {
  it('accepts a clear red box command', () => {
    expect(parseCarryCommand('把红色方块放进盒子')).toEqual({ ok: true, color: '红' });
  });

  it('rejects ambiguous or negative commands', () => {
    expect(parseCarryCommand('把红蓝方块放进盒子').ok).toBe(false);
    expect(parseCarryCommand('不要放进盒子').ok).toBe(false);
  });

  it('inserts retry steps when blocked', () => {
    expect(buildSkillSteps(true)[0]).toBe('观察受阻');
    expect(buildSkillSteps(false)[0]).toBe('目标定位');
  });
});
