export type ParseResult =
  | { ok: true; color: '红' | '蓝' }
  | { ok: false; reason: string };

export function parseCarryCommand(raw: string): ParseResult {
  const s = raw.trim();
  if (!s) return { ok: false, reason: '请输入任务指令。' };
  if (/不|别|禁止/.test(s)) {
    return { ok: false, reason: '否定/禁止指令不直接执行。' };
  }
  const hasRed = /红/.test(s);
  const hasBlue = /蓝/.test(s);
  if (hasRed && hasBlue) {
    return { ok: false, reason: '歧义指令：同时提到红与蓝，不直接执行。' };
  }
  if (!(hasRed || hasBlue) || !/盒/.test(s) || !/放|移|搬/.test(s)) {
    return { ok: false, reason: '请输入一种颜色（红或蓝）和放进盒子的指令。' };
  }
  return { ok: true, color: hasRed ? '红' : '蓝' };
}

export function buildSkillSteps(blocked: boolean): string[] {
  return blocked
    ? ['观察受阻', '换视角重试', '目标定位', '夹取', '搬运', '释放', '验证完成']
    : ['目标定位', '夹取', '搬运', '释放', '验证完成'];
}
