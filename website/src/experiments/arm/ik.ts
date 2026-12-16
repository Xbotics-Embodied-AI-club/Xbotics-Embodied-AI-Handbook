export const LINK_A = 181;
export const LINK_B = 160;
export const BASE = { x: 155, y: 315 } as const;

export type IkResult = {
  reachable: boolean;
  distance: number;
  theta1: number;
  theta2: number;
  elbow: number;
  wrist: { x: number; y: number };
  clampedTarget: { x: number; y: number };
  message: string;
};

export function solveTwoLinkIk(
  targetX: number,
  targetY: number,
  elbowFlip: 1 | -1 = 1,
): IkResult {
  const dx = targetX - BASE.x;
  const dy = targetY - BASE.y;
  const distance = Math.hypot(dx, dy);
  const maxR = LINK_A + LINK_B;
  const minR = Math.abs(LINK_A - LINK_B);
  const reachable = distance <= maxR && distance >= minR;
  const r = Math.max(minR, Math.min(maxR, distance || minR));
  const ang = Math.atan2(dy, dx);
  const cosAlpha = Math.min(1, Math.max(-1, (LINK_A * LINK_A + r * r - LINK_B * LINK_B) / (2 * LINK_A * r)));
  const cosBeta = Math.min(1, Math.max(-1, (LINK_B * LINK_B + r * r - LINK_A * LINK_A) / (2 * LINK_B * r)));
  const u = ang - elbowFlip * Math.acos(cosAlpha);
  const v = ang + elbowFlip * Math.acos(cosBeta);
  const midX = BASE.x + LINK_A * Math.cos(u);
  const midY = BASE.y + LINK_A * Math.sin(u);
  const wrist = {
    x: midX + LINK_B * Math.cos(v),
    y: midY + LINK_B * Math.sin(v),
  };
  const clampedTarget = {
    x: BASE.x + (dx / (distance || 1)) * r,
    y: BASE.y + (dy / (distance || 1)) * r,
  };

  return {
    reachable,
    distance,
    theta1: u,
    theta2: u - v,
    elbow: elbowFlip,
    wrist,
    clampedTarget,
    message: reachable
      ? '可达'
      : distance > maxR
        ? '不可达：超过最大工作半径，腕部停在边界'
        : '不可达：小于最小工作半径，腕部停在边界',
  };
}
