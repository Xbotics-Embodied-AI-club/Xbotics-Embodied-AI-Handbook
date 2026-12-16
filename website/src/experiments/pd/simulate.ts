export type PdSimResult = {
  points: Array<{ t: number; x: number }>;
  overshootPct: number;
  settleTime: number | null;
};

/** Unit-mass PD step response for reference = 1. */
export function simulatePdStep(kp: number, kd: number, steps = 600, dt = 0.01): PdSimResult {
  let x = 0;
  let v = 0;
  let peak = 0;
  let lastOutside = 0;
  const points: Array<{ t: number; x: number }> = [];

  for (let i = 0; i < steps; i += 1) {
    peak = Math.max(peak, x);
    if (Math.abs(x - 1) > 0.02) lastOutside = i;
    points.push({ t: i * dt, x });
    v += (kp * (1 - x) - kd * v) * dt;
    x += v * dt;
  }

  return {
    points,
    overshootPct: Math.max(0, (peak - 1) * 100),
    settleTime: lastOutside >= steps - 1 ? null : (lastOutside + 1) * dt,
  };
}
