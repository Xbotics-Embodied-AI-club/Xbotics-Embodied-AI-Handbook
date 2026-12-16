export type Mode = 'ACT' | 'Diffusion' | 'Flow Matching';

export function demoCurve(j: number): number {
  return 260 - 95 * Math.sin(j * 0.066) - j * 0.85;
}

export function generateTrajectory(
  mode: Mode,
  progress: number,
): { demo: Array<[number, number]>; predicted: Array<[number, number]> } {
  const demo = Array.from({ length: 101 }, (_, j) => [50 + 5 * j, demoCurve(j)] as [number, number]);
  const t = Math.max(0, Math.min(100, progress));
  if (mode === 'ACT') {
    return {
      demo,
      predicted: demo.slice(t, t + 17) as Array<[number, number]>,
    };
  }
  if (mode === 'Diffusion') {
    return {
      demo,
      predicted: demo.map(([x, y], j) => [
        x,
        y + (1 - t / 100) * (55 * Math.sin(j * 43) + 22 * Math.cos(j * 17)),
      ]),
    };
  }
  return {
    demo,
    predicted: demo.map(([x, y], j) => [x, y + (1 - t / 100) * 64 * Math.cos(j * 0.17)]),
  };
}
