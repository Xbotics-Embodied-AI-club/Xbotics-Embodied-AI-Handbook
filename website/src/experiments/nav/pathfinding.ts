export const GRID_W = 10;
export const GRID_H = 7;
export const START = 0;
export const GOAL = GRID_W * GRID_H - 1;

export function neighbors(index: number): number[] {
  const x = index % GRID_W;
  const y = Math.floor(index / GRID_W);
  const out: number[] = [];
  for (const [dx, dy] of [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ] as const) {
    const nx = x + dx;
    const ny = y + dy;
    if (nx >= 0 && nx < GRID_W && ny >= 0 && ny < GRID_H) {
      out.push(nx + ny * GRID_W);
    }
  }
  return out;
}

export function bfsShortestPath(walls: Set<number>, start = START, goal = GOAL): number[] {
  const queue = [start];
  const prev = new Map<number, number | null>([[start, null]]);
  for (const current of queue) {
    for (const next of neighbors(current)) {
      if (walls.has(next) || prev.has(next)) continue;
      prev.set(next, current);
      queue.push(next);
    }
  }
  if (!prev.has(goal)) return [];
  const path: number[] = [];
  for (let z: number | null | undefined = goal; z != null; z = prev.get(z)) {
    path.unshift(z);
  }
  return path;
}

/** SPL = success ? shortest / actual : 0 */
export function computeSpl(shortestSteps: number, actualSteps: number, success: boolean): number {
  if (!success || shortestSteps <= 0 || actualSteps <= 0) return 0;
  return shortestSteps / actualSteps;
}
