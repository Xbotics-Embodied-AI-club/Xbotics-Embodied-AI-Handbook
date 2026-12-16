import { demoCurve } from '../imitation/trajectory';

export type Frame = {
  index: number;
  timeSec: number;
  position: number;
  velocity: number;
  gripperClosed: boolean;
};

export function synthesizeEpisode(frame = 0): Frame {
  const t = Math.max(0, Math.min(100, frame));
  const position = 300 - demoCurve(t);
  const velocity = 20 * (6.27 * Math.cos(t * 0.066) + 0.85);
  return {
    index: t,
    timeSec: t / 20,
    position,
    velocity,
    gripperClosed: t >= 30 && t < 78,
  };
}

export function episodePolyline(): Array<[number, number]> {
  return Array.from({ length: 101 }, (_, j) => [50 + 5 * j, demoCurve(j)] as [number, number]);
}
