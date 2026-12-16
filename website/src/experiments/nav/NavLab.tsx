import { useMemo, useState } from 'react';
import { getLab } from '../../data/course';
import { LabShell } from '../LabShell';
import {
  GOAL,
  GRID_H,
  GRID_W,
  START,
  bfsShortestPath,
  computeSpl,
} from './pathfinding';

const DEFAULT_WALLS = [3, 13, 23, 33, 45, 55, 65, 25, 26, 27, 28];

export function NavLab() {
  const lab = getLab('nav')!;
  const [walls, setWalls] = useState(() => new Set(DEFAULT_WALLS));
  const [detour, setDetour] = useState(2);
  const path = useMemo(() => bfsShortestPath(walls), [walls]);
  const shortest = Math.max(0, path.length - 1);
  const actual = shortest > 0 ? shortest + 2 * detour : 0;
  const spl = computeSpl(shortest, actual, shortest > 0);

  function toggleCell(index: number) {
    if (index === START || index === GOAL) return;
    setWalls((prev) => {
      const next = new Set(prev);
      if (next.has(index)) next.delete(index);
      else next.add(index);
      return next;
    });
  }

  function xy(index: number) {
    return [75 + (index % GRID_W) * 50, 72 + Math.floor(index / GRID_W) * 50] as const;
  }

  return (
    <LabShell
      lab={lab}
      hint={
        (shortest > 0
          ? `最短 ${shortest} 步 · 假设成功且共走 ${actual} 步 · SPL ${spl.toFixed(3)}。`
          : '路径阻断，任务失败。') + '点击格子切换障碍。橙线绘制最短路线，绕行只用于评分。'
      }
      onReset={() => {
        setWalls(new Set(DEFAULT_WALLS));
        setDetour(2);
      }}
      controls={
        <>
          <button type="button" className="btn" onClick={() => setWalls(new Set())}>
            清空障碍
          </button>
          <label>
            额外绕行（往返次数） <output>{detour}</output>
            <input
              type="range"
              min={0}
              max={12}
              value={detour}
              onChange={(e) => setDetour(+e.target.value)}
            />
          </label>
        </>
      }
    >
      <svg viewBox="0 0 600 430" role="img" aria-label="网格导航" style={{ width: '100%' }}>
        <rect width="600" height="430" fill="#0d1522" />
        <text x="32" y="30" fill="#cad9ee" fontFamily="monospace" fontSize="15">
          BFS / {GRID_W} × {GRID_H}
        </text>
        {Array.from({ length: GRID_W * GRID_H }, (_, j) => {
          const [cx, cy] = xy(j);
          return (
            <rect
              key={j}
              x={cx - 23}
              y={cy - 23}
              width="46"
              height="46"
              rx="6"
              fill={walls.has(j) ? '#8294ae' : '#253a52'}
              onClick={() => toggleCell(j)}
              style={{ cursor: 'pointer' }}
            />
          );
        })}
        {shortest > 0 && (
          <polyline
            fill="none"
            stroke="#ff733c"
            strokeWidth="5"
            points={path.map((j) => xy(j).join(',')).join(' ')}
          />
        )}
        <circle cx={xy(START)[0]} cy={xy(START)[1]} r="12" fill="#62d5ff" />
        <circle cx={xy(GOAL)[0]} cy={xy(GOAL)[1]} r="12" fill="#ff733c" />
      </svg>
    </LabShell>
  );
}
