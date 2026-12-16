import { useMemo, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { Link } from 'react-router-dom';
import { BASE, LINK_A, LINK_B, solveTwoLinkIk } from '../experiments/arm/ik';

export function HeroArm() {
  const [target, setTarget] = useState({ x: 422, y: 224 });
  const ik = useMemo(() => solveTwoLinkIk(target.x, target.y, 1), [target]);

  const mid = {
    x: BASE.x + LINK_A * Math.cos(ik.theta1),
    y: BASE.y + LINK_A * Math.sin(ik.theta1),
  };

  function onPointer(e: ReactPointerEvent<SVGSVGElement>) {
    const svg = e.currentTarget;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const local = pt.matrixTransform(svg.getScreenCTM()?.inverse());
    setTarget({ x: local.x, y: local.y });
  }

  return (
    <Link to="/labs/arm" aria-label="进入机械臂实验" className="hero-stage">
      <svg
        viewBox="0 0 600 430"
        role="img"
        aria-label="可拖动机械臂示意"
        style={{ touchAction: 'none', width: '100%', height: 'auto' }}
        onPointerDown={onPointer}
        onPointerMove={(e) => {
          if (e.buttons === 1) onPointer(e);
        }}
      >
        <rect width="600" height="430" fill="#0d1522" />
        <text x="24" y="36" fill="#cad9ee" fontFamily="monospace" fontSize="15">
          01 / PLANAR ARM
        </text>
        <text
          x="360"
          y="36"
          fill={ik.reachable ? '#68e1bc' : '#ff733c'}
          fontFamily="monospace"
          fontSize="15"
        >
          {ik.reachable ? '● REACHABLE' : 'OUT OF RANGE'}
        </text>
        <circle
          cx={BASE.x}
          cy={BASE.y}
          r={LINK_A + LINK_B}
          fill="none"
          stroke="#69839f"
          strokeDasharray="5 8"
        />
        <line
          x1={BASE.x}
          y1={BASE.y}
          x2={mid.x}
          y2={mid.y}
          stroke="#d7e2ef"
          strokeWidth="18"
          strokeLinecap="round"
        />
        <line
          x1={mid.x}
          y1={mid.y}
          x2={ik.wrist.x}
          y2={ik.wrist.y}
          stroke="#ff733c"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <circle cx={BASE.x} cy={BASE.y} r="10" fill="#ff733c" />
        <circle cx={mid.x} cy={mid.y} r="8" fill="#62d5ff" />
        <circle cx={ik.wrist.x} cy={ik.wrist.y} r="8" fill="white" />
        <circle
          cx={target.x}
          cy={target.y}
          r="16"
          fill="none"
          stroke="#66d9ff"
          strokeDasharray="6 4"
        />
        <text x="26" y="405" fill="#62d5ff" fontFamily="monospace" fontSize="14">
          {ik.message}
        </text>
      </svg>
    </Link>
  );
}
