import { useMemo, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { getLab } from '../../data/course';
import { LabShell } from '../LabShell';
import { BASE, LINK_A, LINK_B, solveTwoLinkIk } from './ik';

export function ArmLab() {
  const lab = getLab('arm')!;
  const [x, setX] = useState(267);
  const [y, setY] = useState(91);
  const [elbow, setElbow] = useState(false);

  const target = { x: BASE.x + x, y: BASE.y - y };
  const ik = useMemo(
    () => solveTwoLinkIk(target.x, target.y, elbow ? -1 : 1),
    [target.x, target.y, elbow],
  );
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
    setX(Math.round(local.x - BASE.x));
    setY(Math.round(BASE.y - local.y));
  }

  return (
    <LabShell
      lab={lab}
      hint={`目标距离 ${ik.distance.toFixed(1)} · ${ik.message}。拖动图中目标，观察腕部位置。杆长 ${LINK_A} 和 ${LINK_B}，使用相对单位。`}
      onReset={() => {
        setX(267);
        setY(91);
        setElbow(false);
      }}
      controls={
        <>
          <label>
            目标 X <output>{x}</output>
            <input type="range" min={-130} max={420} value={x} onChange={(e) => setX(+e.target.value)} />
          </label>
          <label>
            目标 Y <output>{y}</output>
            <input type="range" min={-80} max={270} value={y} onChange={(e) => setY(+e.target.value)} />
          </label>
          <label>
            <input type="checkbox" checked={elbow} onChange={(e) => setElbow(e.target.checked)} />{' '}
            切换肘部方向
          </label>
        </>
      }
    >
      <svg
        viewBox="0 0 600 430"
        role="img"
        aria-label="两连杆机械臂"
        style={{ touchAction: 'none', width: '100%' }}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          onPointer(e);
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) onPointer(e);
        }}
      >
        <rect width="600" height="430" fill="#0d1522" />
        <circle
          cx={BASE.x}
          cy={BASE.y}
          r={LINK_A + LINK_B}
          fill="none"
          stroke="#69839f"
          strokeDasharray="5 8"
        />
        <line x1={BASE.x} y1={BASE.y} x2={mid.x} y2={mid.y} stroke="#d7e2ef" strokeWidth="16" strokeLinecap="round" />
        <line x1={mid.x} y1={mid.y} x2={ik.wrist.x} y2={ik.wrist.y} stroke="#ff733c" strokeWidth="14" strokeLinecap="round" />
        <circle cx={target.x} cy={target.y} r="18" fill="none" stroke="#66d9ff" strokeDasharray="6 4" />
        <circle cx={ik.wrist.x} cy={ik.wrist.y} r="8" fill="white" />
        <text x="24" y="36" fill="#cad9ee" fontFamily="monospace" fontSize="15">
          IK / 2 DOF
        </text>
        <text x="360" y="36" fill={ik.reachable ? '#68e1bc' : '#ff733c'} fontFamily="monospace" fontSize="15">
          {ik.reachable ? '● REACHABLE' : 'OUT OF RANGE'}
        </text>
      </svg>
    </LabShell>
  );
}
