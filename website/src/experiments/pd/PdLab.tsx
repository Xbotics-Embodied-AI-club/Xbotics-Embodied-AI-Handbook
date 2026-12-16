import { useMemo, useState } from 'react';
import { getLab } from '../../data/course';
import { LabShell } from '../LabShell';
import { simulatePdStep } from './simulate';

export function PdLab() {
  const lab = getLab('pd')!;
  const [kp, setKp] = useState(25);
  const [kd, setKd] = useState(4);
  const result = useMemo(() => simulatePdStep(kp, kd), [kp, kd]);
  const pts = result.points.map((p, i) => `${58 + i * 0.84},${354 - p.x * 140}`).join(' ');

  return (
    <LabShell
      lab={lab}
      hint={`单位质量阶跃响应。超调 ${result.overshootPct.toFixed(1)}% · ${
        result.settleTime == null
          ? '观察末段尚未稳定'
          : `进入 ±2% 区间约 ${result.settleTime.toFixed(2)} 秒`
      }。蓝线为目标值，橙线为模拟输出。`}
      onReset={() => {
        setKp(25);
        setKd(4);
      }}
      controls={
        <>
          <label>
            比例增益 Kp <output>{kp}</output>
            <input type="range" min={1} max={100} value={kp} onChange={(e) => setKp(+e.target.value)} />
          </label>
          <label>
            阻尼 Kd <output>{kd}</output>
            <input type="range" min={0} max={30} value={kd} onChange={(e) => setKd(+e.target.value)} />
          </label>
        </>
      }
    >
      <svg viewBox="0 0 600 430" role="img" aria-label="PD 阶跃响应" style={{ width: '100%' }}>
        <rect width="600" height="430" fill="#0d1522" />
        <line x1="58" y1="214" x2="563" y2="214" stroke="#62d5ff" strokeWidth="1" />
        <polyline fill="none" stroke="#ff733c" strokeWidth="3" points={pts} />
        <text x="28" y="36" fill="#cad9ee" fontFamily="monospace" fontSize="15">
          STEP RESPONSE / 6 s
        </text>
      </svg>
    </LabShell>
  );
}
