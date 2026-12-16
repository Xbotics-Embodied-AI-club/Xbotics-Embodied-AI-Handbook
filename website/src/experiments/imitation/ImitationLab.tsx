import { useEffect, useMemo, useState } from 'react';
import { getLab } from '../../data/course';
import { LabShell } from '../LabShell';
import { generateTrajectory, type Mode } from './trajectory';

const modes: Mode[] = ['ACT', 'Diffusion', 'Flow Matching'];

export function ImitationLab() {
  const lab = getLab('imitation')!;
  const [mode, setMode] = useState<Mode>('ACT');
  const [time, setTime] = useState(35);
  const [playing, setPlaying] = useState(false);
  const traj = useMemo(() => generateTrajectory(mode, time), [mode, time]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setTime((t) => {
        if (t >= 100) {
          setPlaying(false);
          return 100;
        }
        return t + 1;
      });
    }, 65);
    return () => window.clearInterval(id);
  }, [playing]);

  const demoPts = traj.demo.map((p) => p.join(',')).join(' ');
  const predPts = traj.predicted.map((p) => p.join(',')).join(' ');
  const hints = [
    '蓝线表示已执行动作，橙线展示未来最多 16 步动作块。',
    '以固定扰动逐步衰减展示去噪直觉。',
    '通过直线插值展示从初始分布向目标轨迹的变化。',
  ];

  return (
    <LabShell
      lab={lab}
      hint={`${hints[modes.indexOf(mode)]} 使用合成曲线，未运行训练模型。`}
      onReset={() => {
        setMode('ACT');
        setTime(35);
        setPlaying(false);
      }}
      controls={
        <>
          <label>
            策略
            <select
              aria-label="策略"
              value={mode}
              onChange={(e) => setMode(e.target.value as Mode)}
            >
              {modes.map((m) => (
                <option key={m}>{m}</option>
              ))}
            </select>
          </label>
          <label>
            演示进度 % <output>{time}</output>
            <input type="range" min={0} max={100} value={time} onChange={(e) => setTime(+e.target.value)} />
          </label>
          <button
            type="button"
            className="btn hot"
            onClick={() => {
              if (time >= 100) setTime(0);
              setPlaying((p) => !p);
            }}
          >
            {playing ? '暂停' : time >= 100 ? '重播' : '播放'}
          </button>
        </>
      }
    >
      <svg viewBox="0 0 600 430" role="img" aria-label="动作生成示意" style={{ width: '100%' }}>
        <rect width="600" height="430" fill="#0d1522" />
        <polyline fill="none" stroke="#7592b4" strokeWidth="2" points={demoPts} />
        {mode === 'ACT' ? (
          <>
            <polyline
              fill="none"
              stroke="#62d5ff"
              strokeWidth="3"
              points={traj.demo.slice(0, time + 1).map((p) => p.join(',')).join(' ')}
            />
            <polyline fill="none" stroke="#ff733c" strokeWidth="6" points={predPts} />
          </>
        ) : (
          <polyline fill="none" stroke="#ff733c" strokeWidth="3" points={predPts} />
        )}
        <text x="30" y="40" fill="#cad9ee" fontFamily="monospace" fontSize="15">
          {mode} / {time}%
        </text>
      </svg>
    </LabShell>
  );
}
