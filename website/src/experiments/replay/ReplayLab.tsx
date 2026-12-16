import { useEffect, useState } from 'react';
import { getLab } from '../../data/course';
import { LabShell } from '../LabShell';
import { episodePolyline, synthesizeEpisode } from './episode';

export function ReplayLab() {
  const lab = getLab('replay')!;
  const [time, setTime] = useState(35);
  const [playing, setPlaying] = useState(false);
  const frame = synthesizeEpisode(time);
  const pts = episodePolyline();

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

  return (
    <LabShell
      lab={lab}
      hint={`合成示范 · 20 Hz。位置 ${frame.position.toFixed(1)}，速度 ${frame.velocity.toFixed(1)} 单位/秒，夹爪${frame.gripperClosed ? '闭合' : '打开'}。观察第 30 和 78 帧。`}
      onReset={() => {
        setTime(35);
        setPlaying(false);
      }}
      controls={
        <>
          <label>
            采样帧 <output>{time}</output>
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
      <svg viewBox="0 0 600 430" role="img" aria-label="示范回放" style={{ width: '100%' }}>
        <rect width="600" height="430" fill="#0d1522" />
        <polyline fill="none" stroke="#62d5ff" strokeWidth="3" points={pts.map((p) => p.join(',')).join(' ')} />
        <polyline
          fill="none"
          stroke="#ff733c"
          strokeWidth="3"
          points="50,350 200,350 200,310 440,310 440,350 550,350"
        />
        <line x1={50 + 5 * time} y1="60" x2={50 + 5 * time} y2="366" stroke="white" />
        <circle cx={pts[time][0]} cy={pts[time][1]} r="7" fill="#62d5ff" />
        <text x="26" y="36" fill="#cad9ee" fontFamily="monospace" fontSize="15">
          EPISODE 01 / {frame.timeSec.toFixed(2)} s
        </text>
      </svg>
    </LabShell>
  );
}
