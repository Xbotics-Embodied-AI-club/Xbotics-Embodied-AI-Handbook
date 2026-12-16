import { useEffect, useState } from 'react';
import { getLab } from '../../data/course';
import { LabShell } from '../LabShell';
import { buildSkillSteps, parseCarryCommand } from './parser';

export function AgentLab() {
  const lab = getLab('agent')!;
  const [cmd, setCmd] = useState('把红色方块放进盒子');
  const [block, setBlock] = useState(false);
  const [step, setStep] = useState(-1);
  const [target, setTarget] = useState<'红' | '蓝' | ''>('');
  const [error, setError] = useState('');
  const [runningBlocked, setRunningBlocked] = useState(false);

  const steps = buildSkillSteps(runningBlocked);

  useEffect(() => {
    if (step < 0 || error) return;
    if (step >= steps.length - 1) return;
    const id = window.setInterval(() => setStep((s) => s + 1), 650);
    return () => window.clearInterval(id);
  }, [step, error, steps.length]);

  function run() {
    const parsed = parseCarryCommand(cmd);
    if (!parsed.ok) {
      setError(parsed.reason);
      setStep(-1);
      setTarget('');
      return;
    }
    setError('');
    setTarget(parsed.color);
    setRunningBlocked(block);
    setStep(0);
  }

  const hint = error
    ? error
    : step < 0
      ? '本地规则演示，支持将红色或蓝色方块放入盒子。未连接大模型或真机。'
      : steps[Math.min(step, steps.length - 1)];

  return (
    <LabShell
      lab={lab}
      hint={hint}
      onReset={() => {
        setCmd('把红色方块放进盒子');
        setBlock(false);
        setStep(-1);
        setTarget('');
        setError('');
        setRunningBlocked(false);
      }}
      controls={
        <>
          <label>
            任务指令
            <input
              id="cmd"
              className="wide"
              value={cmd}
              onChange={(e) => {
                setCmd(e.target.value);
                setStep(-1);
                setError('');
              }}
            />
          </label>
          <label>
            <input type="checkbox" checked={block} onChange={(e) => setBlock(e.target.checked)} />{' '}
            模拟首次观察被遮挡
          </label>
          <button type="button" className="btn hot" onClick={run}>
            执行任务
          </button>
        </>
      }
    >
      <svg viewBox="0 0 600 430" role="img" aria-label="Robot Agent" style={{ width: '100%' }}>
        <rect width="600" height="430" fill="#0d1522" />
        <text x="25" y="35" fill="#cad9ee" fontFamily="monospace" fontSize="15">
          RULE-BASED AGENT
        </text>
        {steps.map((s, j) => (
          <text
            key={s}
            x="35"
            y={85 + j * 35}
            fill={j === step ? '#ff733c' : j < step ? '#62d5ff' : '#8496b2'}
            fontFamily="monospace"
            fontSize="17"
          >
            {(j <= step ? '● ' : '○ ') + s}
          </text>
        ))}
        <path d="M380 292v80h165v-80" fill="#304862" stroke="#98b2cb" strokeWidth="4" />
        {(['红', '蓝'] as const).map((color, j) => {
          const k = step - (runningBlocked ? 2 : 0);
          const moving = color === target;
          const x = moving && k >= 2 ? 440 : 225 + j * 90;
          const y = moving && k >= 1 ? (k >= 3 ? 320 : 130) : 320;
          return (
            <rect
              key={color}
              x={x}
              y={y}
              width="48"
              height="48"
              rx="7"
              fill={j ? '#62d5ff' : '#f45142'}
            />
          );
        })}
      </svg>
    </LabShell>
  );
}
