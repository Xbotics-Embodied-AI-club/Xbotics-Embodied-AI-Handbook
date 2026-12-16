import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import type { LabMeta } from '../data/course';
import { labs, lectureLabel } from '../data/course';
import { SourceBadge } from '../components/SourceBadge';

export function LabShell({
  lab,
  hint,
  onReset,
  children,
  controls,
}: {
  lab: LabMeta;
  hint: string;
  onReset: () => void;
  children: ReactNode;
  controls: ReactNode;
}) {
  return (
    <>
      <div className="toolbar">
        {labs.map((item) => (
          <Link
            key={item.id}
            className={`btn${item.id === lab.id ? ' primary' : ''}`}
            to={item.path}
          >
            {item.title}
          </Link>
        ))}
      </div>
      <div className="section-head">
        <small>EXPERIMENT</small>
        <h2>{lab.title}</h2>
      </div>
      <p>{lab.description}</p>
      <div className="meta-row" style={{ marginBottom: 14 }}>
        <SourceBadge kind={lab.kind} note={lab.runMode} />
        <span className="chip">{lab.device}</span>
        <span className="chip">约 {lab.minutes} 分钟</span>
      </div>
      <div className="panel">
        <div className="stage">{children}</div>
        <div className="controls">
          <div id="inputs">{controls}</div>
          <div className="hint" aria-live="polite">
            {hint}
          </div>
          <div className="lesson-nav">
            <button type="button" className="btn" onClick={onReset}>
              重置
            </button>
            <Link className="btn primary" to={`/courses/${lab.lectureId}`}>
              阅读 {lectureLabel(lab.lectureId)} →
            </Link>
          </div>
        </div>
      </div>
      <div style={{ marginTop: 16 }}>
        <Link className="btn" to="/">
          ← 返回首页
        </Link>
      </div>
    </>
  );
}
