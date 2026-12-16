import { Link } from 'react-router-dom';
import type { LabMeta } from '../data/course';
import { lectureLabel } from '../data/course';

export function LabCard({ lab }: { lab: LabMeta }) {
  return (
    <Link className="card" to={lab.path}>
      <small>{lab.kind} · {lab.runMode}</small>
      <h3>{lab.title}</h3>
      <p>{lab.description}</p>
      <div className="meta-row">
        <span className="chip">约 {lab.minutes} 分钟</span>
        <span className="chip">难度 {lab.difficulty}/5</span>
        <span className="chip">{lab.device}</span>
        <span className="chip">关联 {lectureLabel(lab.lectureId)}</span>
      </div>
    </Link>
  );
}
