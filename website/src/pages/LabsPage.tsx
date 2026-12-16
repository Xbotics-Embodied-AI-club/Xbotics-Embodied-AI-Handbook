import { LabCard } from '../components/LabCard';
import { labs } from '../data/course';

export function LabsPage() {
  return (
    <>
      <div className="section-head">
        <small>ONLINE LABS</small>
        <h2>六个可离线实验</h2>
      </div>
      <p style={{ color: 'var(--muted)', maxWidth: '70ch' }}>
        每个实验都可在浏览器本地运行：试一试、重置、关联课程与结果解释。数据标签与运行方式分开标注，避免把教学示意误标成实时推理。
      </p>
      <div className="grid-3" style={{ marginTop: 18 }}>
        {labs.map((lab) => (
          <LabCard key={lab.id} lab={lab} />
        ))}
      </div>
    </>
  );
}
