import { Link } from 'react-router-dom';
import { lectureLabel, lectures, routes } from '../data/course';
import { loadProgress, saveProgress } from '../lib/progress';
import { useMemo, useState } from 'react';

export function RoutesPage() {
  const [progress, setProgress] = useState(loadProgress);
  const doneSet = useMemo(() => new Set(progress.done), [progress.done]);

  function selectRoute(routeId: string) {
    const next = { ...progress, routeId };
    saveProgress(next);
    setProgress(next);
  }

  return (
    <>
      <div className="section-head">
        <small>LEARNING PATHS</small>
        <h2>六条学习路线</h2>
      </div>
      <p style={{ color: 'var(--muted)', maxWidth: '62ch' }}>
        按目标选路线。进度保存在本机浏览器；若拒绝本地存储，仍可正常阅读，只是刷新后不会恢复完成标记。
      </p>
      <div className="grid-2" style={{ marginTop: 20 }}>
        {routes.map((route) => {
          const finished = route.lectureIds.filter((id) => doneSet.has(id)).length;
          return (
            <article className="card" key={route.id}>
              <small>
                {progress.routeId === route.id ? '当前路线 · ' : ''}
                {finished}/{route.lectureIds.length} 已完成
              </small>
              <h3>{route.title}</h3>
              <p>{route.description}</p>
              <p style={{ marginTop: 10 }}>
                <strong>完成作品：</strong>
                {route.deliverable}
              </p>
              <div className="meta-row">
                {route.lectureIds.map((id) => {
                  const lecture = lectures.find((l) => l.id === id)!;
                  return (
                    <Link className="chip" key={id} to={`/courses/${id}`}>
                      {doneSet.has(id) ? '✓ ' : ''}
                      {lectureLabel(id)} {lecture.title}
                    </Link>
                  );
                })}
              </div>
              <div style={{ marginTop: 14 }}>
                <button type="button" className="btn primary" onClick={() => selectRoute(route.id)}>
                  设为当前路线
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </>
  );
}
