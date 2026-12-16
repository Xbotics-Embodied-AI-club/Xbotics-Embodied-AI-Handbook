import { useMemo, useState } from 'react';
import { LectureCard } from '../components/LectureCard';
import { PARTS, lectures } from '../data/course';
import { loadProgress } from '../lib/progress';

export function CoursesPage() {
  const [query, setQuery] = useState('');
  const [part, setPart] = useState(-1);
  const progress = loadProgress();
  const done = new Set(progress.done);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return lectures.filter((lecture) => {
      if (part !== -1 && lecture.part !== part) return false;
      if (!q) return true;
      return (
        lecture.title.toLowerCase().includes(q) ||
        lecture.summary.toLowerCase().includes(q) ||
        `l${lecture.id}`.includes(q) ||
        lecture.partTitle.toLowerCase().includes(q)
      );
    });
  }, [query, part]);

  return (
    <>
      <div className="section-head">
        <small>COURSE INDEX</small>
        <h2>系统课程 · 21 讲</h2>
      </div>
      <div className="toolbar">
        <input
          type="search"
          placeholder="搜索讲次、主题或关键词"
          aria-label="搜索课程"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          aria-label="选择模块"
          value={part}
          onChange={(e) => setPart(Number(e.target.value))}
        >
          <option value={-1}>全部模块</option>
          {PARTS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.title}
            </option>
          ))}
        </select>
      </div>
      <div className="grid-2">
        {filtered.map((lecture) => (
          <LectureCard key={lecture.id} lecture={lecture} done={done.has(lecture.id)} />
        ))}
      </div>
      {filtered.length === 0 && <p>没有匹配的讲次。</p>}
    </>
  );
}
