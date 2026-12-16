import { Link } from 'react-router-dom';
import type { LectureMeta } from '../data/course';
import { lectureLabel } from '../data/course';

export function LectureCard({
  lecture,
  done,
}: {
  lecture: LectureMeta;
  done?: boolean;
}) {
  return (
    <Link className="card" to={`/courses/${lecture.id}`}>
      <small>
        {done ? '✓ ' : ''}
        {lectureLabel(lecture.id)} · {lecture.partTitle}
      </small>
      <h3>{lecture.title}</h3>
      <p>{lecture.summary}</p>
      <div className="meta-row">
        <span className="chip">阅读 {lecture.readingDifficulty}/5</span>
        <span className="chip">复现 {lecture.reproduceDifficulty}/5</span>
        <span className="chip">{lecture.device}</span>
      </div>
    </Link>
  );
}
