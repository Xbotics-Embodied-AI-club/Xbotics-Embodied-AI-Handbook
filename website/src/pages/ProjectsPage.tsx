import { Link } from 'react-router-dom';
import { getLab, lectureLabel, projects } from '../data/course';

export function ProjectsPage() {
  return (
    <>
      <div className="section-head">
        <small>STAGE PROJECTS</small>
        <h2>五个阶段项目</h2>
      </div>
      <div className="grid-2">
        {projects.map((project, index) => {
          const lab = getLab(project.labId)!;
          return (
            <article className="card" key={project.id}>
              <small>PROJECT 0{index + 1}</small>
              <h3>{project.title}</h3>
              <p>
                <strong>输入：</strong>
                {project.inputs}
              </p>
              <p>
                <strong>操作：</strong>
                {project.actions}
              </p>
              <p>
                <strong>提交物：</strong>
                {project.deliverable}
              </p>
              <p>
                <strong>成功条件：</strong>
                {project.success}
              </p>
              <p>
                <strong>失败样例：</strong>
                {project.failureExample}
              </p>
              <div className="meta-row">
                {project.lectureIds.map((id) => (
                  <Link className="chip" key={id} to={`/courses/${id}`}>
                    {lectureLabel(id)}
                  </Link>
                ))}
              </div>
              <div className="lesson-nav">
                <Link className="btn primary" to={lab.path}>
                  开始实验
                </Link>
                <Link className="btn" to={`/courses/${project.lectureIds[0]}`}>
                  查看导读
                </Link>
              </div>
            </article>
          );
        })}
      </div>
    </>
  );
}
