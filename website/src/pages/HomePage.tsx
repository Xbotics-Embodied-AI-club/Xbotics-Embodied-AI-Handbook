import { Link } from 'react-router-dom';
import { LabCard } from '../components/LabCard';
import { HeroArm } from '../components/HeroArm';
import { LectureCard } from '../components/LectureCard';
import { labs, lectures } from '../data/course';

export function HomePage() {
  return (
    <>
      <section className="hero">
        <article className="hero-copy">
          <div className="hero-kicker">Xbotics / Embodied AI</div>
          <h1>
            让机器人
            <br />
            听懂指令，
            <br />
            动手完成任务
          </h1>
          <p>
            从机械臂控制到具身智能体，跟着 21 讲边学边做。打开浏览器就能开始第一场实验，无需
            GPU、登录或 API Key。
          </p>
          <div className="hero-actions">
            <Link className="btn primary" to="/labs/arm">
              立即体验
            </Link>
            <Link className="btn" to="/guide">
              怎么学
            </Link>
            <Link className="btn" to="/routes">
              选择学习路线
            </Link>
          </div>
          <div className="hero-stats" aria-label="可访问资源统计">
            <div>
              <strong>21</strong>
              <span>讲正文</span>
            </div>
            <div>
              <strong>06</strong>
              <span>个离线实验</span>
            </div>
            <div>
              <strong>05</strong>
              <span>项阶段项目</span>
            </div>
          </div>
        </article>
        <HeroArm />
      </section>

      <section className="section">
        <div className="section-head">
          <small>00 / LEARNING GUIDE</small>
          <h2>三步开始学习</h2>
        </div>
        <div className="grid-3">
          <Link className="card" to="/guide">
            <small>STEP 01</small>
            <h3>读学习指南</h3>
            <p>按背景选路线、每周节奏、每讲读法与阶段项目验收标准。</p>
          </Link>
          <Link className="card" to="/labs/arm">
            <small>STEP 02</small>
            <h3>做第一个实验</h3>
            <p>拖动机械臂目标到不可达区域，理解工作空间边界。</p>
          </Link>
          <Link className="card" to="/routes">
            <small>STEP 03</small>
            <h3>锁定一条路线</h3>
            <p>零基础 / 视觉 / VLA / RL / 导航 / Agent，勾选完成进度。</p>
          </Link>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <small>01 / INTERACTIVE LABS</small>
          <h2>在线实验室</h2>
        </div>
        <div className="grid-3">
          {labs.map((lab) => (
            <LabCard key={lab.id} lab={lab} />
          ))}
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <small>02 / START HERE</small>
          <h2>从第一讲开始</h2>
        </div>
        <div className="grid-2">
          {lectures.slice(0, 4).map((lecture) => (
            <LectureCard key={lecture.id} lecture={lecture} />
          ))}
        </div>
        <div style={{ marginTop: 16 }}>
          <Link className="btn" to="/courses">
            全部课程 →
          </Link>
        </div>
      </section>
    </>
  );
}
