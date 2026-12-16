import { GUIDE_URL, REPO_URL } from '../data/course';

export function CommunityPage() {
  return (
    <div className="box">
      <div className="section-head">
        <small>COMMUNITY</small>
        <h2>社区与贡献</h2>
      </div>
      <p>
        本站服务教学体验：课程正文、代码与署名仍以仓库原稿为准。欢迎通过 GitHub Issue / PR
        反馈实验问题与文稿勘误。
      </p>
      <ul>
        <li>
          教材仓库：{' '}
          <a href={REPO_URL} target="_blank" rel="noreferrer">
            Xbotics-Embodied-AI-Handbook
          </a>
        </li>
        <li>
          社区路线与资源：{' '}
          <a href={GUIDE_URL} target="_blank" rel="noreferrer">
            Xbotics-Embodied-Guide
          </a>
        </li>
        <li>
          贡献流程：仓库根目录 <code>CONTRIBUTING.md</code>
        </li>
      </ul>
      <p className="chip">当前没有公开报名活动，故不展示报名按钮。</p>
    </div>
  );
}
