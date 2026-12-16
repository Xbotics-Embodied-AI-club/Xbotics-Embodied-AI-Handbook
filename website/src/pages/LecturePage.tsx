import { Link, useParams } from 'react-router-dom';
import { useEffect, useState } from 'react';
import { MarkdownView } from '../components/MarkdownView';
import { REPO_URL, getLab, getLecture, lectureLabel, lectures } from '../data/course';
import { loadProgress, saveProgress, toggleId } from '../lib/progress';
import { loadLectureMarkdown } from '../generated/lectures';

export function LecturePage() {
  const { id } = useParams();
  const lectureId = Number(id);
  const lecture = getLecture(lectureId);
  const [progress, setProgress] = useState(loadProgress);
  const [markdown, setMarkdown] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    loadLectureMarkdown(lectureId)
      .then((text) => {
        if (!cancelled) setMarkdown(text);
      })
      .catch(() => {
        if (!cancelled) setMarkdown('');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [lectureId]);

  if (!lecture) {
    return (
      <div className="box">
        <p>未找到该讲次。</p>
        <Link className="btn" to="/courses">
          返回课程列表
        </Link>
      </div>
    );
  }

  const current = lecture;
  const lab = current.labId ? getLab(current.labId) : null;
  const prev = lectures.find((l) => l.id === current.id - 1);
  const next = lectures.find((l) => l.id === current.id + 1);
  const done = progress.done.includes(current.id);
  const starred = progress.starred.includes(current.id);
  const prompt = [
    '你是具身智能助教。请基于下列公开章节帮助我学习、复现或排错。',
    `章节：${lectureLabel(current.id)} ${current.title}`,
    `公开来源：${REPO_URL}/blob/main/${current.path}`,
    '请不要要求我上传本地日志或私密数据。先给出最小可执行步骤与失败排查清单。',
  ].join('\n');

  function markDone() {
    const nextState = { ...progress, done: toggleId(progress.done, current.id) };
    saveProgress(nextState);
    setProgress(nextState);
  }

  function markStar() {
    const nextState = { ...progress, starred: toggleId(progress.starred, current.id) };
    saveProgress(nextState);
    setProgress(nextState);
  }

  function downloadNotes() {
    const body = [
      `# ${lectureLabel(current.id)} ${current.title}`,
      '',
      current.summary,
      '',
      '## 自测',
      current.quiz,
      '',
      '## 参考答案',
      current.answer,
      '',
      '## 实验记录',
      '- 参数',
      '- 结果',
      '- 失败原因',
      '',
      REPO_URL,
    ].join('\n');
    const blob = new Blob([body], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${lectureLabel(current.id)}-notes.md`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  async function copyMarkdown() {
    try {
      await navigator.clipboard.writeText(markdown);
    } catch {
      // clipboard may be denied; reading still works
    }
  }

  async function copyPrompt() {
    try {
      await navigator.clipboard.writeText(prompt);
    } catch {
      // ignore
    }
  }

  return (
    <article className="box">
      <Link to="/courses">← 全部课程</Link>
      <div className="section-head" style={{ marginTop: 12 }}>
        <small>
          {lectureLabel(current.id)} / {current.partTitle}
        </small>
        <h2>{current.title}</h2>
      </div>
      <div className="meta-row">
        <span className="chip">阅读难度 {current.readingDifficulty}/5</span>
        <span className="chip">复现难度 {current.reproduceDifficulty}/5</span>
        <span className="chip">{current.device}</span>
        <span className="chip">正文来源 · 仓库原稿</span>
      </div>
      <div className="meta-row" style={{ marginTop: 10 }}>
        {[
          '成果预览',
          '学习目标',
          '前置与设备',
          '核心原理',
          '动手实验',
          '最小示例',
          '完整实验',
          '失败复盘',
          '自测拓展',
        ].map((label) => (
          <span className="chip ok" key={label}>
            {label}
          </span>
        ))}
      </div>

      <section style={{ marginTop: 20 }}>
        <h3>成果预览</h3>
        <p>{current.summary}</p>
      </section>
      <section>
        <h3>学习目标与自测</h3>
        <p>{current.quiz}</p>
        <details>
          <summary>查看参考答案</summary>
          <p>{current.answer}</p>
        </details>
      </section>

      <div className="lesson-nav">
        {lab && (
          <Link className="btn primary" to={lab.path}>
            动手实验 · {lab.title}
          </Link>
        )}
        {current.code && (
          <a className="btn" href={`${REPO_URL}/tree/main/${current.code}`} target="_blank" rel="noreferrer">
            完整实验代码
          </a>
        )}
        {current.pdf && (
          <a className="btn" href={`${REPO_URL}/blob/main/${current.pdf}`} target="_blank" rel="noreferrer">
            PDF
          </a>
        )}
        <button type="button" className="btn" onClick={markDone}>
          {done ? '✓ 已完成 · 撤销' : '标记完成'}
        </button>
        <button type="button" className="btn" onClick={markStar}>
          {starred ? '★ 已收藏' : '☆ 收藏'}
        </button>
        <button type="button" className="btn" onClick={downloadNotes}>
          下载笔记
        </button>
        <button type="button" className="btn" onClick={copyMarkdown}>
          复制 Markdown
        </button>
        <button type="button" className="btn" onClick={copyPrompt}>
          复制学习提示词
        </button>
      </div>

      <hr style={{ margin: '28px 0', border: 0, borderTop: '1px solid var(--line)' }} />
      <h3>核心原理与正文</h3>
      {loading ? (
        <p>正在加载正文…</p>
      ) : markdown.trim() ? (
        <MarkdownView content={markdown} />
      ) : (
        <p className="chip warn">正文缺失或尚未生成，请检查 `website/scripts/generate-content.mjs`。</p>
      )}

      <div className="lesson-nav">
        {prev && (
          <Link className="btn" to={`/courses/${prev.id}`}>
            ← 上一讲
          </Link>
        )}
        {next ? (
          <Link className="btn" to={`/courses/${next.id}`}>
            下一讲 →
          </Link>
        ) : (
          <Link className="btn" to="/projects">
            综合实战 →
          </Link>
        )}
      </div>
    </article>
  );
}
