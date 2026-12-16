import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { MarkdownView } from '../components/MarkdownView';

export function GuidePage() {
  const [markdown, setMarkdown] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    import('../generated/learning-guide.md?raw')
      .then((mod) => {
        if (!cancelled) setMarkdown(mod.default);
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
  }, []);

  return (
    <article className="box">
      <div className="section-head">
        <small>HOW TO LEARN</small>
        <h2>完整学习指南</h2>
      </div>
      <div className="lesson-nav" style={{ marginBottom: 16 }}>
        <Link className="btn primary" to="/routes">
          选择学习路线
        </Link>
        <Link className="btn" to="/labs">
          先做在线实验
        </Link>
        <Link className="btn" to="/courses/1">
          从 L01 开始
        </Link>
      </div>
      {loading ? (
        <p>正在加载指南…</p>
      ) : markdown.trim() ? (
        <MarkdownView content={markdown} />
      ) : (
        <p>
          指南文件尚未生成。请运行 <code>npm run content</code>，或直接阅读仓库{' '}
          <code>docs/learning-guide.md</code>。
        </p>
      )}
    </article>
  );
}
