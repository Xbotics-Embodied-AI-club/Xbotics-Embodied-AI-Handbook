import { useEffect, useState } from 'react';
import { Link, NavLink, Outlet } from 'react-router-dom';
import { REPO_URL } from '../data/course';

const links = [
  { to: '/', label: '首页', end: true },
  { to: '/guide', label: '学习指南' },
  { to: '/routes', label: '学习路线' },
  { to: '/courses', label: '系统课程' },
  { to: '/labs', label: '在线实验' },
  { to: '/projects', label: '实战项目' },
  { to: '/community', label: '社区' },
];

export function Layout() {
  const [open, setOpen] = useState(false);
  const [reduceMotion, setReduceMotion] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle('reduce-motion', reduceMotion);
  }, [reduceMotion]);

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">
        跳到正文
      </a>
      <header className="site-header">
        <div className="container inner">
          <Link className="logo" to="/" onClick={() => setOpen(false)}>
            Xbotics <b>Lab</b>
          </Link>
          <nav className="nav-desktop" aria-label="主导航">
            {links.map((item) => (
              <NavLink key={item.to} to={item.to} end={item.end}>
                {item.label}
              </NavLink>
            ))}
          </nav>
          <div className="header-actions">
            <label className="chip" title="减少动画">
              <input
                type="checkbox"
                checked={reduceMotion}
                onChange={(e) => setReduceMotion(e.target.checked)}
              />{' '}
              减少动画
            </label>
            <a className="btn" href={REPO_URL} target="_blank" rel="noreferrer">
              GitHub
            </a>
            <button
              type="button"
              className="menu-toggle"
              aria-expanded={open}
              aria-controls="mobile-nav"
              onClick={() => setOpen((v) => !v)}
            >
              菜单
            </button>
          </div>
        </div>
        <div className="container">
          <nav
            id="mobile-nav"
            className={`nav-mobile${open ? ' open' : ''}`}
            aria-label="手机导航"
          >
            {links.map((item) => (
              <NavLink key={item.to} to={item.to} end={item.end} onClick={() => setOpen(false)}>
                {item.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main id="main">
        <div className="container">
          <Outlet />
        </div>
      </main>
      <footer className="site-footer">
        <div className="container">
          Xbotics · 开源具身智能交互实验室 · 教材正文来自仓库原稿，生成内容不反向覆盖
        </div>
      </footer>
    </div>
  );
}
