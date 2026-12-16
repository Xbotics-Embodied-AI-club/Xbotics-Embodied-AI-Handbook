import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '../..');
const outDir = path.resolve(__dirname, '../src/generated');
const contentDir = path.join(outDir, 'lectures');
const publicAssets = path.resolve(__dirname, '../public/repo-assets');

const lectures = [
  { id: 1, path: 'docs/part1-system-basics/01-introduction.md' },
  { id: 2, path: 'docs/part1-system-basics/02-ros2-architecture.md' },
  { id: 3, path: 'docs/part1-system-basics/03-robot-body-control.md' },
  { id: 4, path: 'docs/part1-system-basics/04-sensors-coordinates.md' },
  { id: 5, path: 'docs/part2-vision-manipulation/05-simulation.md' },
  { id: 6, path: 'docs/part2-vision-manipulation/06-pose-estimation.md' },
  { id: 7, path: 'docs/part2-vision-manipulation/07-manipulation-skills.md' },
  { id: 8, path: 'docs/part3-end-to-end/08-端到端策略导论.md' },
  { id: 9, path: 'docs/part3-end-to-end/09-操作数据闭环.md' },
  { id: 10, path: 'docs/part3-end-to-end/10-模仿学习实战.md' },
  { id: 11, path: 'docs/part3-end-to-end/11-VLA模型导览.md' },
  { id: 12, path: 'docs/part3-end-to-end/12-VLA微调实战.md' },
  { id: 13, path: 'docs/part3-end-to-end/13-VLA前沿.md' },
  { id: 14, path: 'docs/part4-reinforcement-learning/14-强化学习入门.md' },
  { id: 15, path: 'docs/part4-reinforcement-learning/15-GRPO后训练.md' },
  { id: 16, path: 'docs/part4-reinforcement-learning/16-真机强化学习.md' },
  { id: 17, path: 'docs/part5-vln/17-vln-theory.md' },
  { id: 18, path: 'docs/part5-vln/18-vln-practice.md' },
  { id: 19, path: 'docs/part6-agent-world-model/19-embodied-agent.md' },
  { id: 20, path: 'docs/part6-agent-world-model/20-world-model.md' },
  { id: 21, path: 'docs/part6-agent-world-model/21-frontier-progress.md' },
];

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyAsset(repoRel) {
  const decoded = decodeURIComponent(repoRel);
  const src = path.join(root, decoded);
  if (!fs.existsSync(src) || !fs.statSync(src).isFile()) return false;
  const dest = path.join(publicAssets, decoded);
  ensureDir(path.dirname(dest));
  fs.copyFileSync(src, dest);
  return decoded;
}

function rewriteLinks(markdown, sourceRel, assetStats) {
  const sourceDir = path.posix.dirname(sourceRel.replaceAll('\\', '/'));
  return markdown.replace(/(!?\[[^\]]*]\()([^)\s]+)(\))/g, (full, prefix, target, suffix) => {
    if (/^(https?:|data:|mailto:|#)/i.test(target)) return full;
    const cleaned = target.split('#')[0];
    const hash = target.includes('#') ? `#${target.split('#').slice(1).join('#')}` : '';
    const absFromRepo = path.posix.normalize(path.posix.join(sourceDir, cleaned));
    if (/\.(png|jpe?g|gif|webp|svg|mp4|pdf)$/i.test(cleaned)) {
      assetStats.total += 1;
      const copiedAs = copyAsset(absFromRepo);
      const toWebPath = (repoPath) =>
        repoPath
          .split(path.sep)
          .join('/')
          .split('/')
          .map((seg) => encodeURIComponent(seg))
          .join('/');
      if (copiedAs) {
        assetStats.copied += 1;
        return `${prefix}/repo-assets/${toWebPath(copiedAs)}${hash}${suffix}`;
      }
      const decoded = decodeURIComponent(absFromRepo);
      assetStats.missing.push(decoded);
      return `${prefix}/repo-assets/${toWebPath(decoded)}${hash}${suffix}`;
    }
    return `${prefix}${target}${suffix}`;
  });
}

function checkDuplicateIds(ids) {
  const seen = new Set();
  const dup = [];
  for (const id of ids) {
    if (seen.has(id)) dup.push(id);
    seen.add(id);
  }
  return dup;
}

ensureDir(contentDir);
ensureDir(publicAssets);

const inventory = [];
const missing = [];
const assetStats = { total: 0, copied: 0, missing: [] };
const ids = lectures.map((l) => l.id);
const duplicates = checkDuplicateIds(ids);
if (duplicates.length) {
  console.error('Duplicate lecture ids:', duplicates.join(', '));
  process.exit(1);
}
if (ids.length !== 21 || Math.min(...ids) !== 1 || Math.max(...ids) !== 21) {
  console.error('Lecture ids must be exactly 1..21');
  process.exit(1);
}

for (const lecture of lectures) {
  const abs = path.join(root, lecture.path);
  const exists = fs.existsSync(abs);
  let markdown = '';
  let bytes = 0;
  let nonEmpty = false;
  if (!exists) {
    missing.push(lecture);
    markdown = `# 第 ${lecture.id} 讲\n\n> 正文文件缺失：\`${lecture.path}\`。请在仓库原稿中补齐后再生成站点内容。\n`;
  } else {
    const raw = fs.readFileSync(abs, 'utf8');
    bytes = Buffer.byteLength(raw, 'utf8');
    nonEmpty = raw.trim().length > 0;
    if (!nonEmpty) missing.push(lecture);
    markdown = rewriteLinks(raw, lecture.path.replaceAll('\\', '/'), assetStats);
  }

  const outFile = path.join(contentDir, `l${String(lecture.id).padStart(2, '0')}.md`);
  fs.writeFileSync(outFile, markdown, 'utf8');
  inventory.push({
    id: lecture.id,
    source: lecture.path,
    generated: path.relative(root, outFile).replaceAll('\\', '/'),
    exists,
    nonEmpty,
    bytes,
  });
}

const guideSrc = path.join(root, 'docs/learning-guide.md');
if (fs.existsSync(guideSrc)) {
  let guideMd = fs.readFileSync(guideSrc, 'utf8');
  guideMd = rewriteLinks(guideMd, 'docs/learning-guide.md', assetStats);
  fs.writeFileSync(path.join(outDir, 'learning-guide.md'), guideMd, 'utf8');
} else {
  fs.writeFileSync(
    path.join(outDir, 'learning-guide.md'),
    '# 学习指南\n\n> 源文件 `docs/learning-guide.md` 缺失。\n',
    'utf8',
  );
}

const manifest = {
  generatedAt: new Date().toISOString(),
  lectureCount: inventory.length,
  missing: missing.map((m) => m.path),
  assets: {
    referenced: assetStats.total,
    copied: assetStats.copied,
    missing: [...new Set(assetStats.missing)],
  },
  lectures: inventory,
};

fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
fs.writeFileSync(
  path.join(outDir, 'lectures.ts'),
  `/* Auto-generated by scripts/generate-content.mjs — do not edit by hand.
 * Generated files must never overwrite original docs/.
 */

export async function loadLectureMarkdown(id: number): Promise<string> {
  switch (id) {
${inventory
  .map(
    (item) =>
      `    case ${item.id}:\n      return (await import('./lectures/l${String(item.id).padStart(2, '0')}.md?raw')).default;`,
  )
  .join('\n')}
    default:
      return '';
  }
}
`,
);

console.log(
  `Generated ${inventory.length} lectures → ${path.relative(root, outDir)}` +
    (missing.length ? ` (missing/empty: ${missing.length})` : ''),
);
console.log(
  `Assets referenced=${assetStats.total} copied=${assetStats.copied} missing=${assetStats.missing.length}`,
);
