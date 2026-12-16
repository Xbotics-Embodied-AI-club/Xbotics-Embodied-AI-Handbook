export type Difficulty = 1 | 2 | 3 | 4 | 5;

export type LectureMeta = {
  id: number;
  slug: string;
  title: string;
  part: number;
  partTitle: string;
  path: string;
  code?: string | null;
  pdf?: string | null;
  readingDifficulty: Difficulty;
  reproduceDifficulty: Difficulty;
  labId?: string | null;
  device: string;
  summary: string;
  quiz: string;
  answer: string;
};

export type LabMeta = {
  id: string;
  title: string;
  description: string;
  minutes: number;
  difficulty: Difficulty;
  device: string;
  runMode: string;
  kind: '教学示意' | '数值计算' | '录像回放';
  lectureId: number;
  path: string;
};

export type RouteMeta = {
  id: string;
  title: string;
  description: string;
  lectureIds: number[];
  deliverable: string;
};

export type ProjectMeta = {
  id: string;
  title: string;
  lectureIds: number[];
  labId: string;
  inputs: string;
  actions: string;
  deliverable: string;
  success: string;
  failureExample: string;
};

export const PARTS = [
  { id: 1, title: '系统基础', lectures: [1, 2, 3, 4] },
  { id: 2, title: '视觉操作', lectures: [5, 6, 7] },
  { id: 3, title: '端到端策略', lectures: [8, 9, 10, 11, 12, 13] },
  { id: 4, title: '强化学习', lectures: [14, 15, 16] },
  { id: 5, title: '视觉语言导航', lectures: [17, 18] },
  { id: 6, title: '前沿综合', lectures: [19, 20, 21] },
] as const;

export const REPO_URL =
  'https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-AI-Handbook';

export const GUIDE_URL =
  'https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-Guide';

export const lectures: LectureMeta[] = [
  {
    id: 1,
    slug: 'introduction',
    title: '具身智能导论',
    part: 1,
    partTitle: '系统基础',
    path: 'docs/part1-system-basics/01-introduction.md',
    code: 'code/lecture01',
    readingDifficulty: 1,
    reproduceDifficulty: 1,
    labId: 'agent',
    device: 'CPU · 浏览器',
    summary:
      '把抓取分成观察、决策、执行和再次观察。只有后一次观察能够改变下一步动作，系统才真正利用了反馈。',
    quiz: '遮挡目标时，机器人应继续夹取吗？',
    answer: '先重新观察。没有可靠目标时，继续执行会把感知错误传给动作。',
  },
  {
    id: 2,
    slug: 'ros2-architecture',
    title: '机器人系统架构：硬件、软件与 ROS2',
    part: 1,
    partTitle: '系统基础',
    path: 'docs/part1-system-basics/02-ros2-architecture.md',
    code: 'code/lecture02',
    readingDifficulty: 2,
    reproduceDifficulty: 2,
    device: 'CPU · ROS 2（可选）',
    summary:
      '相机发布观测，任务节点选择技能，控制器执行指令。区分持续传输的状态与需要反馈、取消的长任务。',
    quiz: '图像流与一段可取消的搬运任务分别适合哪种通信方式？',
    answer: '图像用 Topic，搬运可用 Action。给观测附时间戳，防止执行过期目标。',
  },
  {
    id: 3,
    slug: 'robot-body-control',
    title: '机器人本体与控制基础',
    part: 1,
    partTitle: '系统基础',
    path: 'docs/part1-system-basics/03-robot-body-control.md',
    code: 'code/lecture03',
    readingDifficulty: 2,
    reproduceDifficulty: 2,
    labId: 'pd',
    device: 'CPU · 浏览器',
    summary:
      '位置误差驱动关节接近目标，速度反馈抑制振荡。比例增益影响响应速度，阻尼不足时目标附近可能反复摆动。',
    quiz: '固定比例增益，逐渐增加阻尼，超调和到达时间如何变化？',
    answer: '超调通常减小。阻尼过大也会拖慢响应，不能只看峰值。',
  },
  {
    id: 4,
    slug: 'sensors-coordinates',
    title: '传感器、坐标系与相机模型',
    part: 1,
    partTitle: '系统基础',
    path: 'docs/part1-system-basics/04-sensors-coordinates.md',
    code: 'code/lecture04',
    readingDifficulty: 3,
    reproduceDifficulty: 2,
    labId: 'arm',
    device: 'CPU · 浏览器',
    summary:
      '同一点在相机系和基座系具有不同坐标。先用深度和内参反投影，再用外参做刚体变换。',
    quiz: '深度以毫米记录，外参平移以米记录，直接相加会怎样？',
    answer: '尺度不一致。先统一单位，再用已知点检查变换方向。',
  },
  {
    id: 5,
    slug: 'simulation',
    title: '仿真环境与操作任务搭建',
    part: 2,
    partTitle: '视觉操作',
    path: 'docs/part2-vision-manipulation/05-simulation.md',
    code: 'code/lecture05',
    readingDifficulty: 2,
    reproduceDifficulty: 3,
    labId: 'arm',
    device: 'CPU · MuJoCo（可选）',
    summary:
      '先定义初始状态、动作范围、终止条件与成功判据。把目标放到工作空间之外，检查系统是否能识别失败。',
    quiz: '拖出机械臂的工作空间，末端为什么停在边界？',
    answer: '两杆长度和限定最大距离，长度差的绝对值限定最小距离。',
  },
  {
    id: 6,
    slug: 'pose-estimation',
    title: '机器人感知与位姿估计',
    part: 2,
    partTitle: '视觉操作',
    path: 'docs/part2-vision-manipulation/06-pose-estimation.md',
    code: 'code/lecture06',
    readingDifficulty: 3,
    reproduceDifficulty: 3,
    device: 'CPU/GPU · 待核实',
    summary:
      '二维框中心只能提供图像位置。抓取还需要深度、表面朝向和夹爪可接近方向。',
    quiz: '透明杯中心的深度缺失，怎样避免直接下发错误位置？',
    answer: '检查有效深度比例，换视角或使用可靠几何特征重新估计，再验证空间位置。',
  },
  {
    id: 7,
    slug: 'manipulation-skills',
    title: '操作技能：抓取、放置与失败恢复',
    part: 2,
    partTitle: '视觉操作',
    path: 'docs/part2-vision-manipulation/07-manipulation-skills.md',
    code: 'code/lecture07',
    readingDifficulty: 3,
    reproduceDifficulty: 3,
    labId: 'agent',
    device: 'CPU · 仿真/真机（可选）',
    summary:
      '按接近、夹取、验证、搬运、释放组织技能。每步都应有成功条件和超时分支。',
    quiz: '夹爪闭合后如何判断抓取成功？',
    answer: '联合夹爪开度、接触反馈和物体是否随末端抬起判断。设置重试上限。',
  },
  {
    id: 8,
    slug: 'e2e-policy-intro',
    title: '端到端策略导论',
    part: 3,
    partTitle: '端到端策略',
    path: 'docs/part3-end-to-end/08-端到端策略导论.md',
    code: 'code/vla/1_policy_rollout',
    pdf: 'docs/part3-end-to-end/pdf/第8讲_端到端策略导论.pdf',
    readingDifficulty: 2,
    reproduceDifficulty: 2,
    labId: 'imitation',
    device: 'CPU · 浏览器',
    summary:
      '模块化方法显式传递位姿和目标，策略学习直接从观测预测动作。比较二者时应固定初始条件。',
    quiz: '只比较两次成功视频能判断哪种策略更可靠吗？',
    answer: '不能。需要相同任务分布、多次试验、成功率和失败分类。',
  },
  {
    id: 9,
    slug: 'data-loop',
    title: '操作数据闭环',
    part: 3,
    partTitle: '端到端策略',
    path: 'docs/part3-end-to-end/09-操作数据闭环.md',
    code: 'code/vla/2_data_collection',
    pdf: 'docs/part3-end-to-end/pdf/第9讲_操作数据闭环.pdf',
    readingDifficulty: 3,
    reproduceDifficulty: 3,
    labId: 'replay',
    device: 'CPU · 浏览器',
    summary:
      '一次连续示范构成一个 episode。将相机、状态与动作放在同一时间轴上检查，尤其注意夹取瞬间。',
    quiz: '相机落后两个采样周期会给训练带来什么问题？',
    answer: '模型可能把早期画面和后续动作错误配对。先检查时钟与延迟，再重新对齐。',
  },
  {
    id: 10,
    slug: 'imitation-learning',
    title: '模仿学习实战',
    part: 3,
    partTitle: '端到端策略',
    path: 'docs/part3-end-to-end/10-模仿学习实战.md',
    code: 'code/vla/3_imitation_learning',
    pdf: 'docs/part3-end-to-end/pdf/第10讲_模仿学习实战.pdf',
    readingDifficulty: 4,
    reproduceDifficulty: 4,
    labId: 'imitation',
    device: 'GPU（训练）· 浏览器（示意）',
    summary:
      'ACT 联合预测一段动作。扩散策略从带噪动作逐步恢复轨迹，流匹配学习随时间变化的速度场。',
    quiz: '动作块预测 20 步，每次只执行 5 步，有什么好处？',
    answer: '每 5 步就可用新观测重新规划，减少开环误差，但会增加推理频率。',
  },
  {
    id: 11,
    slug: 'vla-models-overview',
    title: 'VLA 模型导览',
    part: 3,
    partTitle: '端到端策略',
    path: 'docs/part3-end-to-end/11-VLA模型导览.md',
    code: 'code/vla/4_vla_inference',
    pdf: 'docs/part3-end-to-end/pdf/第11讲_VLA模型导览.pdf',
    readingDifficulty: 3,
    reproduceDifficulty: 4,
    labId: 'agent',
    device: 'GPU · 待核实',
    summary:
      '图像提供场景，语言指定目标，动作头输出可执行表示。相同图像配不同指令可以检验语言条件是否起作用。',
    quiz: '如何检查策略是否忽略物体颜色？',
    answer: '固定场景，仅改变颜色指令，交换物体位置复测，排除位置偏好。',
  },
  {
    id: 12,
    slug: 'vla-finetune',
    title: 'VLA 微调实战',
    part: 3,
    partTitle: '端到端策略',
    path: 'docs/part3-end-to-end/12-VLA微调实战.md',
    code: 'code/vla/5_vla_finetune',
    pdf: 'docs/part3-end-to-end/pdf/第12讲_VLA微调实战.pdf',
    readingDifficulty: 5,
    reproduceDifficulty: 5,
    labId: 'replay',
    device: 'GPU · 真机（可选）',
    summary:
      '先核对相机键名、动作维度、单位和归一化统计，再做小批次训练。离线误差与闭环成功率应分别记录。',
    quiz: '为什么离线损失下降，仿真仍可能失败？',
    answer: '闭环状态会随动作变化，训练数据可能没有覆盖偏离示范后的恢复状态。',
  },
  {
    id: 13,
    slug: 'vla-frontier',
    title: 'VLA 前沿',
    part: 3,
    partTitle: '端到端策略',
    path: 'docs/part3-end-to-end/13-VLA前沿.md',
    code: null,
    pdf: 'docs/part3-end-to-end/pdf/第13讲_VLA前沿.pdf',
    readingDifficulty: 5,
    reproduceDifficulty: 5,
    labId: 'imitation',
    device: '待核实',
    summary:
      '长任务中，动作预测、历史记忆和推理延迟相互影响。先建立时间预算，再判断瓶颈。',
    quiz: '20 Hz 控制每步有多少时间？',
    answer: '每步 50 ms。还需扣除感知和通信时间，异步推理时要记录动作对应的观测时间。',
  },
  {
    id: 14,
    slug: 'rl-intro',
    title: '强化学习入门',
    part: 4,
    partTitle: '强化学习',
    path: 'docs/part4-reinforcement-learning/14-强化学习入门.md',
    code: 'code/rl/1_rl_basics',
    pdf: 'docs/part4-reinforcement-learning/pdf/第14讲_强化学习入门.pdf',
    readingDifficulty: 4,
    reproduceDifficulty: 4,
    labId: 'pd',
    device: 'GPU · 仿真',
    summary:
      '策略梯度提高高回报动作的概率。PPO 用裁剪目标限制部分更新带来的收益，评估时需同时观察任务指标。',
    quiz: '训练回报升高是否意味着走得更稳？',
    answer: '还要测试摔倒率、速度误差与外部扰动恢复。奖励可能鼓励非预期行为。',
  },
  {
    id: 15,
    slug: 'grpo-posttraining',
    title: 'GRPO 后训练',
    part: 4,
    partTitle: '强化学习',
    path: 'docs/part4-reinforcement-learning/15-GRPO后训练.md',
    code: 'code/rl/2_grpo_posttraining',
    pdf: 'docs/part4-reinforcement-learning/pdf/第15讲_GRPO后训练.pdf',
    readingDifficulty: 5,
    reproduceDifficulty: 5,
    labId: 'agent',
    device: 'GPU · 待核实',
    summary:
      '对同一问题采样多个候选，用组内相对奖励区分表现。奖励设计决定了策略能够利用哪些信号。',
    quiz: '同组所有候选得到相同奖励会怎样？',
    answer: '基于组内差异的优势信号消失。检查任务难度和奖励分辨率。',
  },
  {
    id: 16,
    slug: 'offpolicy-real-rl',
    title: 'Off-policy 强化学习',
    part: 4,
    partTitle: '强化学习',
    path: 'docs/part4-reinforcement-learning/16-真机强化学习.md',
    code: 'code/rl/3_offpolicy',
    pdf: 'docs/part4-reinforcement-learning/pdf/第16讲_真机强化学习.pdf',
    readingDifficulty: 5,
    reproduceDifficulty: 5,
    labId: 'replay',
    device: '真机/仿真 · 待核实',
    summary:
      '经验回放允许复用旧策略采集的转移。记录来源和终止原因，避免把超时与真实终止混淆。',
    quiz: '为什么需要保留失败轨迹？',
    answer: '失败转移有助于估计低价值区域，也能揭示数据没有覆盖的恢复动作。',
  },
  {
    id: 17,
    slug: 'vln-theory',
    title: '视觉语言导航：任务与基准',
    part: 5,
    partTitle: '视觉语言导航',
    path: 'docs/part5-vln/17-vln-theory.md',
    code: 'code/lecture17',
    readingDifficulty: 3,
    reproduceDifficulty: 3,
    labId: 'nav',
    device: 'CPU · 浏览器',
    summary:
      '成功率关注是否到达，SPL 同时考虑成功和路径效率。相同终点下绕路更长的成功轨迹得分更低。',
    quiz: '最短路 6 步，实际 9 步且成功，单次 SPL 是多少？',
    answer: '6 / 9，约 0.667。若失败则为 0。',
  },
  {
    id: 18,
    slug: 'vln-practice',
    title: '视觉语言导航：方法与实践',
    part: 5,
    partTitle: '视觉语言导航',
    path: 'docs/part5-vln/18-vln-practice.md',
    code: 'code/lecture18',
    readingDifficulty: 4,
    reproduceDifficulty: 4,
    labId: 'nav',
    device: 'CPU · 浏览器 / Habitat（可选）',
    summary:
      '将语言目标定位到地图后，规划器寻找可行路线。新观测改变障碍地图时应重新规划。',
    quiz: '在路径上添加障碍后，最短路会缩短吗？',
    answer: '固定起终点且只删去可行边时，最短路只能保持、变长或不可达。',
  },
  {
    id: 19,
    slug: 'embodied-agent',
    title: 'Embodied Agent',
    part: 6,
    partTitle: '前沿综合',
    path: 'docs/part6-agent-world-model/19-embodied-agent.md',
    code: 'code/lecture19',
    readingDifficulty: 3,
    reproduceDifficulty: 3,
    labId: 'agent',
    device: 'CPU · 浏览器',
    summary:
      '将语言意图转换成有前置条件的技能序列。执行器返回结果，调度器据此决定重试或终止。',
    quiz: '为什么不能把生成的计划直接当成执行结果？',
    answer: '计划只表达意图，必须用观测验证目标状态，尤其要处理遮挡和夹取失败。',
  },
  {
    id: 20,
    slug: 'world-model',
    title: '世界模型与数据飞轮',
    part: 6,
    partTitle: '前沿综合',
    path: 'docs/part6-agent-world-model/20-world-model.md',
    code: 'code/lecture20',
    readingDifficulty: 5,
    reproduceDifficulty: 5,
    labId: 'imitation',
    device: 'GPU · 待核实',
    summary:
      '动作条件世界模型预测给定动作后的未来状态。对比预测和真实结果，可以定位值得补采的数据。',
    quiz: '预测视频很清晰就说明模型理解动作吗？',
    answer: '还应改变动作并检查预测变化，比较真实轨迹误差和任务结果。',
  },
  {
    id: 21,
    slug: 'frontier-progress',
    title: '前沿进展与综合答辩',
    part: 6,
    partTitle: '前沿综合',
    path: 'docs/part6-agent-world-model/21-frontier-progress.md',
    code: 'code/lecture21',
    readingDifficulty: 5,
    reproduceDifficulty: 4,
    labId: 'nav',
    device: '综合 · 待核实',
    summary:
      '将导航终点与操作工作空间连接起来。记录导航、定位、抓取、放置各阶段的独立结果。',
    quiz: '导航成功却无法抓取，先排查什么？',
    answer: '检查底盘停止位姿、目标可达性、遮挡和坐标变换。保留失败样例用于复测。',
  },
];

export const labs: LabMeta[] = [
  {
    id: 'arm',
    title: '机械臂运动学',
    description: '拖动目标，探索两连杆的可达空间，观察不可达提示与肘部切换。',
    minutes: 5,
    difficulty: 1,
    device: 'CPU · 浏览器',
    runMode: '离线数值计算',
    kind: '数值计算',
    lectureId: 5,
    path: '/labs/arm',
  },
  {
    id: 'pd',
    title: 'PD 控制器',
    description: '调整 Kp / Kd，观察超调与稳定时间。',
    minutes: 5,
    difficulty: 2,
    device: 'CPU · 浏览器',
    runMode: '离线数值计算',
    kind: '数值计算',
    lectureId: 3,
    path: '/labs/pd',
  },
  {
    id: 'imitation',
    title: '动作生成',
    description: '对比 ACT 动作块、Diffusion 去噪与 Flow Matching 插值。',
    minutes: 8,
    difficulty: 3,
    device: 'CPU · 浏览器',
    runMode: '教学示意（未运行训练模型）',
    kind: '教学示意',
    lectureId: 10,
    path: '/labs/imitation',
  },
  {
    id: 'replay',
    title: '示范数据回放',
    description: '逐帧核对位置、速度和夹爪状态。',
    minutes: 6,
    difficulty: 2,
    device: 'CPU · 浏览器',
    runMode: '合成示范回放',
    kind: '录像回放',
    lectureId: 9,
    path: '/labs/replay',
  },
  {
    id: 'agent',
    title: 'Robot Agent',
    description: '输入搬运指令，观察技能执行、遮挡重试与歧义拒绝。',
    minutes: 8,
    difficulty: 3,
    device: 'CPU · 浏览器',
    runMode: '本地规则演示（无 API Key）',
    kind: '教学示意',
    lectureId: 19,
    path: '/labs/agent',
  },
  {
    id: 'nav',
    title: '网格导航',
    description: '布置障碍，比较最短路与 SPL。',
    minutes: 8,
    difficulty: 2,
    device: 'CPU · 浏览器',
    runMode: '离线数值计算',
    kind: '数值计算',
    lectureId: 18,
    path: '/labs/nav',
  },
];

export const routes: RouteMeta[] = [
  {
    id: 'beginner',
    title: '零基础体验',
    description: '从触达目标到完成一次抓取',
    lectureIds: [1, 3, 5, 7],
    deliverable: '一次抓取流程和失败分析',
  },
  {
    id: 'vision',
    title: '视觉操作',
    description: '理解感知、坐标与操作反馈',
    lectureIds: [1, 2, 3, 4, 5, 6, 7],
    deliverable: '目标定位与抓放演示',
  },
  {
    id: 'vla',
    title: '数据与 VLA',
    description: '检查示范数据，比较动作策略',
    lectureIds: [8, 9, 10, 11, 12, 13],
    deliverable: '数据检查与策略评测报告',
  },
  {
    id: 'rl',
    title: '强化学习',
    description: '建立控制基线，设计训练评测',
    lectureIds: [3, 5, 14, 15, 16],
    deliverable: '控制基线和策略对比',
  },
  {
    id: 'vln',
    title: '视觉语言导航',
    description: '规划路径并计算 SPL',
    lectureIds: [4, 17, 18],
    deliverable: '路径与 SPL 评测',
  },
  {
    id: 'agent',
    title: 'Robot Agent',
    description: '从指令解析到失败恢复',
    lectureIds: [1, 7, 19, 20, 21],
    deliverable: '语言任务执行与恢复记录',
  },
];

export const projects: ProjectMeta[] = [
  {
    id: 'p1',
    title: '基础控制闭环',
    lectureIds: [1, 2, 3, 4],
    labId: 'pd',
    inputs: '三组 PD 参数与阶跃目标',
    actions: '绘制响应曲线，比较超调与收敛时间',
    deliverable: '参数表 + 曲线截图 + 选型理由',
    success: '至少一组进入 ±2% 区间，并说明 trade-off',
    failureExample: 'Kd=0 时持续振荡却只报告“收敛”',
  },
  {
    id: 'p2',
    title: '视觉目标定位与模块化抓取',
    lectureIds: [5, 6, 7],
    labId: 'arm',
    inputs: '5 个可达点与 2 个不可达点',
    actions: '记录可达性判断与抓取前检查条件',
    deliverable: '点位表 + 失败样例 + 恢复策略',
    success: '不可达点被识别并给出边界解释',
    failureExample: '目标越界仍下发开环轨迹',
  },
  {
    id: 'p3',
    title: '端到端操作策略学习',
    lectureIds: [8, 9, 10, 11, 12, 13],
    labId: 'imitation',
    inputs: '同一段合成示范与三种动作生成方式',
    actions: '对照动作块、去噪与流插值差异',
    deliverable: '对照笔记；进阶可按 L12 独立报告闭环结果',
    success: '能解释三种方法的中间表示差异',
    failureExample: '把教学示意截图当作真实模型复现证据',
  },
  {
    id: 'p4',
    title: '语言驱动导航评测',
    lectureIds: [17, 18],
    labId: 'nav',
    inputs: '三张地图（含至少一张不可达）',
    actions: '计算成功率与平均 SPL',
    deliverable: '地图配置 + SPL 表 + 失败复盘',
    success: '最短 6、实际 9 且成功时 SPL≈0.667',
    failureExample: '失败轨迹仍按成功路径计分',
  },
  {
    id: 'p5',
    title: '移动 + 操作综合答辩',
    lectureIds: [19, 20, 21],
    labId: 'agent',
    inputs: '导航终点与搬运指令，可选遮挡',
    actions: '先导航再模拟搬运，记录阶段结果与重试',
    deliverable: '阶段日志、失败原因、重试策略与接口说明',
    success: '能定位失败阶段并导出复盘记录',
    failureExample: '把计划文本直接当成执行成功证据',
  },
];

export function getLecture(id: number) {
  return lectures.find((l) => l.id === id);
}

export function getLab(id: string) {
  return labs.find((l) => l.id === id);
}

export function lectureLabel(id: number) {
  return `L${String(id).padStart(2, '0')}`;
}
