# basketball-clipper

<img src="assets/logo/logo_512.png" width="76" alt="Logo">

篮球录像进球检测与自动剪辑工具。针对比赛录像设计：**自动识别篮筐并标定**（也支持手动框选兜底），自动检测进球时刻、GPU 加速剪辑集锦，并用四臂集成 AI 复核自动给高分候选打 √；镜头中途平移/变焦时自动重新定位篮筐并继续检测。

> Logo：四角括号 = 目标检测 bounding box，中间橙球 = 被锁定的那一次进球。品牌色 墨 `#14171C` / 球橙 `#FF6B2C` / 冷青 `#27D2BF`；资产见 [assets/logo/](assets/logo/)，改动后跑 `python tools/generate_logo_assets.py` 重新生成。

## 核心特性

| 能力 | 关键细节 |
|---|---|
| 篮筐自动标定 | 新增单类 `hoop` YOLO 模型：未手动框选时自动抽帧定位篮筐并设置基准帧；顶部「自动标定」按钮可随时重跑；手动 2 点框选/拖拽仍保留 |
| 镜头漂移自动重标定 | 检测中每约 1 秒复查篮筐位置；确认镜头平移/变焦后暂停过渡帧、自动重设篮筐与基准帧（`GoalDetector.reanchor`），继续检测不漏球 |
| diff 帧差 + YOLO 双通道 | 高召回候选 + 三条进球路径硬否决；每 2 帧推理一次，筐无运动时跳过（约 −40% 耗时） |
| 自适应阈值 + 滚动基准帧 | 30s 预热取 P95 中位数；60s 自动换基准帧 |
| 四臂集成 AI 复核 + 自动 √ | A(手工特征 LGBM) + B(SimCLR 时序) + Flow(SimCLR 光流) + VM(VideoMAE) 加权集成；**只标记不删候选**、人工标记优先；33 场 1893 候选实测精度 **0.9762** / 召回 **0.8029** |
| 逐场分数校准（只抬不降） | 各场分数刻度会整体漂移，按本场 Q0.95 对齐参考刻度 `s' = s + max(0, 0.9087 − Q0.95)`，单场保序、可回退；召回 0.6678 → **0.8029** |
| 审核台 √/× + 1/2/3 分 + 人物归属 | 漏检可补录；人工判误报后自动跳下一条片段；保留进球得分与人物全部确认后自动切换下一个视频；按人物 / 整场导出集锦；全局人物名单跨场次复用 |
| 批量识别 + 边跑边审 | 批量运行中可直接预览/审核当前识别视频，实时片段自动刷新；未标定视频自动尝试标定；标注在收尾统一补写历史 |
| 原画质集锦 + GPU 加速 | NVENC 自动探测（h264_nvenc cq=20 / libx264 crf=18）；HDR 源仅对给人看的产物做 SDR 映射 |
| 视频兼容 + 容错解码 | PyAV：HEVC / moov 后置 / NAL 损坏逐包跳过；FRAME 线程解码（+1.36×） |
| 断点续跑 | 300 帧自动存档；续跑跳过预热，恢复阈值 / 基准帧 / 滚动候选与重锚定后的篮筐框 |
| 历史 + 片段缓存 | 每视频独立 JSON；重启复用预览；标签 / 标定 / 分数 / 人物跨会话恢复 |
| GPU 硬性要求 + 启动自检 | 主线程真实 YOLO 推理自检；CUDA 不可用拒绝检测，不做 CPU 降级 |
| 跨平台 + 自定义缓存 | Windows / Linux；`BBALL_CACHE_ROOT` |

## 环境要求

- Windows / Linux
- Python 3.10+
- NVIDIA GPU（**必需**，推荐 GTX 1650 4G 及以上；CUDA 不可用时服务拒绝检测，不做 CPU 降级）
  - 覆盖 Maxwell（GTX 750/900 系）～ Blackwell（**RTX 50 系**），取决于 torch 构建的算力列表，见下方安装说明
- FFmpeg（含 libx264 + h264_nvenc，由 `imageio-ffmpeg` 自带）

## 快速开始

```bash
# 1. 安装依赖（需 Python 3.10+ / NVIDIA GPU）
pip install -r requirements.txt
# torch 必须用 cu128 且固定 2.7.1：
#   cu121 只编译到 sm_90，RTX 50 系（sm_120）会报 "no kernel image is available"；
#   torch>=2.11 的 cu128 构建移除了 Maxwell/Pascal/Volta，会丢失 GTX 10 系及更老显卡的支持。
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
# 2. 把 YOLO 权重放到 weights/ 目录：
#    weights/basketball_ft.pt  球检测权重（缺失时自动回退 yolov8n.pt 并下载）
#    weights/hoop.pt           篮筐自动标定/漂移跟踪权重（缺失时仅禁用自动标定，仍可手动框选）
#    AI 复核的模型权重 training/model_*.pt 不在仓库内（.gitignore 排除 *.pt），
#    缺失时对应臂自动禁用，检测与人工标记不受影响
# 3. 启动服务
python demo_nicegui.py    # Windows 双击 start.bat / Linux 运行 ./start.sh
# 浏览器打开 http://127.0.0.1:7871
```

**单视频流程**：输入视频路径 → 加载 → 直接点「开始识别」即可（未标定时自动检测篮筐并设置基准帧，也可手动框选或点「自动标定」）→ 识别中遇镜头平移/变焦自动重设篮筐继续检测 → AI 复核自动 √ 高分候选 → 在审核台逐条 √/× + 记 1/2/3 分 + 👤 人物归属（漏检可补录）→ 导出集锦（可按人物筛选）

**批量流程**：输入文件夹 → 逐个标定或留给自动标定（已跑过的文件夹自动回填标定）→ 批量识别（边跑边审）→ 每个视频完成即可流水线查看/标记/分类/导出；当前视频保留进球的得分和人物都确认后自动切到下一个视频

## 项目结构

```
basketball-clipper/
├── demo_nicegui.py         # 入口：NiceGUI 界面 + 全流程编排
├── ui/theme.py             # UI v3 主题与布局样式（设计变量 / 本地字体 / 审核台栅格 / 响应式）
├── app.py                  # YOLO 模型加载与推理
├── tracker.py              # GoalDetector：diff + 自适应阈值 + YOLO 硬否决
├── video_io.py             # PyAV 视频读取（HEVC / moov 后置 / NAL 容错）
├── services/
│   ├── detection.py        # 检测调度 / 进度回调 / 三级日志 / 标记与集锦 / 人物分类
│   ├── hoop_locator.py     # 篮筐自动定位 / 镜头漂移检测（hoop.pt 推理 + 分段重锚定）
│   ├── review_flow.py      # 批量审核自动切下一视频的完成条件与队列选择
│   ├── goal_verifier.py    # 四臂集成 AI 复核：逐候选打分 + 达标自动 √
│   ├── state.py            # 历史记录（含 labels 标签池）/ 断点 / 片段缓存 / 全局人物名单
│   ├── thumbnails.py       # 片段缩略图（按路径+mtime+size 缓存）
│   └── video_utils.py      # 视频元信息 / 帧转码
├── training/               # 离线训练流水线：四臂特征抽取 / 训练 / 集成搜索与阈值标定 / hoop 数据集与训练脚本
├── cutter/ffmpeg_cutter.py # ffmpeg 剪辑（NVENC 探测 / 流拷贝拼接）
├── assets/logo/            # 品牌 Logo：SVG 源文件 / 多尺寸 PNG / favicon.ico / installer.ico
├── start.bat / start.sh    # Windows / Linux 一键启动
├── tests/                  # pytest（351 项）
├── tools/                  # 品牌资产生成（Logo PNG / ico）
└── doc/                    # 文档（算法 / 性能 / FAQ / 训练 / 输出 / 更新日志）
```

## 打包（Windows 安装包）

```bash
# 1. PyInstaller 出 onedir 载荷 → dist\basketball-clipper\（约 5 分钟）
env\Scripts\python.exe -m PyInstaller build_exe.spec --noconfirm

# 2. Inno Setup 编译安装包 → dist\installer\BasketballClipper-Setup-<版本>.exe（约 16 分钟）
"%LOCALAPPDATA%\Programs\Inno Setup 7\ISCC.exe" installer\basketball-clipper.iss
```

**必须用 Inno Setup 7.x，不要用 6.x**：官方 6.x 安装包**不含简体中文语言文件** `Languages\ChineseSimplified.isl`，用 6.x 编译会在 `[Languages]` 直接报 `Couldn't open include file "...\Languages\ChineseSimplified.isl"`；7.x 起才内置简体/繁体中文。本机安装路径 `%LOCALAPPDATA%\Programs\Inno Setup 7\ISCC.exe`（不是 `Program Files`）。

版本号改 [installer/basketball-clipper.iss](installer/basketball-clipper.iss) 的 `#define MyAppVersion`；产物约 2.2 GB（LZMA2 固实压缩，载荷 5 GB），超过 GitHub Release 单文件 2 GiB 上限，只能手动分发。

## 文档

| 文档 | 内容 |
|---|---|
| [doc/ALGORITHM.md](doc/ALGORITHM.md) | 算法原理与可调参数 |
| [doc/BENCHMARKS.md](doc/BENCHMARKS.md) | 性能与识别质量实测（解码/流水线优化前后对比、NVDEC 探针结论、陌生场次批量实测） |
| [doc/OUTPUT.md](doc/OUTPUT.md) | 输出规格（集锦命名 / 目录结构 / 编码参数） |
| [doc/TRAINING.md](doc/TRAINING.md) | 离线训练与四臂特征抽取 |
| [doc/FAQ.md](doc/FAQ.md) | 常见问题与排障 |
| [doc/CHANGELOG.md](doc/CHANGELOG.md) | 完整更新日志（历次版本对比 / 审查修复 / 实验结论归档） |

## 更新日志

- **2026.12.30 · 1.5.4** — 修复篮筐模型只框篮圈时被误判为镜头漂移导致进球漏检：漂移判断改用筐顶/水平中心/框宽，自动标定框补足篮网范围并降低自动标定置信度；修复批量识别与快照查看时无法手动补录漏检进球；修复本场尚有未审核片段时误触发自动切换下一视频；自动标定按钮增加加载反馈与结果提示
- **2026.12.24 · 1.5.3** — **篮筐自动标定 + 镜头漂移自动重标定**：新增 hoop 检测模型（单类篮筐，随安装包发布），未手动框选时自动识别篮筐并设置基准帧，检测中周期性复查篮筐位置，镜头平移后自动重设筐位与基准帧；批量审核新增「得分+人物两个条件都确认 → 自动切换下一个视频」，同时保留人工打叉后自动跳下一条片段
- **2026.12.24 · 1.5.2** — 批量识别支持**边跑边审**（当前识别视频实时刷新片段、可预览/√×/设分/选人物，收尾补写历史）；修复历史保存失败被静默忽略的问题：保存失败自动重试、界面明确提示，并改为完整快照同步写回，避免界面与磁盘得分不一致
- **2026.12.19 · 1.5.1** — 边跑边审首片提示（toast + 进度面板入口）与首片自动播放修复；UI 全面审查修复：连续点击播放竞态、切场次旧源/旧集锦残留、检测与 AI 复核收尾不打断结果页、切回结果页恢复播放、切换场次重置筛选与选中项、批量快照切换同步播放器等
- **2026.12.18 · 1.5.0** — **边跑边审**：检测到进球即实时切片（每球 1.2~2.0 s），检测途中可直接预览并点 √/×/得分/人物，收尾自动补写历史；修复 `iter_frames` 偶发异常误判截断导致漏检、手动得分回填失效；审核台效率改版（误报后自动下一条、打分后自动弹人物归属、人物可删除、集锦并入视图宫格）；样式统一（尺寸/语义色令牌 + 三档边框与字号体系）
- **2026.12.17 · 1.4.0** — **AI 复核提速 1.66×**（解码/推理流水线化：单场 41 球 7.11 s/球 → **4.28 s/球**，336 个特征字段最大偏差 0，历史分数逐球不变）；**拖拽框选篮筐**；AI 复核分数全程可查可补。同期否决 NVDEC 硬解（分数漂移 0.0950）、帧线程软解（死锁）、YOLO 批推理（1e-4 漂移）三条路线。详见 [CHANGELOG](doc/CHANGELOG.md)
- **2026.12.16** — **UI v3 上线**：视频在上、审核台在下的单页工作台，审核台总高 178 → **125 px**；取消按钮覆盖全部任务、**< 1 s** 生效
- **2026.11.04** — 统一进球证据仲裁（三条触发路径收敛到 `_evidence_gate()`，零行为变化）；逆光/运动模糊漏检改 0.6 s 延迟确认；回退网兜运动证据试验

更早版本（1.3.0 ~ 1.3.9 及 2026.08 起的全部记录）👉 [doc/CHANGELOG.md](doc/CHANGELOG.md)
