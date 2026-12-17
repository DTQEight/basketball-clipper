# 模型训练与离线流水线

> `training/` 下全部是**离线**脚本，不参与服务运行。线上推理只用到权重：
> `weights/basketball_ft.pt` 与 `training/model_*`（`*.pt` 被 `.gitignore` 排除，缺失时对应臂自动禁用，检测与人工标记不受影响）。

## 1. 数据准备

| 脚本 | 作用 |
|---|---|
| `annotate.py` | 标注工具（离线 CLI，不依赖 NiceGUI / CUDA / YOLO） |
| `build_dataset.py` | 把 `cache/history` 的标注池重建为 `training/dataset_v1.json` |
| `build_yolo_dataset.py` | 构建 YOLO 篮球微调集（针对「穿网瞬间球变形漏检」） |
| `build_yolo_crop_dataset.py` | 按线上部署几何构建 YOLO 样本（整帧 + 裁剪块） |

## 2. 四臂特征

| 臂 | 抽取 | 特征 |
|---|---|---|
| **A**（手工特征 + LGBM） | `extract_features.py`（±1.5s 密集 YOLO 复检，56 维）+ `feat_traj_net.py`（③轨迹外推 / ④网区筐框光流） | 几何 / 轨迹 / 光流统计量 |
| **B**（SimCLR 时序） | `extract_frames_b.py`（16 帧筐心裁剪 npz）→ `simclr_pretrain.py` → `train_b_simclr.py` | 域内自监督编码 + BiGRU |
| **Flow**（SimCLR 光流） | `extract_motion.py`（光流场 / 轨迹渲染图）、`extract_frames_c.py` → `feat_flow_only.py` → `train_flow_simclr.py` | 光流序列编码 |
| **VM**（VideoMAE） | `extract_videomae.py`（冻结主干）→ `train_vm_head.py` | VideoMAE 特征 + 时序头 |

## 3. 训练与标定

- **A 臂**：`train_lgbm.py`
- **时序臂**：`train_temporal.py`（ResNet18 + BiGRU，4GB 显存可跑）、`train_pool_final.py`（B 臂 pool 终模型补训）
- **骨干预训练**：`simclr_pretrain.py`（SimCLR 域内自监督）
- **统一实验**：`train_directions.py`（与 `compare_ab.py` 同折同池，可直接对比）、`eval_arm_ablation.py`（砍臂消融）
- **生产产物**：`train_final_models.py` 一次性落 `model_lgbm.txt` / `model_vm_lgbm.txt` / `model_*_meta.json` / `deploy_ensemble.json`
- **集成权重与三带阈值**：`recalib_ensemble.py`（换骨干后重定，OOF 全量事件）
- **YOLO 权重**：`train_yolo_ft.py`（续训）/ `train_yolo_crop.py`（裁剪档配方）/ `eval_yolo_val.py`（验收）

## 4. 评估

| 脚本 | 口径 |
|---|---|
| `eval_loocv.py` | 按视频留一（LOOCV）：训练集选「精确率 ≥ min_precision 的最大召回」阈值，校准后作用于留出场，池化出精确率 / 召回率，并给线上 0.68 的同口径对照 |
| `eval_thresholds.py` | 单场 AUC + 各阈值下「自动 √」精确率 / 召回率 |
| `eval_ai_vs_manual.py` | 自动通过端 vs 人工标记的精确率 / 召回率 |
| `eval_quantile_rule.py` | 分位数保底规则（绝对阈值 OR 本场 top-k）对比 |
| `eval_arm_ablation.py` | 砍臂消融（真实视频概率加权 + OOF rank 平均） |
| `spot_check.py` | 真实录像体检：生产模型 vs 旧分 vs 人工标签 |
| `refresh_oof.py` | 刷新数据集后重算各臂 OOF（只测量，不写部署产物） |
| `_analyze_errors.py` | 训练后误差画像（按视频 AUC / 误报漏检特征） |

历史所有的 A/B 结论（含被否决的路线）记录在 [CHANGELOG.md](CHANGELOG.md)，性能与识别质量实测在 [BENCHMARKS.md](BENCHMARKS.md)。

## 5. 产物与口径约定

- **LightGBM 文本模型**（`model_lgbm.txt`、`model_vm_lgbm.txt`）在 `.gitattributes` 里固定 `-text`：解析器遇到 `\r` 会 `abort()`（进程级崩溃、`try/except` 拦不住）
- **入库**：训练集与 OOF 留档（`dataset_v1.json`、`oof_*.jsonl`、`refresh_*.json`、模型与 meta）
- **不入库**：帧块 / 各臂特征 / Flow crops，均可由脚本重生成；`training/_archive/` 为本地归档（重复副本 / 旧模型快照）
- **显存预算**：GTX 1650 4GB —— YOLO batch 1、视觉三臂 batch 4、B 臂 16 帧 × 224
- 训练脚本覆写 `model_temporal_meta.json` 时必须**读-改-写**（整表覆盖会丢掉 `ensemble` 段，线上三带阈值与权重会静默回落默认值）

## 6. 训练数据资产清单

### 线上运行时读取（勿动）

| 文件 | 规模 | 说明 |
|---|---|---|
| `model_lgbm.txt` + `model_meta.json` | 0.7 MB / 1 KB | A 臂 LGBM 与特征名表（特征顺序以 meta 为准） |
| `model_b_simclr.pt` | 43.9 MB | B 臂（SimCLR 域内骨干 + 双头，自包含） |
| `model_flow_simclr.pt` | 43.4 MB | Flow 臂（光流域 SimCLR + bigru） |
| `model_temporal.pt` / `model_temporal_pool.pt` | 0.7 / 0.4 MB | B 臂 ImageNet 口径回退权重 |
| `model_flow_t.pt` | 0.7 MB | Flow 臂 ImageNet 口径回退权重 |
| `model_vm_lgbm.txt` | 0.7 MB | VM 臂（VideoMAE 768 维 → LGBM） |
| `model_temporal_meta.json` | 6 KB | 集成权重与三带阈值（`ensemble` 段是线上真源） |
| `deploy_ensemble.json` | 1 KB | 集成标定输出留档 |

> `weights/basketball_ft.pt`（21.5 MB）是球检测权重，同样被线上读取。

### 训练集与留档

| 文件 | 规模 | 口径 |
|---|---|---|
| `dataset_v1.json` | 4131 事件 / 83 场 / 正 1409 负 2722 | 2026.09.26 由 `build_dataset.py` 从标注池重建 |
| `features.jsonl` | 4131 行（7.3 MB） | A 臂 56 维特征，与 `dataset_v1.json` 的 `event_id` 对齐 |
| `oof_directions.jsonl` | 831 行 | 四臂旧折外预测（831 事件池） |
| `oof_temporal_simclr.jsonl` / `oof_flow_simclr.jsonl` | 各 4131 行 | 换 SimCLR 骨干后的 B / Flow 折外预测 |
| `refresh_oof.jsonl` | 4131 行 | 刷新数据集后的四臂同折同事件 OOF（`recalib_ensemble.py --refresh` 的输入） |
| `oof_temporal.jsonl` / `exp_vm_head/oof_vm_t.jsonl`、`oof_vm_mlp_mean_pool.jsonl` | 各 831 行 | 旧池时序臂与 VM 换头实验的折外预测 |
| `blind_pool.jsonl` / `blind_bigru.jsonl` | 各 147 行 | 盲测留出场预测 |
| `compare_ab.json` / `compare_directions.json` / `compare_directions_blind.json` | 2.8 / 5.3 / 6.8 MB | A/B 与四方向统一实验的对比报告 |
| `oof_ab_compare.jsonl` | 2232 行 | 同上实验的逐事件折外预测 |
| `fold_assign.json` | 0.9 KB | 比赛日 → 折的稳定映射（复现折划分必需） |
| `labels.jsonl` | 506 行 | `annotate.py` 的离线标注留档 |
| `vlm_eval_*.jsonl`（5 份） | 各 100~120 行 | VLM 灰区仲裁评测结果 |
| `label_suspects.jsonl` / `hoop_recovered2_report.json` | 15 KB / 4.5 KB | 标签体检与 hoop 恢复的一次性报告 |

### 本地可重建（gitignore，占磁盘大头，共约 25 GB）

| 目录 / 文件 | 占用 | 重建方式 |
|---|---|---|
| `flow_crops_all.npy` | 11.5 GB | `simclr_pretrain.py` |
| `frames_b/` | 7.5 GB | `extract_frames_b.py` |
| `frames_c/` | 1.9 GB | `extract_frames_c.py` |
| `yolo_crop_data/` + `yolo_crop_data_10v/` | 2.2 GB | `build_yolo_crop_dataset.py` |
| `runs/` | 0.5 GB | YOLO 训练输出 |
| `frames_b_feat*/`、`flow_feat_simclr/`、`feat_flow/`、`feat_c_*/`、`vm_feat*/` | 1.2 GB | 各 `extract_*` / `feat_*` 脚本 |
| `_archive/` | 0.28 GB | 重复副本（`features_v2` 与 `features.jsonl` 字节相同）+ 旧模型快照（`_model_backup_*` / `_model_trained_*`），仅本地 |

## 7. 标注池现状与数据集缺口

**有两处缓存根，训练集只吃到其中一处**：

| 缓存根 | 场次 | 标签 | 说明 |
|---|---|---|---|
| `D:\Program Files\Basketball Clipper\cache`（**现役**，服务由 supervisor 用 `BBALL_CACHE_ROOT` 指到这里） | 130 | — | 2026.12.17 上午新增 32 场 / 1423 条标注（09.29、10.23、11.03~11.30、12.05、12.15、202611.21 等） |
| `e:\basketball-clipper\cache`（开发） | 86 | 4351 | `dataset_v1.json`（2026.09.26 / 4131 事件）的来源 |

2026.12.17 已把开发池独有的 77 场 history 复制进现役池（同名文件保留现役版，共 130 场 = 53 + 77）。以现役池重建的 delta（`build_dataset.py --dry-run`）：

- 事件 **4131 → 6027**（正 2145 / 负 3882），视频 83 → **125**
- 沿用特征 4081、**需新抽特征 2390**、移除 50、标签翻转 10、ts 微移 74
- 同视频同帧的重复 event_id 444 个（重检重叠产生），构建时丢弃后者

**留出集不是缺口**：`VID_20260825_211134 / 212842 / 215353` 三场被 `build_dataset.py` 的 `HOLDOUT_FILES` 刻意排除——机位（中线/边线斜对篮筐）与全部训练数据（底线机位）不同域，是唯一的跨机位泛化测试集，不要为了「提召回」把它们放进训练集。

其余待处理项：

- 1 条 `ui_auto` 混入真值（`2026.08.10-3rd.mp4` @ 648.785）；`from_history()` 会把模型自动 √ 收进来并标 `label_source=ui_auto`，下游可按来源过滤
- 视频绝对路径失效：现役池 10 场、开发池 20 场（外接盘 / `Y:` 未挂载），抽特征前需恢复挂载或修路径


