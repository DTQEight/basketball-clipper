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
- **不入库**：帧块 / 各臂特征 / Flow crops（约 3.5 GB + 11.2 GB），均可由脚本重生成；`training/_model_backup_*/`、`training/_model_trained_*/` 为本地留档
- **显存预算**：GTX 1650 4GB —— YOLO batch 1、视觉三臂 batch 4、B 臂 16 帧 × 224
- 训练脚本覆写 `model_temporal_meta.json` 时必须**读-改-写**（整表覆盖会丢掉 `ensemble` 段，线上三带阈值与权重会静默回落默认值）
