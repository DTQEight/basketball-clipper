# 输出规格

## 产出物

所有产物都落在缓存根目录下（见文末「缓存目录布局」），不写用户视频所在目录。

| 产出 | 位置 | 命名 | 说明 |
|---|---|---|---|
| 预览片段 | `demo_output/` | `goal_{序号}_{进球秒}s_{时间戳}.mp4` | 每条候选一段，进球点前后各半（`PREVIEW_CLIP_HALF_SEC`），`scale=-2:480` 供浏览器预览；**> 7 天由启动清理删除** |
| 单球导出 | `demo_output/` | `{视频名}-goal-{ts}s.mp4` | 与集锦同规格；成品，**豁免** 7 天清理 |
| 单视频集锦 | `demo_output/` | `{视频名}-highlights.mp4`<br>`{视频名}-{人物}-highlights.mp4`<br>`{视频名}-已分类-highlights.mp4` | 不筛人物 / 筛某人 / 筛「已分类」三种；成品，豁免清理 |
| 整场集锦（四节合并） | `demo_output/` | `{文件夹名}-highlights.mp4`<br>`{文件夹名}-{人物}-highlights.mp4` | 与各单节导出互不覆盖 |
| 片段缩略图 | `thumbs/` | `{md5}.jpg` | 键 = 片段绝对路径 + mtime + size（片段重切自动失效），取片段中间帧，JPEG q72 |

## 编码规格

集锦与单球导出**不缩放**，保持源分辨率与帧率；预览片段缩到 480p。

| 用途 | NVENC 硬编（优先） | libx264 软编（回退） |
|---|---|---|
| 集锦 / 单球（`quality="hq"`） | `h264_nvenc -preset p4 -rc vbr -cq 20 -b:v 0 -spatial_aq 1` | `libx264 -preset fast -crf 18` |
| 预览片段（`quality="preview"`） | 同上，`-cq 26` | 同上，`-crf 26` |

- 音频统一 `-c:a aac -b:a 128k`
- NVENC 可用性用「编码器名单 + 真实编码」两级探测；运行中切片失败或超时 → 当前及后续段全部改走 **libx264**，且拼接阶段**跳过流拷贝、整体重编码**——否则前段 `h264_nvenc`（main）与后段 `libx264`（high）profile 不一致，`-c copy` 不校验一致性，MP4 只写首段 SPS，后半段会静默花屏
- HDR 源（手机 .mov 的 HLG/PQ）在预览片段与集锦/单球导出上做 BT.2020 → BT.709 SDR 映射（`zscale` 线性化 + `tonemap=hable` + `curves`）；**检测与 AI 特征抽取始终读源文件**，不受映射影响
- 软编回退时强制 8-bit：否则 libx264 按输入位深编出 `h264 High 10`，Chrome 的 H.264 解码链只吃 8-bit → 黑屏且无报错

## 缓存目录布局

缓存根 `<cache>` 的取值顺序：

1. 环境变量 `BBALL_CACHE_ROOT`
2. 冻结包（安装版）：exe 同级 `cache/`；无写权限时回退 `%APPDATA%\basketball-clipper\cache`
3. 开发模式：项目根 `cache/`

```
cache/
├── history/<safe_basename>__<md5_8>.json  # 每视频一份：goals / labels 标签池 / manual_goals / verify_snapshot
├── checkpoints/                            # <视频名>__<md5>__<参数指纹>.json，检测成功即删
├── demo_output/                            # 预览片段 + 单球导出 + 集锦成品
├── thumbs/                                 # 片段缩略图
├── logs/app.log                            # 按日轮转，保留 7 天
├── persons.json                            # 全局人物名单（跨视频复用，最近使用在前）
├── batch_calibs.json                       # 批量标定 {视频完整路径: {hoop, baseline_idx}}
├── clip_cache.json                         # 预览片段索引（最多 20 条，超出按插入顺序驱逐）
└── tmp/                                    # TMPDIR / TEMP / TMP 重定向到此，避免污染系统临时目录
```

## 清理与保留策略

- 启动时清理 `demo_output/` 中 **超过 7 天**的预览片段；`-highlights.mp4` 与 `-goal-{ts}s.mp4` 是成品，**豁免**
- `history/` 不设条数上限（每视频一份独立 JSON，互不影响）
- `checkpoints/` 在检测成功后自动删除；异常/取消时保留以便续跑
- 安装包升级安装会保留 `cache/`（历史、标定、人物名单不丢）
