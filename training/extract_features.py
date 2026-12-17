# -*- coding: utf-8 -*-
"""L4 阶段 A 特征提取：对 dataset_v1.json 每个事件做 ±1.5s 密集 YOLO 复检，
计算轨迹/几何/网区能量特征，输出 training/features.jsonl（每行一个事件）。

特征 = **35 维原有特征**（_compute_features，几何/网区能量）
     + **21 维 ③④ 特征**（training/feat_traj_net.py，轨迹外推 + 网区/筐框光流）= 56 维。
③④ 只用事件窗口内已有的逐帧数据（detections / 缩小灰度），不额外解码；
实测被逐帧 YOLO 掩盖，几乎零额外耗时。落地依据见 feat_traj_net.py 的 docstring。

用法（项目根执行）：
  env\\python.exe training\\extract_features.py --limit 5     # 小样测试
  env\\python.exe training\\extract_features.py               # 全量（支持断点续跑）

GPU 必须（项目硬性要求），CPU 直接拒绝。

⚠ 断点续跑按 event_id 跳过已提事件：新增特征列后必须**换新 --out 文件重提**，
   否则旧行缺列（LightGBM 会按 meta.features 取 0，静默劣化）。
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 同目录的 feat_traj_net

from app import get_ball_model, get_ball_class_ids, get_device  # noqa: E402
from video_io import VideoReader  # noqa: E402
from feat_traj_net import (farneback_mag, net_feats,  # noqa: E402
                           roi_diff, roi_rects, traj_feats)

TRAINING_DIR = PROJECT_ROOT / "training"
DATASET_FILE = TRAINING_DIR / "dataset_v1.json"
FEATURES_FILE = TRAINING_DIR / "features.jsonl"

# 与生产一致的参数
BALL_CONF = 0.3
IMGSZ = 960
WIN_PRE = 1.5   # 事件前窗口（秒）
WIN_POST = 1.5  # 事件后窗口（秒）

# 逐帧 YOLO 的批大小。实测（1080p@960，GTX 1650）：b=1 25.9ms/帧、b=8 24.2、
# b=16 21.6 —— 单帧推理本身就是 GPU 瓶颈，凑批只摊薄一点 letterbox/调度开销，
# 一整场（41 球）A 臂总耗时在 b=1/b=16 之间没有可复现差异（2.72s vs 2.92s/球）。
# 批推理还会引入 1e-4 量级的 CUDA 数值差（同权重不同 tiling），有一球合成分
# 因此从 0.626 跳到 0.457 —— 与已落盘历史分数不可比。故保持 1（逐帧口径），
# 提速全部交给「解码线程 + 推理线程」流水线。
YOLO_BATCH = 1

# ③④ 用的缩小倍数。注意与 A 臂网区能量的 scale=4 **不同**：
# 那是 frame[::4].mean(axis=2)，这是 cv2 灰度 scale=2，两者各自独立、都不要改，
# 改了会让已有特征的数值漂移（③④ 的口径在 cache/ 的实验里验证过）。
SCALE_TN = 2


def _resolve_video(path_str: str) -> str | None:
    """原路径不存在时回退 D:\\Downloads\\test\\{basename}。"""
    if Path(path_str).exists():
        return path_str
    alt = Path(r"D:\Downloads\test") / Path(path_str).name
    if alt.exists():
        return str(alt)
    return None


def _roi_mean_diff(frames_gray_small: list, i0: int, i1: int, roi) -> float | None:
    """帧区间 [i0,i1) 在 ROI（缩小坐标系）内的相邻帧平均差能量。"""
    if i1 - i0 < 2:
        return None
    x1, y1, x2, y2 = roi
    if x2 <= x1 or y2 <= y1:
        return None  # 空切片会产生 NaN，静默毒化 LightGBM 训练
    vals = []
    for i in range(i0 + 1, i1):
        d = np.abs(frames_gray_small[i].astype(np.int16) -
                   frames_gray_small[i - 1].astype(np.int16))
        vals.append(float(d[y1:y2, x1:x2].mean()))
    return float(np.mean(vals)) if vals else None


def _compute_features(detections, net_pre, net_post, hoop, video_w, video_h, fps):
    """detections: [(t_rel, cx, cy, x1, y1, x2, y2, conf)] 按时间序。
    hoop: [hx1, hy1, hx2, hy2]（像素，原始分辨率坐标系）。
    返回特征 dict（全部为 float/int，可直接喂 LightGBM）。
    """
    hx1, hy1, hx2, hy2 = [float(v) for v in hoop]
    hw = max(hx2 - hx1, 1.0)   # 筐宽
    hh = max(hy2 - hy1, 1.0)   # 筐高
    cx_h = (hx1 + hx2) / 2     # 筐心
    cy_h = (hy1 + hy2) / 2
    n_frames = max(len(detections), 1)
    # 预计窗口帧数（用于 detect_rate 分母，由调用方传实际解码帧数更准）
    f = {}
    f["hoop_w"] = hw
    f["hoop_h"] = hh
    f["hoop_aspect"] = hh / hw
    f["video_w"] = float(video_w)
    f["video_h"] = float(video_h)
    f["video_mpix"] = video_w * video_h / 1e6

    if not detections:
        # 无任何检测：全空特征（模型要能处理）
        for k in ("detect_rate", "in_x_rate", "in_band_rate", "cross_progress",
                  "above_then_below", "cross_clean", "vy_down_rate", "vy_reversals",
                  "vy_tail_down_rate", "post_drop_depth", "ball_h_rel", "ball_h_cv",
                  "conf_mean", "conf_min", "conf_last",
                  "dist_final", "x_off_final",
                  "below_x_std", "below_in_x_rate", "time_below_rate",
                  "x_final_in", "vx_drop_ratio", "vx_tail_mag",
                  "bounce_up_after_band", "min_dist_center"):
            f[k] = 0.0
        f["no_detection"] = 1.0
        f["net_pre"] = net_pre if net_pre is not None else 0.0
        f["net_post"] = net_post if net_post is not None else 0.0
        f["net_ratio"] = 0.0
        return f

    f["no_detection"] = 0.0
    xs = np.array([d[1] for d in detections])
    ys = np.array([d[2] for d in detections])
    confs = np.array([d[7] for d in detections])
    hs = np.array([(d[6] - d[4]) for d in detections])  # bbox 高度

    f["detect_rate"] = len(detections) / n_frames
    # 球心 x 在筐口水平范围（±0.25 筐宽余量）
    in_x = (xs >= hx1 - 0.25 * hw) & (xs <= hx2 + 0.25 * hw)
    f["in_x_rate"] = float(in_x.mean())
    # 球心 y 在筐口竖直带内
    in_band = (ys >= hy1) & (ys <= hy2)
    f["in_band_rate"] = float(in_band.mean())

    # 穿越：上方(hy1-0.2hh 之上) → 带内 → 下方(hy2+0.2hh 之下)，按时序状态机
    prog = 0  # 0=未见 1=above 2=band 3=below
    first_above = first_below = None
    for i, d in enumerate(detections):
        y = d[2]
        if prog == 0 and y < hy1 - 0.2 * hh:
            prog = 1
            first_above = i
        elif prog == 1 and hy1 - 0.2 * hh <= y <= hy2 + 0.2 * hh:
            prog = 2
        elif prog == 2 and y > hy2 + 0.2 * hh:
            prog = 3
            first_below = i
            break
    f["cross_progress"] = float(prog)
    f["above_then_below"] = 1.0 if (prog == 3) else 0.0
    # 时序正确且期间大多在 x 范围内的穿越（更强条件）
    if prog == 3 and first_above is not None and first_below is not None:
        seg = detections[first_above:first_below + 1]
        seg_in_x = np.mean([(d[1] >= hx1 - 0.25 * hw) and (d[1] <= hx2 + 0.25 * hw)
                            for d in seg])
        f["cross_clean"] = float(seg_in_x)
    else:
        f["cross_clean"] = 0.0

    # vy（图像坐标 y 向下增大 → vy>0 即下落）
    ts = [d[0] for d in detections]
    if len(detections) >= 2:
        dys = np.diff(ys)
        f["vy_down_rate"] = float((dys > 0).mean())
        f["vy_reversals"] = float(int(np.sum(np.diff(np.sign(dys)) != 0)))
        # 末段（最后 1/3 检测）是否持续下坠
        tail = dys[len(dys) * 2 // 3:]
        f["vy_tail_down_rate"] = float((tail > 0).mean()) if len(tail) else 0.0
    else:
        f["vy_down_rate"] = 0.0
        f["vy_reversals"] = 0.0
        f["vy_tail_down_rate"] = 0.0
    # 末位置低于筐下沿深度（归一化筐高）
    f["post_drop_depth"] = float(max(ys[-1] - hy2, 0.0) / hh)

    # ===== 底角45度机位特征（方向无关设计，左右底角通用）=====
    # 网区 = 筐下沿 0.2~2.5 筐高（限制在网内/筐下，排除落地弹起阶段）
    zone_lo = hy2 + 0.2 * hh
    zone_hi = hy2 + 2.5 * hh
    net_zone_mask = (ys > zone_lo) & (ys <= zone_hi)

    # 网区横向稳定性：入网被兜住 → x 几乎不动且落在筐正下方；弹框而出 → 横向逃逸
    if net_zone_mask.any():
        bx = xs[net_zone_mask]
        f["below_x_std"] = float(np.std(bx) / hw)
        f["below_in_x_rate"] = float(np.mean((bx >= hx1) & (bx <= hx2)))
    else:
        f["below_x_std"] = 0.0
        f["below_in_x_rate"] = 0.0
    f["time_below_rate"] = float(net_zone_mask.mean())
    f["x_final_in"] = 1.0 if hx1 <= xs[-1] <= hx2 else 0.0

    # 横向速度衰减：穿网被网吸能 → vx 骤减；打铁弹出 → 保持横向速度
    if len(detections) >= 4:
        vxs = np.diff(xs) / np.maximum(np.diff(ts), 1e-6)
        half = max(1, len(vxs) // 2)
        pre_vx = float(np.abs(vxs[:half]).mean())
        post_vx = float(np.abs(vxs[half:]).mean()) if len(vxs[half:]) else 0.0
        f["vx_drop_ratio"] = pre_vx / max(post_vx, 1.0)
        f["vx_tail_mag"] = post_vx / hw
    else:
        f["vx_drop_ratio"] = 0.0
        f["vx_tail_mag"] = 0.0

    # 筐区向上反弹（打铁弹出特征）：球在网区内从最深处回升的高度；
    # 球一旦穿出网区下界（去地板）即停止追踪，地板反弹不算打铁
    prog2 = 0
    max_y = None
    bounce = 0.0
    left_zone = False
    for d in detections:
        yy = d[2]
        if prog2 == 0:
            if hy1 - 0.2 * hh <= yy <= hy2 + 0.2 * hh:
                prog2 = 1
                max_y = yy
        elif not left_zone and max_y is not None:
            if yy > zone_hi:
                left_zone = True
            elif yy > max_y:
                max_y = yy
            else:
                bounce = max(bounce, (max_y - yy) / hh)
    f["bounce_up_after_band"] = float(bounce)

    # 轨迹最贴近筐心的距离（是否穿过筐口圆柱中心）
    f["min_dist_center"] = float(np.min(np.hypot(xs - cx_h, ys - cy_h)) / hw)

    # 球尺寸（相对筐宽）
    f["ball_h_rel"] = float(np.median(hs) / hw)
    f["ball_h_cv"] = float(np.std(hs) / max(np.mean(hs), 1.0))
    f["conf_mean"] = float(confs.mean())
    f["conf_min"] = float(confs.min())
    f["conf_last"] = float(confs[-1])
    # 末检测位置相对筐心（归一化）
    f["dist_final"] = float(np.hypot(xs[-1] - cx_h, ys[-1] - cy_h) / hw)
    f["x_off_final"] = float(abs(xs[-1] - cx_h) / hw)

    f["net_pre"] = net_pre if net_pre is not None else 0.0
    f["net_post"] = net_post if net_post is not None else 0.0
    f["net_ratio"] = (net_post / max(net_pre, 0.5)) if (net_post is not None and net_pre is not None) else 0.0
    return f


def extract(model, ball_classes, device, events, log_every=20, on_row=None,
            cancel_check=None):
    """events: dataset 记录列表。返回 (features_list, errors)。

    on_row(feats): 可选回调，每个事件产出后**立即**调用一次。全量跑要 5~6 小时，
      没有它就只能等整个列表跑完才落盘（main 末尾统一写），中途中断全丢。
      main 传它来做增量落盘 + 断点续跑。
    """
    # 按视频分组 + 时间戳排序（减少 seek）
    by_video = {}
    for ev in events:
        resolved = _resolve_video(ev["video"])
        if resolved is None:
            continue
        by_video.setdefault(resolved, []).append(ev)

    out = []
    errors = []
    done = 0
    t0 = time.time()
    for video_path, evs in by_video.items():
        evs.sort(key=lambda e: e["ts"])
        try:
            # single_thread：本循环是「PyAV 解码 + YOLO CUDA 推理」交替，已复现
            # avcodec 帧线程池死锁（服务端表现为复核永久假死、CPU 0%）。
            # 解码不是瓶颈（逐帧 YOLO 才是），关掉帧线程无可见代价。
            reader = VideoReader(video_path, single_thread=True)
        except Exception as e:
            for ev in evs:
                errors.append((ev["event_id"], f"open fail: {e}"))
            continue
        fps = reader.fps
        total = reader.total
        try:
            for ev in evs:
                # 取消钩子：逐帧 YOLO 是复核里最长的一段，服务端点「取消」要能
                # 在秒级生效（按事件粒度检查；单个 ±1.5s 窗口只跑几十帧）
                if cancel_check and cancel_check():
                    return out, errors
                ts = float(ev["ts"])
                hoop = ev.get("hoop")
                if not hoop:
                    errors.append((ev["event_id"], "no hoop"))
                    continue
                f0 = max(0, int((ts - WIN_PRE) * fps))
                f1 = min(total, int((ts + WIN_POST) * fps) + 1)
                if f1 - f0 < 8:
                    errors.append((ev["event_id"], "window too small"))
                    continue
                detections = []
                grays = []  # 缩小灰度帧（网区能量用）
                net_s, rim_s = [], []   # ③④：逐帧 网区/筐框 的帧差 + Farneback 光流
                scale = 4
                # 待推理帧缓冲：凑满 YOLO_BATCH 帧一次 predict（批推理）。
                # to_ndarray 每帧返回独立数组，可以安全持有；帧顺序 = fidx 升序，
                # 所以 detections 的先后顺序与旧逐帧实现完全一致。
                pending = []

                def _flush_yolo():
                    if not pending:
                        return
                    try:
                        results = model.predict(
                            [fr for _f, fr in pending], conf=BALL_CONF,
                            imgsz=IMGSZ, classes=ball_classes,
                            device=device, verbose=False)
                    except Exception as e:
                        errors.append((ev["event_id"], f"yolo: {e}"))
                        results = [None] * len(pending)
                    for (pfidx, _pfr), res in zip(pending, results):
                        if res is None or res.boxes is None or len(res.boxes) == 0:
                            continue
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        confs = res.boxes.conf.cpu().numpy()
                        b = int(np.argmax(confs))
                        x1, y1, x2, y2 = xyxy[b]
                        detections.append(((pfidx - f0) / fps,
                                           (x1 + x2) / 2, (y1 + y2) / 2,
                                           x1, y1, x2, y2, confs[b]))
                    pending.clear()

                # 解码与推理流水线：解码线程顺序解本窗口帧、顺手算逐帧 numpy 特征
                # （灰度/ROI 帧差/光流），主线程只负责攒批喂 YOLO。
                # 旧实现「解一帧 → 推理一帧 → 再解下一帧」全串行，实测 1080p 单线程
                # 解码 15.3ms/帧 + 逐帧 numpy 5.5ms 全压在关键路径上；拆成两条线程后，
                # 解码/特征（CPU）与 YOLO（GPU）真正重叠。队列深度 YOLO_BATCH 同时
                # 兼作背压，限制内存（1080p≈190MB / 4K≈780MB）。
                frame_q = queue.Queue(maxsize=YOLO_BATCH)
                dec_errors = []

                def _decode_worker():
                    prev_g2, rects = None, None   # 窗口内状态，只有本线程读写
                    try:
                        for _fidx, _frame in reader.iter_frames(start=f0, end=f1):
                            if cancel_check and cancel_check():
                                break
                            # 缩小灰度（网区能量口径：frame[::4].mean(axis=2)）
                            grays.append(_frame[::scale, ::scale].mean(axis=2))
                            # ③④：scale-2 灰度上取 网区/筐框 两个 ROI 的逐帧信号。
                            # 与 A 臂网区能量是两套独立口径，别合并。
                            g2 = cv2.cvtColor(_frame[::SCALE_TN, ::SCALE_TN],
                                              cv2.COLOR_BGR2GRAY)
                            if rects is None:      # 帧尺寸固定，首帧算一次
                                rects = roi_rects(hoop, g2.shape[1] * SCALE_TN,
                                                  g2.shape[0] * SCALE_TN, SCALE_TN)
                            (nx1, ny1, nx2, ny2), (rx1, ry1, rx2, ry2) = rects
                            if prev_g2 is None or nx2 <= nx1 or ny2 <= ny1:
                                net_s.append([0.0, 0.0])
                                rim_s.append([0.0, 0.0])
                            else:
                                cn, pn = g2[ny1:ny2, nx1:nx2], prev_g2[ny1:ny2, nx1:nx2]
                                net_s.append([roi_diff(pn, cn), farneback_mag(pn, cn)])
                                if rx2 > rx1 and ry2 > ry1:
                                    cr, pr = (g2[ry1:ry2, rx1:rx2],
                                              prev_g2[ry1:ry2, rx1:rx2])
                                    rim_s.append([roi_diff(pr, cr), farneback_mag(pr, cr)])
                                else:
                                    rim_s.append([0.0, 0.0])
                            prev_g2 = g2
                            frame_q.put((_fidx, _frame))
                    except Exception as e:  # 解码异常交回主线程记入 errors
                        dec_errors.append(e)
                    finally:
                        frame_q.put(None)

                dec_th = threading.Thread(target=_decode_worker, daemon=True)
                dec_th.start()
                while True:
                    item = frame_q.get()
                    if item is None:
                        break
                    # YOLO 累积成批（特征提取不复用/不跳帧，要最准序列）
                    pending.append(item)
                    if len(pending) >= YOLO_BATCH:
                        _flush_yolo()
                dec_th.join()
                _flush_yolo()   # 收尾：窗口末尾不足一批的帧也要推理
                if dec_errors:
                    errors.append((ev["event_id"], f"decode: {dec_errors[0]}"))
                # 取消：解码线程在帧粒度检查，命中后主循环自然结束；此时不再继续
                # 下一个事件（旧实现在事件粒度返回，语义一致）
                if cancel_check and cancel_check():
                    return out, errors
                # 解码产出 0 帧的守卫（N14）：video_io.iter_frames 遇到容器层
                # demux 失败是**静默 return**，此时 grays 为空，下面的 grays[0]
                # 会 IndexError 打崩整个特征提取主流程（其余事件一起丢）
                if not grays:
                    errors.append((ev["event_id"], "no decoded frames"))
                    continue
                # 网区（缩小坐标系）：底角45度机位网兜会向侧向+下方摆动，
                # ROI 左右各扩 0.25 筐宽、下沿延伸到 2.0 倍筐高
                hx1, hy1, hx2, hy2 = [float(v) for v in hoop]
                hh_r = hy2 - hy1
                hw_r = hx2 - hx1
                # clamp 必须在原始坐标系做（grays 高度是缩小后的，差 scale 倍）
                y2_orig = min(hy2 + 2.0 * hh_r, grays[0].shape[0] * scale)
                x1_orig = max(0.0, hx1 - 0.25 * hw_r)
                x2_orig = min(grays[0].shape[1] * scale, hx2 + 0.25 * hw_r)
                roi = (int(x1_orig / scale), int(hy2 / scale),
                       int(x2_orig / scale), int(y2_orig / scale))
                n = len(grays)
                pre_end = int((WIN_PRE - 0.5) * fps)  # ts-1.5 ~ ts-0.5 基线
                post_start = int(WIN_PRE * fps)       # ts ~ ts+1.5（后窗延长，捕捉球从网底穿出）
                post_end = n
                net_pre = _roi_mean_diff(grays, max(0, pre_end - int(1.0 * fps)),
                                         pre_end, roi) if pre_end > 2 else None
                net_post = _roi_mean_diff(grays, post_start, post_end, roi)
                feats = _compute_features(detections, net_pre, net_post, hoop,
                                          ev.get("video_width") or 0,
                                          ev.get("video_height") or 0, fps)
                # ③④：轨迹外推 + 网区/筐框光流（键与上面 35 维不冲突）
                feats.update(traj_feats(detections, hoop, n))
                feats.update(net_feats(net_s, rim_s, fps, pre_end, post_start))
                feats["event_id"] = ev["event_id"]
                feats["label"] = ev["label"]
                feats["video"] = ev["video"]
                feats["ts"] = ev["ts"]
                out.append(feats)
                done += 1
                if on_row is not None:
                    on_row(feats)
                if done % log_every == 0:
                    dt = time.time() - t0
                    print(f"  [{done}/{len(events)}] {dt:.0f}s "
                          f"({done/dt*60:.0f} ev/min)", flush=True)
        finally:
            reader.close()
    return out, errors


def _relabel_features(out_path, new_labels: dict) -> int:
    """把 features.jsonl 里指定 event_id 的 label 改写成新值（原地原子写），返回改写条数。

    R7：特征与标签无关——同一条轨迹的特征不会因为人工把 √ 改成 × 而变化，
    所以改标只需改写 label 字段，不必重跑昂贵的特征提取（每事件 ±1.5s 密集 YOLO）。
    旧实现只按 event_id 跳过已提事件，label 冻结在首次提取时；用户改标 + 重跑
    export 之后再跑本脚本不会更新标签，train_lgbm 就会用旧标签训练。
    """
    lines = out_path.read_text(encoding="utf-8").splitlines()
    out_lines, n = [], 0
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception:
            out_lines.append(line)          # 坏行原样保留（不静默丢数据）
            continue
        eid = rec.get("event_id")
        if eid in new_labels and rec.get("label") != new_labels[eid]:
            rec["label"] = new_labels[eid]
            n += 1
        out_lines.append(json.dumps(rec, ensure_ascii=False))
    if n:
        tmp = Path(str(out_path) + ".tmp")
        tmp.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        tmp.replace(out_path)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个事件（测试用）")
    ap.add_argument("--out", default=str(FEATURES_FILE))
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    device = get_device()
    if device == "cpu":
        print("ERROR: 无 CUDA，拒绝特征提取（GPU 是硬性要求）")
        sys.exit(1)
    print(f"device: {device}")

    dataset = json.loads(DATASET_FILE.read_text(encoding="utf-8"))
    # 当前数据集里的标签（用于检出"已提特征的 label 已过期"）
    want_label = {e["event_id"]: e.get("label") for e in dataset}
    events = dataset
    if args.limit:
        events = events[:args.limit]

    # 断点续跑：跳过已提取的；但**标签变了要改写**（特征不变，不必重算，见 R7）
    out_path = Path(args.out)
    done_map = {}                       # event_id -> features.jsonl 里已写的 label
    if out_path.exists():
        # 增量落盘下被强杀可能留下半行 JSON：先按最后一个换行截断，否则它会永久
        # 卡在文件中间（下面的 json.loads 静默跳过它，但后续行会接在残行后面）
        _raw = out_path.read_bytes()
        if _raw and not _raw.endswith(b"\n"):
            _cut = _raw.rfind(b"\n")
            out_path.write_bytes(_raw[:_cut + 1] if _cut >= 0 else b"")
            print("断点续跑：截断末尾未写完的半行")
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                done_map[rec["event_id"]] = rec.get("label")
            except Exception:
                pass
        stale = {eid for eid, lab in done_map.items()
                 if eid in want_label and want_label[eid] != lab}
        if stale:
            _n = _relabel_features(out_path, {eid: want_label[eid] for eid in stale})
            print(f"标签更新：改写 {_n} 条已提特征（特征不变，无需重算）")
        events = [e for e in events if e["event_id"] not in done_map]
        print(f"断点续跑：已完成 {len(done_map)}，本次处理 {len(events)}")

    if not events:
        print("没有待处理事件。")
        return

    model, weights = get_ball_model()
    ball_classes = get_ball_class_ids(model, weights)
    print(f"weights: {weights}, ball classes: {ball_classes}, events: {len(events)}")

    # 增量落盘：每个事件产出即写盘并 flush。旧实现是 extract() 返回整个列表后
    # 才统一追加——5~6 小时的全量跑中途任何中断（强杀/断电/用户停）全部白跑。
    written = 0
    with open(args.out, "a", encoding="utf-8") as fo:
        def _on_row(row):
            nonlocal written
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            fo.flush()
            written += 1

        feats, errors = extract(model, ball_classes, device, events, on_row=_on_row)
    print(f"完成：新提取 {written}，累计 {len(done_map) + written}")
    if errors:
        print(f"错误 {len(errors)} 个（前 10）：")
        for eid, msg in errors[:10]:
            print(f"  {eid}: {msg}")


if __name__ == "__main__":
    main()
