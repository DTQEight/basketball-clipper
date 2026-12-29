# -*- coding: utf-8 -*-
"""篮筐（hoop）自动定位与镜头漂移检测。

模型：weights/hoop.pt（单类 0=hoop，部分场次只框篮圈，输出经 normalize_hoop_box
规范为“篮筐+篮网”标定口径）。
提供两类能力：
  1. 开局自动标定：抽帧检测 + 中位数聚合，没有人工框也能给出初始 hoop/baseline_idx；
  2. 检测中漂移跟踪：HoopTracker 根据抽帧检测框判断镜头是否平移/变焦，
     连续两次确认新位置后返回 reanchor 事件，交由 GoalDetector 重设筐位与基准帧。

纯函数（aggregate_hoop_boxes / box_iou / HoopTracker）不依赖 YOLO/视频，便于单测。
"""
from __future__ import annotations

import logging
import math
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("hoop_locator")


def _get_root() -> Path:
    """资源根：开发模式=项目根，PyInstaller 冻结模式=_MEIPASS。"""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


_ROOT = _get_root()
DEFAULT_HOOP_WEIGHTS = _ROOT / "weights" / "hoop.pt"

# 检测模型置信度：第四节回归中新旧位置约 0.6~0.75；部分较远/较暗场次约 0.38~0.5，
# 取 0.35 留足余量（抽帧聚合 + 连续确认本身已过滤单帧误检）
AUTO_HOOP_CONF = 0.35
# 标定口径「篮筐+篮网」的最小高宽比：模型常只框住篮圈（实测高宽比约 0.9~1.0），
# 而历史人工标定框中位为 1.11，低于该比例时把框底边向下补到篮网下沿。
HOOP_MIN_ASPECT = 1.15
AUTO_HOOP_IMGSZ = 640
# 开局自动标定：抽帧数 / 时间跨度 / 最少命中帧数
AUTO_HOOP_SAMPLES = 15
AUTO_HOOP_SPAN_SEC = 5.0
AUTO_HOOP_MIN_HITS = 3

# 漂移判定：中心位移超过 25px 或宽高变化超过 22% 视为位置变化；
# 需连续 2 次抽帧互相一致才确认新位置（过滤单帧误检/过渡帧）
HOOP_SHIFT_PX = 25.0
HOOP_SCALE_RATIO = 0.22
HOOP_CONFIRM_HITS = 2
HOOP_MAX_MISS = 3
# 检测间隔（秒）：每 1 秒抽一帧跑 hoop 模型，相对球检测开销很小
HOOP_CHECK_SEC = 1.0


def _box4(box):
    if box is None:
        return None
    if len(box) == 2 and hasattr(box[0], "__len__"):
        box = box[0]
    try:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def box_iou(a, b):
    a, b = _box4(a), _box4(b)
    if a is None or b is None:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = ((a[2] - a[0]) * (a[3] - a[1])
          + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def _box_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def normalize_hoop_box(box):
    """把模型检测框规范成「篮筐+篮网」标定口径。

    hoop 模型部分场次只框住篮圈（如 2026.12.29-1st 模型框高约 100px，
    人工框含整张篮网高约 131px）；状态机与 YOLO 接受范围都以标定框下沿为
    筐底，直接用短框会让球的下落轨迹/证明范围收窄导致漏检。保持顶边与
    水平范围不变，把底边向下补足到 HOOP_MIN_ASPECT × 框宽。
    """
    b = _box4(box)
    if b is None:
        return None
    x1, y1, x2, y2 = b
    min_h = (x2 - x1) * HOOP_MIN_ASPECT
    if (y2 - y1) < min_h:
        y2 = y1 + min_h
    return (int(round(x1)), int(round(y1)),
            int(round(x2)), int(round(y2)))


def box_center_dist(a, b):
    ax, ay = _box_center(a)
    bx, by = _box_center(b)
    return math.hypot(ax - bx, ay - by)


def box_scale_change(a, b):
    """返回相对宽/高变化率的最大值（1.0 表示翻倍或缩半）。"""
    aw, ah = max(a[2] - a[0], 1e-6), max(a[3] - a[1], 1e-6)
    bw, bh = max(b[2] - b[0], 1e-6), max(b[3] - b[1], 1e-6)
    return max(abs(bw - aw) / aw, abs(bh - ah) / ah)


def box_pose_shift(a, b):
    """镜头平移距离：按「顶边 + 水平中心」比较。

    只框篮圈时模型框底边通常比人工「篮筐+篮网」框高 20~35px；若用框中心比较，
    会把这种上下延伸差异误判成镜头移动。篮筐顶边与水平中心不受篮网范围影响。
    """
    a, b = _box4(a), _box4(b)
    if a is None or b is None:
        return float("inf")
    ax = (a[0] + a[2]) / 2.0
    bx = (b[0] + b[2]) / 2.0
    return math.hypot(ax - bx, a[1] - b[1])


def box_width_change(a, b):
    """框宽度相对变化率：篮圈宽度对应焦段/缩放变化，比高度稳定。"""
    a, b = _box4(a), _box4(b)
    if a is None or b is None:
        return float("inf")
    aw = max(a[2] - a[0], 1e-6)
    bw = max(b[2] - b[0], 1e-6)
    return abs(bw - aw) / aw


def _median_box(boxes):
    xs1 = statistics.median(b[0] for b in boxes)
    ys1 = statistics.median(b[1] for b in boxes)
    xs2 = statistics.median(b[2] for b in boxes)
    ys2 = statistics.median(b[3] for b in boxes)
    return (xs1, ys1, xs2, ys2)


def aggregate_hoop_boxes(detections, min_hits=AUTO_HOOP_MIN_HITS,
                         cluster_px=HOOP_SHIFT_PX,
                         scale_tol=HOOP_SCALE_RATIO):
    """把多帧检测框聚合成一个稳定初始框。

    detections: [(box, conf[, frame_idx]), ...] 或 [box, ...]
    返回 ((x1,y1,x2,y2), used_count) 或 None。
    """
    boxes = []
    for d in (detections or ()):
        if isinstance(d, dict):
            b = _box4(d.get("box"))
        elif len(d) >= 1 and hasattr(d[0], "__len__"):
            b = _box4(d[0])
        else:
            b = _box4(d)
        if b is not None:
            boxes.append(b)
    if len(boxes) < max(1, int(min_hits)):
        return None
    med = _median_box(boxes)
    kept = [b for b in boxes
            if box_center_dist(b, med) <= cluster_px
            and box_scale_change(b, med) <= scale_tol]
    if len(kept) < max(1, int(min_hits)):
        return None
    med = _median_box(kept)
    return (tuple(int(round(v)) for v in med), len(kept))


def get_hoop_model():
    """懒加载 hoop 模型；权重缺失/加载失败返回 (None, 路径)。"""
    if not DEFAULT_HOOP_WEIGHTS.is_file():
        return None, ""
    try:
        from app import get_model
        return get_model(str(DEFAULT_HOOP_WEIGHTS)), str(DEFAULT_HOOP_WEIGHTS)
    except Exception as e:
        log.warning(f"[HOOP] 模型加载失败: {e}")
        return None, str(DEFAULT_HOOP_WEIGHTS)


def detect_hoop(model, frame, conf=AUTO_HOOP_CONF, device="cuda:0",
                imgsz=AUTO_HOOP_IMGSZ):
    """在单帧上检测 hoop，返回 (box, confidence) 或 None。"""
    if model is None or frame is None:
        return None
    try:
        res = model.predict(frame, conf=float(conf), imgsz=int(imgsz),
                            classes=[0], device=device, max_det=5,
                            verbose=False)[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        idx = int(confs.argmax())
        b = normalize_hoop_box(xyxy[idx])
        if b is None:
            return None
        return (b, float(confs[idx]))
    except Exception as e:
        log.warning(f"[HOOP] 单帧检测失败: {e}")
        return None


def auto_locate_hoop(video_path, start_frame=0, end_frame=None,
                     fps=30.0, total=0, model=None, device="cuda:0",
                     conf=AUTO_HOOP_CONF, samples=AUTO_HOOP_SAMPLES,
                     span_sec=AUTO_HOOP_SPAN_SEC):
    """开局自动标定：抽帧检测篮筐并聚合。

    返回 {"hoop": [x1,y1,x2,y2], "baseline_idx": int, "hits": int, "confidence": float}，
    失败返回 None。
    """
    if not video_path or not os.path.isfile(video_path):
        return None
    if model is None:
        model, _ = get_hoop_model()
    if model is None:
        return None
    try:
        from video_io import VideoReader
    except Exception:
        return None
    reader = None
    try:
        reader = VideoReader(video_path, single_thread=True)
        r_fps = float(reader.fps or fps or 30.0)
        r_total = int(reader.total or total or 0)
        start = max(0, min(int(start_frame or 0), max(r_total - 1, 0)))
        end_cap = int(end_frame) if end_frame and int(end_frame) > start else r_total
        end = min(end_cap, r_total, start + max(1, int(round(span_sec * r_fps))))
        if end <= start:
            return None
        batch = max(1, int(round((end - start) / max(1, int(samples)))))
        dets = []
        for fidx, frame in reader.iter_frames(start=start, end=end, batch=batch):
            det = detect_hoop(model, frame, conf=conf, device=device)
            if det is not None:
                dets.append((det[0], det[1], int(fidx)))
            if len(dets) >= int(samples):
                break
        agg = aggregate_hoop_boxes([(b, c) for b, c, _ in dets],
                                   min_hits=AUTO_HOOP_MIN_HITS)
        if agg is None:
            return None
        hoop_box, hits = agg
        # 取与聚合框中 IoU 最高（同分取置信度高）的那一帧作为基准帧
        best = max(
            dets,
            key=lambda d: (box_iou(d[0], hoop_box), d[1]))
        return {
            "hoop": list(hoop_box),
            "baseline_idx": int(best[2]),
            "hits": int(hits),
            "confidence": round(float(best[1]), 3),
        }
    except Exception as e:
        log.warning(f"[HOOP] 自动标定失败 {video_path}: {e}")
        return None
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


@dataclass
class HoopTrackerEvent:
    action: str              # pending / reanchor / resume
    box: tuple               # 事件对应的篮筐框
    previous: tuple | None = None


class HoopTracker:
    """根据周期性 hoop 检测结果判断镜头是否移动。

    - 检测框与当前锚点一致：清空候选，返回 resume（如果此前处于 pending）；
    - 与锚点不一致：进入 pending，调用方暂停检测；连续 confirm_hits 次抽帧
      的检测框彼此一致，则确认新位置并返回 reanchor；
    - 过渡期间不断变化的框会自动重置候选计数，不会在平移途中误触发。
    """

    def __init__(self, anchor_box, shift_px=HOOP_SHIFT_PX,
                 scale_ratio=HOOP_SCALE_RATIO,
                 confirm_hits=HOOP_CONFIRM_HITS, max_miss=HOOP_MAX_MISS):
        b = _box4(anchor_box)
        if b is None:
            raise ValueError(f"invalid hoop box: {anchor_box}")
        self.anchor_box = tuple(int(round(v)) for v in b)
        self.shift_px = float(shift_px)
        self.scale_ratio = float(scale_ratio)
        self.confirm_hits = max(1, int(confirm_hits))
        self.max_miss = max(1, int(max_miss))
        self.candidate_box = None
        self.candidate_hits = 0
        self.pending = False
        self.miss_count = 0
        self.moves = []

    def _same_pose(self, a, b, shift_mul=1.0, scale_mul=1.0):
        return (box_pose_shift(a, b) <= self.shift_px * shift_mul
                and box_width_change(a, b) <= self.scale_ratio * scale_mul)

    def feed(self, det_box, frame_idx=None):
        if det_box is None:
            self.miss_count += 1
            if self.candidate_box is not None and self.miss_count >= self.max_miss:
                # 长时间检测不到：放弃候选，恢复原锚点（避免永久暂停）
                self.candidate_box = None
                self.candidate_hits = 0
                self.miss_count = 0
                if self.pending:
                    self.pending = False
                    return HoopTrackerEvent("resume", self.anchor_box)
            return None

        det = _box4(det_box)
        if det is None:
            return None
        det = tuple(int(round(v)) for v in det)
        self.miss_count = 0

        if self._same_pose(det, self.anchor_box):
            was_pending = self.pending
            self.candidate_box = None
            self.candidate_hits = 0
            self.pending = False
            return (HoopTrackerEvent("resume", self.anchor_box)
                    if was_pending else None)

        # 与锚点不同：检查是否与已有候选一致（过渡期移动框会不断重置）
        if (self.candidate_box is not None
                and self._same_pose(det, self.candidate_box)):
            self.candidate_hits += 1
            # 候选框用两次检测求平均，减少单帧框抖动
            self.candidate_box = tuple(
                int(round((a + b) / 2.0))
                for a, b in zip(self.candidate_box, det))
        else:
            self.candidate_box = det
            self.candidate_hits = 1

        if self.candidate_hits >= self.confirm_hits:
            old = self.anchor_box
            self.anchor_box = self.candidate_box
            self.candidate_box = None
            self.candidate_hits = 0
            self.pending = False
            self.moves.append({
                "previous": old, "hoop": self.anchor_box,
                "frame_idx": frame_idx,
            })
            return HoopTrackerEvent("reanchor", self.anchor_box, old)

        self.pending = True
        return HoopTrackerEvent("pending", self.candidate_box, self.anchor_box)
