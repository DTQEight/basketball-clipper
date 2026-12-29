"""检测/剪辑/批量业务逻辑。

从原 demo_nicegui.py 抽离，通过 services.state 模块访问/修改运行时状态，
UI 层只需调用本模块的函数并传入参数。
"""
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# 项目根目录（basketball-clipper/）—— 必须在扁平模块导入之前注入 sys.path
def _get_bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).parent.parent.resolve()


_ROOT = _get_bundle_root()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from . import state
from . import video_utils
from . import goal_verifier
from . import thumbnails
from . import hoop_locator
from video_io import get_video_info, read_frame, VideoReader
from app import get_ball_model, get_device, get_ball_class_ids
from tracker import GoalDetector, STATIC_BALL_SEC
from cutter.ffmpeg_cutter import cut_clips, build_encode_args, merge_segments, build_view_filter

log = logging.getLogger("detection")

# 预览片段为进球时刻 ±N 秒（demo_nicegui 卡片时间戳显示与此保持同一来源）
PREVIEW_CLIP_HALF_SEC = 3.0

# 拖拽框选的最小有效边长（像素）：小于它视为手抖误触，不写入标定
MIN_HOOP_SIDE = 24


# ============ 单视频操作 ============

def load_video(video_path, task_token=0):
    """加载视频，返回预览帧和信息字符串。

    作为单视频模式的入口，切换视频时**必须同步清空上一个视频的检测 state**
    （进球列表/预览片段/保留索引），避免 UI 层依赖某分支才清空导致旧数据残留。
    task_token: 非零时锁由本函数持有并在 finally 释放（锁归任务本体）。
    """
    try:
        if not video_path or not video_path.strip():
            return None, "请输入视频文件路径"
        video_path = video_path.strip().strip('"').strip("'")
        if not os.path.exists(video_path):
            return None, f"❌ 文件不存在: {video_path}"
        try:
            info = get_video_info(video_path)
        except Exception as e:
            return None, f"读取失败: {e}"
        # 切换新视频：只把显示别名切到该视频自己的场次（P0-1）。
        # 旧实现直接 clear 全局列表，等于丢掉上一场还在审的结果；现在每场独立，
        # 切回来还能接着看（场次不存在时就是一份空结果）。
        state.activate_session(video_path)
        state.video_state.update(path=video_path, total=info["total"], fps=info["fps"],
                                 codec=info["codec"], current_frame=0,
                                 width=info["width"], height=info["height"])
        state.calib["clicks"] = []
        state.calib["hoop"] = None
        state.calib["baseline_frame"] = None
        state.calib["baseline_idx"] = -1
        frame = read_frame(video_path, 0, total=info["total"], fps=info["fps"])
        preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame is not None else None
        info_str = (f"{info['total']} 帧 | {info['fps']:.1f} fps | "
                    f"{info['width']}x{info['height']} | {info['codec']}")
        return preview, info_str
    finally:
        if task_token:
            state.release_task(task_token)


def _draw_calib_overlay(frame, hoop, clicks):
    """在 BGR 帧上叠加篮筐框 + 点击标记，返回新帧（BGR 上绘制，调用方再转 RGB）。"""
    out = frame.copy()
    if hoop:
        x1, y1, x2, y2 = hoop
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(out, "HOOP", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.line(out, (x1 - 30, y1), (x2 + 30, y1), (0, 255, 255), 1)
        cv2.line(out, (x1 - 30, y2), (x2 + 30, y2), (255, 0, 255), 1)
    for i, (x, y) in enumerate(clicks):
        cv2.circle(out, (x, y), 10, (255, 255, 0), -1)
        cv2.putText(out, str(i + 1), (x - 6, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    return out


def preview_frame(frame_idx):
    """预览指定帧。"""
    if state.video_state["path"] is None:
        return None, "请先加载视频"
    frame = read_frame(state.video_state["path"], int(frame_idx),
                       total=state.video_state["total"], fps=state.video_state["fps"])
    if frame is None:
        return None, "读取帧失败"
    out = _draw_calib_overlay(frame, state.calib["hoop"], state.calib["clicks"])
    ts = int(frame_idx) / state.video_state["fps"]
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), f"帧 {frame_idx} ({ts:.1f}s)"


def click_calibrate(x, y):
    """点击标定：2 个点为对角，框住**篮筐 + 篮网**（不是只框筐圈）。

    框的语义贯穿三处：状态机的「上方 / 筐内 / 下方」以框边为准（球在框内
    需停留 2~4 帧）、AI 三臂裁剪取 3.2 × 框高、YOLO 接受范围按框宽高外扩。
    """
    if state.video_state["path"] is None:
        return None, "请先加载视频"
    frame_idx = state.video_state["current_frame"]
    # 整个函数只读一次目标帧：基准帧与叠加显示复用同一份
    # （旧实现读两次 read_frame，各自 open+seek，大视频标定手感明显变慢）
    frame = read_frame(state.video_state["path"], int(frame_idx),
                       total=state.video_state["total"], fps=state.video_state["fps"])
    state.calib["clicks"].append((x, y))
    status = f"点击 ({x},{y})，已收集 {len(state.calib['clicks'])}/2 个点"
    if len(state.calib["clicks"]) >= 2:
        p1, p2 = state.calib["clicks"][:2]
        x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
        x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
        state.calib["hoop"] = (x1, y1, x2, y2)
        if frame is not None:
            state.calib["baseline_frame"] = frame  # read_frame 返回全新数组，无需 copy
            state.calib["baseline_idx"] = int(frame_idx)
        status = f"篮筐+篮网已标定: ({x1},{y1}) - ({x2},{y2}) | 基准帧: 第 {int(frame_idx)} 帧"
        state.calib["clicks"] = []
    if frame is None:
        return None, status
    out = _draw_calib_overlay(frame, state.calib["hoop"], state.calib["clicks"])
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), status


def set_hoop_rect(x1, y1, x2, y2):
    """拖拽框选落点：以两个对角 (x1,y1)-(x2,y2) 直接设篮筐框。

    语义与 click_calibrate 的两点版本完全一致（同为「篮筐+篮网」的外接矩形），
    区别只是不经过中间点击点、不产生「已收集 1/2 个点」的半成品状态。
    过小的框（任一边 < MIN_SIDE）视为误触，不写入标定。
    """
    if state.video_state["path"] is None:
        return None, "请先加载视频"
    x1, x2 = sorted((int(x1), int(x2)))
    y1, y2 = sorted((int(y1), int(y2)))
    if (x2 - x1) < MIN_HOOP_SIDE or (y2 - y1) < MIN_HOOP_SIDE:
        return None, f"框太小（{x2 - x1}×{y2 - y1}），已忽略；请拖出篮筐加篮网的范围"
    frame_idx = int(state.video_state["current_frame"] or 0)
    frame = read_frame(state.video_state["path"], frame_idx,
                       total=state.video_state["total"], fps=state.video_state["fps"])
    state.calib["clicks"] = []
    state.calib["hoop"] = (x1, y1, x2, y2)
    if frame is not None:
        state.calib["baseline_frame"] = frame  # read_frame 返回全新数组，无需 copy
        state.calib["baseline_idx"] = frame_idx
    status = f"篮筐+篮网已标定: ({x1},{y1}) - ({x2},{y2}) | 基准帧: 第 {frame_idx} 帧"
    if frame is None:
        return None, status
    out = _draw_calib_overlay(frame, state.calib["hoop"], state.calib["clicks"])
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), status


def reset_hoop():
    """重置篮筐标定。"""
    state.calib["clicks"] = []
    state.calib["hoop"] = None
    state.calib["baseline_frame"] = None
    state.calib["baseline_idx"] = -1
    return "已重置，请重新框选篮筐+篮网"


def auto_calibrate_hoop(video_path=None, start_frame=None):
    """用 hoop 检测模型自动标定当前视频的篮筐与基准帧。

    返回 (叠加框预览帧 RGB 或 None, 状态文本)。
    """
    vp = video_path or state.video_state.get("path")
    if not vp:
        return None, "请先加载视频"
    if not os.path.isfile(vp):
        return None, "视频文件不存在"
    cur = state.video_state.get("path")
    if video_path and cur and cur != video_path:
        return None, "视频已切换，本次自动标定未生效"
    device = get_device()
    if device == "cpu":
        return None, "未检测到可用 CUDA，无法自动标定"
    total = int(state.video_state.get("total") or 0)
    fps = float(state.video_state.get("fps") or 30.0)
    if total <= 0 or fps <= 0:
        try:
            info = get_video_info(vp)
            total, fps = int(info["total"]), float(info["fps"])
        except Exception as e:
            return None, f"读取视频信息失败: {e}"
    sf = int(start_frame) if start_frame is not None else 0
    _t0 = time.time()
    log.info(f"[CALIB] 自动标定开始: {vp} frames={total} fps={fps}")
    located = hoop_locator.auto_locate_hoop(
        vp, start_frame=sf, end_frame=total, fps=fps, total=total,
        device=device, conf=hoop_locator.AUTO_HOOP_CONF)
    if not located:
        log.warning(f"[CALIB] 自动标定失败：未检测到篮筐 ({vp})")
        return None, "未检测到篮筐，请手动点「框选篮筐」拖框标定"
    hoop_box = tuple(int(v) for v in located["hoop"])
    base_idx = int(located["baseline_idx"])
    frame = read_frame(vp, base_idx, total=total, fps=fps)
    if frame is None:
        return None, f"读取基准帧失败（帧 {base_idx}）"
    if state.video_state.get("path") != vp:
        return None, "视频已切换，本次自动标定未生效"
    state.calib["hoop"] = hoop_box
    state.calib["baseline_frame"] = frame
    state.calib["baseline_idx"] = base_idx
    state.calib["clicks"] = []
    out = _draw_calib_overlay(frame, state.calib["hoop"], [])
    status = (f"自动标定完成：篮筐 ({hoop_box[0]},{hoop_box[1]})-"
              f"({hoop_box[2]},{hoop_box[3]}) | 基准帧 {base_idx} | "
              f"命中 {located.get('hits', 0)} 帧")
    log.info(f"[CALIB] 自动标定完成: hoop={list(hoop_box)} baseline={base_idx} "
             f"hits={located.get('hits', 0)} elapsed={time.time() - _t0:.1f}s")
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), status


# ============ 预览片段生成 ============

# ===== 预览切片的打点开关（诊断用，默认关）=====
# 背景：预览片段的每片段成本约 6~9s（与视频长短无关），但不知道钱花在哪——
# 等 NVENC 会话配额？读网络盘源？1080p 解码？480p 编码？
# PREVIEW_PROFILE=True  → 逐片段打印明细（等锁/ffmpeg/回退）
# PREVIEW_PROBE_N>0    → 对前 N 个片段额外跑一次「只读源+解码、不编码」探针，
#                        用「ffmpeg 墙钟 − 探针」近似拆出编码占比（每个探针多花约 1s）
# 无论开关如何，每场都会在日志里留一行汇总（等锁/ffmpeg 的中位与最大、回退次数）。
PREVIEW_PROFILE = False
PREVIEW_PROBE_N = 0


def _preview_timing_summary(records):
    """把逐片段打点汇总成一行摘要（纯函数，便于单测）。

    records: [{"wait": 等锁秒, "wall": ffmpeg 墙钟秒, "probe": 只读+解码秒|None,
               "fallback": bool}, ...]
    """
    if not records:
        return '预览打点: 无片段'
    def _med(vals):
        s = sorted(v for v in vals if v is not None)
        return s[len(s) // 2] if s else float('nan')
    wall = [r.get('wall') for r in records]
    wait = [r.get('wait') or 0.0 for r in records]
    probe = [r.get('probe') for r in records if r.get('probe') is not None]
    n_fb = sum(1 for r in records if r.get('fallback'))
    tot_wall = sum(v for v in wall if v)
    tot_wait = sum(wait)
    parts = ['预览打点: %d 片段 | ffmpeg 合计 %.1fs | 等锁合计 %.1fs（%.0f%%）'
             % (len(records), tot_wall, tot_wait,
                100 * tot_wait / max(tot_wall + tot_wait, 1e-9))]
    parts.append('等锁 中位/最大 %.2f/%.2fs' % (_med(wait), max(wait) if wait else 0.0))
    if any(v for v in wall):
        parts.append('ffmpeg 中位/最大 %.2f/%.2fs'
                     % (_med(wall), max(v for v in wall if v)))
    if probe:
        mp, mw = _med(probe), _med(wall)
        parts.append('探针(只读+解码) 中位 %.2fs → 编码约占 %.0f%%'
                     % (mp, 100 * max(0.0, mw - mp) / max(mw, 1e-9)))
    if n_fb:
        parts.append('NVENC 回退 %d 次' % n_fb)
    return ' | '.join(parts)


def _generate_preview_clips(video_path, goals, start, end, fps, total, stamp,
                            progress_callback=None, cancel_check=None):
    """为进球时间戳列表生成预览片段（480p 低分辨率，用于 UI 内预览）。

    片段之间相互独立，用小线程池并行跑 ffmpeg（NVENC 限 2 路、软编 3 路），
    相比串行逐个生成约提速 2.5-3 倍；50 球场景从 ~2 分钟降到 ~40 秒。
    该阶段 GPU 推理已结束，不与检测抢资源。
    返回 clips 列表 [{"ts": float, "path": str, "idx": int}, ...]（按进球顺序排序）
    """
    import imageio_ffmpeg
    import subprocess as _sp
    from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as _FutTimeout

    if not goals:
        return []
    if cancel_check and cancel_check():
        return []

    out_dir = Path(state.CACHE_ROOT) / "demo_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    # 编码参数只检测一次（NVENC 探测是子进程，循环内重复调用会显著拖慢）
    _enc = build_encode_args(ff, quality="preview")
    _is_nvenc = "h264_nvenc" in _enc
    # GeForce 消费卡驱动限制同时 2-5 路 NVENC 会话，保守用 2；软编受 CPU 核数约束用 3
    _workers = 2 if _is_nvenc else 3
    clip_half = int(fps * PREVIEW_CLIP_HALF_SEC)
    # 软编回退参数：NVENC 运行时失败（驱动/会话配额）时单段重切用
    _enc_x264 = None if not _is_nvenc else build_encode_args(ff, quality="preview", use_nvenc=False)
    # 打点记录（多线程 append，CPython 下 list.append 原子，无需加锁）
    _preview_recs = []

    # 预览是给人（浏览器）看的：HDR 源（手机 .mov，HLG/PQ）先压成 BT.709 SDR，
    # 否则画面偏淡；SDR 源只钉颜色标记。**检测本身照旧直接读源文件**，不受影响。
    # 只探测一次（PyAV 开容器，几十毫秒），线程池里复用同一串滤镜。
    _view_vf = build_view_filter(video_path, scale="scale=-2:480")

    def _cut_cmd(clip_path, seg_start_sec, seg_dur_sec, enc_args):
        return [ff, "-y", "-loglevel", "error",
                "-ss", f"{seg_start_sec:.3f}", "-i", video_path,
                "-t", f"{seg_dur_sec:.3f}",
                "-vf", _view_vf] + enc_args + \
               ["-movflags", "+faststart", clip_path]

    def _probe_decode(seg_start_sec, seg_dur_sec):
        """只读源 + 解码 + 缩放、不编码（输出丢到 null），返回墙钟秒。

        与真实切片走同样的 -ss/-i/-vf，只把「编码+写盘」换成 null muxer，
        因此「切片墙钟 − 探针」近似就是编码+写盘那段。
        """
        cmd = [ff, "-loglevel", "error",
               "-ss", f"{seg_start_sec:.3f}", "-i", video_path,
               "-t", f"{seg_dur_sec:.3f}",
               "-vf", _view_vf, "-f", "null", "-"]
        _t = time.time()
        _sp.run(cmd, creationflags=state.SBOX, capture_output=True,
                text=True, timeout=60)
        return time.time() - _t

    def _run_cut(clip_path, seg_start_sec, seg_dur_sec, enc_args):
        """跑一次 ffmpeg 切片。失败抛异常（含 stderr 尾部）。

        返回 (等锁秒, ffmpeg 墙钟秒)。等锁 = NVENC 信号量排队时间（软编恒为 0）
        ——信号量把整条 ffmpeg（含读源/解码）都圈在里面，所以等锁与执行互斥。
        """
        cmd = _cut_cmd(clip_path, seg_start_sec, seg_dur_sec, enc_args)
        wait = 0.0
        if "h264_nvenc" in enc_args:
            _t0 = time.time()
            with state.nvenc_semaphore:
                wait = time.time() - _t0
                _t1 = time.time()
                _r = _sp.run(cmd, creationflags=state.SBOX, capture_output=True,
                             text=True, timeout=60)
                wall = time.time() - _t1
        else:
            _t1 = time.time()
            _r = _sp.run(cmd, creationflags=state.SBOX, capture_output=True,
                         text=True, timeout=60)
            wall = time.time() - _t1
        if _r.returncode != 0:
            tail = (_r.stderr or "")[-1500:].strip()
            raise RuntimeError(f"ffmpeg exit {_r.returncode}: {tail}")
        return wait, wall

    def _cut_one(gi, gts):
        """切单个片段，成功返回 clip dict，失败/取消返回 None（异常不外抛）。

        NVENC 失败时自动回退软编重切一次，降低 clips < goals（预览失败的
        真实进球从集锦中二次丢失）的概率。
        """
        if cancel_check and cancel_check():
            return None
        gframe = int(gts * fps)
        seg_start = max(start, gframe - clip_half)
        seg_end = min(end, gframe + clip_half)
        if seg_end <= seg_start:
            return None
        clip_path = str(out_dir / f"goal_{gi}_{int(gts)}s_{stamp}.mp4")
        seg_start_sec = seg_start / fps
        seg_dur_sec = (seg_end - seg_start) / fps
        enc_args = _enc
        # 打点：wait/wall 为两次尝试（含回退）的累计值
        rec = {"gi": gi, "ts": gts, "wait": 0.0, "wall": 0.0,
               "probe": None, "fallback": False, "ok": False}
        try:
            for _attempt in range(2):  # 第 2 次 = NVENC 失败后软编重试
                try:
                    _wait, _wall = _run_cut(clip_path, seg_start_sec, seg_dur_sec, enc_args)
                    rec["wait"] += _wait
                    rec["wall"] += _wall
                    if os.path.exists(clip_path) and os.path.getsize(clip_path) > 0:
                        if PREVIEW_PROBE_N > 0 and gi < PREVIEW_PROBE_N:
                            try:
                                rec["probe"] = _probe_decode(seg_start_sec, seg_dur_sec)
                            except Exception as _pe:
                                log.warning(f"[WARN] 预览打点探针失败 ({gts:.1f}s): {_pe}")
                        rec["ok"] = True
                        # P1-4：切片阶段顺手生成缩略图（缓存命中则零成本）。
                        # 放在 worker 里做：此时 GPU 在编码、CPU 空闲，比 UI 首次
                        # 打开时逐张解码（40 个约 15 秒）划算得多。
                        try:
                            thumbnails.ensure(clip_path)
                        except Exception as _te:
                            log.warning(f"[WARN] 缩略图生成失败 ({gts:.1f}s): {_te}")
                        return {"ts": gts, "path": clip_path, "idx": gi}
                    log.warning(f"[WARN] 预览片段生成空文件 ({gts:.1f}s)，跳过")
                    return None
                except Exception as e:
                    if _attempt == 0 and _enc_x264 is not None:
                        log.warning(f"[WARN] 预览片段 NVENC 失败 ({gts:.1f}s)，回退软编重切: {e}")
                        rec["fallback"] = True
                        enc_args = _enc_x264
                        continue
                    log.warning(f"[WARN] 预览片段生成失败 ({gts:.1f}s): {e}")
                    # 清理失败残留的半截文件（旧实现留着 0 字节文件占目录）
                    try:
                        if os.path.exists(clip_path):
                            os.remove(clip_path)
                    except OSError:
                        pass
                    return None
            return None
        finally:
            # 取消/空文件/失败也留档——这些才是「为什么慢」的高价值样本
            _preview_recs.append(rec)
            if PREVIEW_PROFILE:
                log.info('[打点] 片段 %d ts=%.1fs 等锁 %.2fs ffmpeg %.2fs%s%s%s'
                         % (gi, gts, rec['wait'], rec['wall'],
                            '' if rec['probe'] is None else ' 探针 %.2fs' % rec['probe'],
                            ' 回退' if rec['fallback'] else '',
                            '' if rec['ok'] else ' 失败'))

    clips = []
    _done = 0
    _clips_t0 = time.time()
    cancelled = False
    # 进度回调统一在提交线程（本线程）内触发，保持单线程调用语义，与旧串行版一致
    pool = ThreadPoolExecutor(max_workers=_workers)
    try:
        futs = [pool.submit(_cut_one, gi, gts) for gi, gts in enumerate(goals)]
        _pending = set(futs)
        while _pending:
            try:
                # 1s 轮询：取消后最多等一轮就收尾，而不是等已提交的整批 ffmpeg
                for fut in as_completed(list(_pending), timeout=1.0):
                    _pending.discard(fut)
                    clip = fut.result()
                    if clip is not None:
                        clips.append(clip)
                    _done += 1
                    if progress_callback:
                        # 预计剩余时间：按片段完成速率线性外推
                        _eta_sec = ((len(goals) - _done) / max(_done, 1)
                                    * max(time.time() - _clips_t0, 0.001))
                        progress_callback(80 + 18 * _done / len(goals),
                                          f'生成片段 {_done}/{len(goals)} | 预计剩余 {_eta_sec:.0f}s')
            except _FutTimeout:
                pass
            if cancel_check and cancel_check():
                cancelled = True
                break
    finally:
        if cancelled:
            # 取消：丢弃排队任务，且不等待运行中的切片——否则要等整批已提交的
            # ffmpeg 跑完（几十个片段数分钟），用户看到的就是「点了取消没反应」
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:  # Python < 3.9 没有 cancel_futures
                pool.shutdown(wait=False)
        else:
            pool.shutdown(wait=True)
    # as_completed 完成顺序乱，按进球序恢复，保证卡片时间戳顺序稳定
    clips.sort(key=lambda c: c["idx"])
    # 每场固定留一行打点（含失败/回退片段），用于定性「钱花在等锁/IO/解码/编码哪一段」
    log.info(_preview_timing_summary(sorted(_preview_recs, key=lambda r: r["gi"])))
    return clips


# ============ 检测 ============

# 提前 EOF 判定的末尾容差（帧）：fidx 由 pts 取整算出，区间末尾常有 1~2 帧的
# 边界偏差（实测 1st quarter vs 悍高.mov: 处理 43554 / 区间 43556），这不是截断。
_PARTIAL_TOL_FRAMES = 10


def _is_partial_decode(next_frame, end_frame, cancelled, processed):
    """本次解码是否提前结束（提前 EOF），而非正常跑完区间 / 用户取消（N1）。

    video_io.iter_frames 读到真实数据末尾时（容器层 demux 异常）是静默 return，
    decode_errors 甚至不计数。旧实现只查 processed==0，导致"解出过一部分就已按
    检测完成收尾"——写历史 + 删掉全部断点，后半段进球永久缺失且无法续跑。
    判定为 True 时保留断点并在 UI 标注结果不完整。

    **必须用帧号口径判定**：next_frame 是主循环"下一帧待处理帧号"（正常跑完时
    等于 end_frame），processed 只是已解码帧**计数**。二者在容器时间基异常 / VFR
    的视频上并不同步——实测 Y:/全场录像/2026.08.31-2nd.mp4 解码 13403 帧但帧号
    跑到 3.6 万，用 processed < (end-start) 会恒判"不完整"而误报（还会连带不删断点）。

    processed>0 才判：一帧都没有的情况由上游 decode-fail 分支负责（那条不写历史）。
    末尾留 _PARTIAL_TOL_FRAMES 帧容差（pts 取整造成的 1~2 帧边界偏差不算截断）。
    """
    if cancelled or processed <= 0:
        return False
    return next_frame < end_frame - _PARTIAL_TOL_FRAMES


def _split_marks_by_source(clips):
    """把片段标记按**来源**分成 4 组 ts，返回 (人工√, 人工×, 模型√, 模型×)。

    落盘口径的唯一出口：人工 √/× 进 kept/deleted（训练集读它），模型自动 √/× 进
    auto_kept/auto_rejected。任何"把 clips 上的 mark 写回历史"的地方都必须走这里
    ——少一处就会相互撤销：人工点一次卡片就把模型的判断洗成人工标签（正样本自证），
    或把模型判的 × 混进 deleted（负样本闭环）。

    人工侧用 `!= "auto"` 而不是 `== "manual"`：极少数老片段没有 mark_source，
    宁可算人工，也不能让它两侧都不落被凭空丢掉。
    """
    def _ts(mark, auto):
        return [c["ts"] for c in clips
                if c.get("mark") == mark
                and (c.get("mark_source") == "auto") is auto]

    return _ts("keep", False), _ts("reject", False), _ts("keep", True), _ts("reject", True)


def _describe_bands(clips, n_auto):
    """AI 复核日志的后半句：把「模型分带」与「本轮新增自动 √」分开说。

    mark_auto / refresh_auto 的返回值只统计**本轮新增**的自动 √——已有人工标记
    的片段按"人工优先"直接跳过、不计入（见 goal_verifier.refresh_auto）。只打这
    一个数会被读成"模型一个都没通过"：实测踩过——历史里 28/29 个片段带人工标记
    时，日志恒为「自动通过 0/29」，而落盘的 auto=True 其实有 14 个。
    """
    n_hi = sum(1 for c in clips if c.get("auto"))
    n_lo = sum(1 for c in clips if c.get("auto_reject"))
    return (f"模型分带 高 {n_hi} / 中间 {len(clips) - n_hi - n_lo} / 低 {n_lo}；"
            f"本轮新增自动通过 {n_auto}"
            f"（高带里 {n_hi - n_auto} 个已有人工标记，按人工优先未改）")


def _build_verify_snapshot(clips):
    """AI 复核当次分带的留档快照（写进历史的 verify_snapshot，只写一次）。

    为什么需要：人工确认（点「预览」即视为复核过，或点 √/×）会把 clips 上的
    mark_source 从 auto 提升为 manual，随后 labels.auto_kept / auto_rejected
    被整批搬进 kept / deleted——模型当次判了什么，从此在历史里查不到，
    「AI 判对率」只能靠标定前临时抓的快照，忘了抓就永久丢失（2026.09.22
    1st quarter vs 悍高.mov 就只剩一次 21:32 的临时快照可比）。

    所以在写记录的同一刻把「当次口径 + 逐片段分数 + 当次两带 ts」存一份，
    之后任何人工操作都不会碰它（update_history_labels 是读-改-写，只动
    labels 段）。存逐片段分数而不只存两个 ts 列表：以后能按任意阈值离线重算
    分带，不必为了换阈值再跑一遍复核。

    返回 None：AI 复核没跑（clips 上没有 score）→ add_history 跳过该字段。
    """
    try:
        scored = [c for c in clips if c.get("score") is not None]
        if not scored:
            return None
        scores = {}
        for c in scored:
            # 存**原始**合成分，而不是 verify_score：留档的意义是「任何时候都能按
            # 任意阈值/任意校准离线重推分带」。verify_score 是「原始分 + 当次校准
            # 平移」的显示值，存它会导致回读时再叠一次平移。2026.09.28 引入逐场
            # 校准前两者相等，历史数据无需迁移。
            scores[str(round(float(c["ts"]), 3))] = float(c["score"])

        def _band(mark):
            # 只认 mark_source == "auto"：人工 √/× 优先，不混进模型的成绩单
            return sorted(round(float(c["ts"]), 3) for c in scored
                          if c.get("mark") == mark
                          and c.get("mark_source") == "auto")

        # 本场校准平移量（整场同一个值；异常时记 None，便于发现口径不一致）
        shifts = {c["calib_shift"] for c in scored
                  if c.get("calib_shift") is not None}
        calib = dict(goal_verifier.calibration_info())
        calib["shift"] = (round(float(next(iter(shifts))), 4)
                          if len(shifts) == 1 else None)

        return {
            "keep_thr": round(float(goal_verifier.auto_threshold()), 4),
            "reject_thr": round(float(goal_verifier.reject_threshold()), 4),
            "weights": {k: float(v) for k, v in goal_verifier.ENS_WEIGHTS.items()},
            "calib": calib,
            "fingerprint": goal_verifier.model_fingerprint(),
            "auto_kept": _band("keep"),
            "auto_rejected": _band("reject"),
            "scores": scores,
        }
    except Exception as e:
        # 留档失败绝不能连累检测结果落盘
        log.warning(f"[WARN] AI 分带留档快照构建失败（本次不写该字段）: {e}")
        return None


def _restore_scores_from_snapshot(video_path, clips):
    """从历史 verify_snapshot 里按 ts 补回缺失的 AI 分数（幂等、纯本地）。

    旧版本「补跑 AI 复核」只写了历史快照、没回写片段缓存，重启或重新加载历史后
    分数整批消失（看起来像复核白跑）。这里按快照里留的原始分 + 当次校准平移
    复原 score / verify_score，再用 refresh_auto 重算分带，不重跑 GPU。
    """
    try:
        if not clips:
            return 0
        missing = [c for c in clips if c.get("score") is None]
        if not missing:
            return 0
        rec = next((r for r in state.load_history() if r.get("video") == video_path), None)
        snap = (rec or {}).get("verify_snapshot") or {}
        scores = snap.get("scores") or {}
        if not scores:
            return 0
        try:
            _shift = float((snap.get("calib") or {}).get("shift") or 0.0)
        except Exception:
            _shift = 0.0
        n = 0
        for c in missing:
            k = str(round(float(c.get("ts") or 0), 3))
            if k in scores:
                _raw = float(scores[k])
                c["score"] = _raw
                c["verify_score"] = _raw + max(0.0, _shift)
                n += 1
        if not n:
            return 0
        try:
            goal_verifier.refresh_auto(clips)
        except Exception:
            pass
        try:
            state.put_clip_cache(
                state.clip_cache_key(video_path, [float(c.get("ts") or 0) for c in clips]),
                clips)
        except Exception:
            pass
        log.info(f"[LOAD] 从 verify_snapshot 补回 {n} 个 AI 分数（旧版本未落盘）")
        return n
    except Exception as e:
        log.warning(f"[LOAD] 补回 AI 分数失败: {e}")
        return 0


def _persist_marks(video_path, clips, write_manual=True, points_map=None,
                   person_map=None):
    """把 clips 上的标记**按来源**落盘。

    人工 √/× → kept/deleted（训练集读它）；模型 √/× → auto_kept/auto_rejected。
    落盘口径的唯一出口：任何"把 clips 上的 mark 写回历史"的地方都走这里——少一处
    就会相互撤销（人工点一次卡片把模型的判断洗成人工标签，或把模型判的 × 混进
    deleted 形成负样本闭环）。

    write_manual=False 只写模型标签、**不动** kept/deleted：run_detect 的重检测路径
    必须用它。那次运行的 clips 是本次新生成的、不带任何 mark，若照常写就会把空的
    人工列表当成"清空"覆盖掉 add_history 刚按容差重映射保住的人工标注（用户上一轮
    的 √/× 全丢）。人工标签在那条路径上只由 add_history 的重映射负责。

    write_manual=True 时人工标签按**覆盖范围**合并（state._merge_manual_scope）：
    只对"本次 clips 里看得见的 ts"负责，历史中不在 clips 上的旧 √/× 原样保留。
    为什么不能直接全量替换：clips 常常不是该视频全部进球——预览切片部分失败、
    片段被 7 天清理后只重建了一部分，或**重检测后 clips 压根没有回填人工标记**
    （单视频 run_detect 路径不回填，只有批量/历史路径调 _restore_labels_to_clips）。
    此时全量替换会把看不见的旧标签当成"无标记"整批抹掉。

    kept 索引由调用方按各自语义同步（clip_action 只取 √；_sync_marks 在"完全无标记"
    时要保持全选，语义不同）。不抛异常；返回是否成功，方便交互层反馈保存失败。
    """
    manual_keep, manual_rej, auto_keep, auto_rej = _split_marks_by_source(clips)
    _scope = ([c["ts"] for c in clips if c.get("ts") is not None]
              if write_manual else None)
    # 人工点击时文件读写/替换偶尔会被其它进程瞬时占用：失败不是"成功但没保存"，
    # 重试几次避免界面已改、磁盘仍停在旧值（检测途中历史尚未落盘，重试无意义）
    retries = 1 if state.current_task() in ("detect", "batch") else 3
    for attempt in range(retries):
        try:
            ok = bool(state.update_history_labels(
                video_path,
                kept_ts_list=manual_keep if write_manual else None,
                deleted_ts_list=manual_rej if write_manual else None,
                auto_kept_ts_list=auto_keep,
                auto_rejected_ts_list=auto_rej,
                manual_scope=_scope,
                points_map=points_map,
                person_map=person_map,
            ))
        except Exception as e:
            ok = False
            log.warning(f"[MARKS] 标记落盘失败（不影响本次结果）: {e}")
        if ok:
            return True
        if attempt < retries - 1:
            time.sleep(0.15 * (attempt + 1))
    return False


def _full_label_maps(clips):
    """从当前 clips 提取完整 得分/人物 映射，用于整份快照同步（自愈）。"""
    points_map = {}
    person_map = {}
    for c in clips or []:
        ts = c.get("ts")
        if ts is None:
            continue
        try:
            pts = int(c.get("points") or 0)
        except (TypeError, ValueError):
            pts = 0
        points_map[ts] = pts if 0 <= pts <= 3 else 0
        person_map[ts] = str(c.get("person") or "").strip()
    return points_map, person_map


def persist_clips_snapshot(video_path, clips):
    """把 clips 上当前完整的人工标记/得分/人物写回历史，返回是否成功。

    写整份快照而不是单个时间戳：某次保存失败后，下一次任意操作或自动重试都会
    把内存里漏掉的得分一并补写进磁盘，避免界面 22 分、磁盘只有 11 分。
    """
    if not video_path or not clips:
        return False
    points_map, person_map = _full_label_maps(clips)
    return _persist_marks(video_path, clips, write_manual=True,
                          points_map=points_map, person_map=person_map)


def _sync_marks(video_path, clips, write_manual=True):
    """自动标记之后的收尾：同步 kept 索引 + 把标记落盘到历史记录。

    - kept_goal_indices：与 clip_action 同口径（有任何标记时只保留 √ 的索引；
      完全无标记时保持"全选"，导出集锦不过滤，老行为不变）
    - update_history_labels：add_history 只保留磁盘上已有的人工标签，从不读
      clips 上的 mark；自动 √ 不单独写一次，重读历史时标记就全丢了
    - 正负样本都按来源分流（见 _persist_marks）
    - write_manual=False 见 _persist_marks 的说明（run_detect 重检测路径专用）
    返回 (n_keep, n_reject)。不抛异常——标记是增强功能，失败必须静默降级。
    """
    marks = [c.get("mark") for c in clips]
    n_keep = sum(1 for m in marks if m == "keep")
    n_reject = sum(1 for m in marks if m == "reject")
    state.set_kept({i for i, m in enumerate(marks) if m == "keep"}
                   if (n_keep or n_reject) else set(range(len(clips))))
    _persist_marks(video_path, clips, write_manual=write_manual)
    return n_keep, n_reject


def _flush_pending_labels(video_path):
    """补写「检测期间点过的人工标注」（P1 边跑边审）。

    检测途中点 √/× · 得分、分类时历史记录还没落盘，update_history_labels 必然
    失败，标注只留在内存（刷新即丢）。这些点击由 state.queue_pending_label 暂存，
    这里在 add_history 写完记录之后统一补写：manual_scope = 暂存过的 ts，
    范围外的旧标签（上一轮的 √/×）原样保留。

    返回成功写入的条数（0 = 没有暂存或写入失败）。
    """
    pend = state.take_pending_labels(video_path)
    if not pend:
        return 0
    kept = [ts for ts, v in pend.items() if v.get("mark") == "keep"]
    deleted = [ts for ts, v in pend.items() if v.get("mark") == "reject"]
    persons = {ts: v["person"] for ts, v in pend.items() if "person" in v}
    points_map = {ts: v.get("points") or 0 for ts, v in pend.items() if "points" in v}
    try:
        ok = state.update_history_labels(
            video_path, kept, deleted, person_map=persons or None,
            manual_scope=list(pend.keys()), points_map=points_map or None)
    except Exception as e:
        ok = False
        log.warning(f"[LIVE MARK] 检测期间标注补写失败: {e}")
    if not ok:
        log.warning(f"[LIVE MARK] 检测期间 {len(pend)} 条人工标注未能补写")
        return 0
    log.info(f"[LIVE MARK] 已补写检测期间的人工标注 {len(pend)} 条")
    return len(pend)


def parse_ts(text):
    """把用户输入的时间点解析成秒：'256.5' / '4:16.5' / '1:04:16.5'。

    容忍首尾空格、全角冒号。非法输入返回 None——**宁可报错让用户重填，也不要猜**：
    猜错时间点会把他引到错误的画面，比不做更糟。
    """
    if text is None:
        return None
    s = str(text).strip().replace("：", ":")
    if not s:
        return None
    parts = [p.strip() for p in s.split(":")]
    if not 1 <= len(parts) <= 3 or any(p == "" for p in parts):
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if any(v < 0 for v in vals):
        return None
    if len(parts) > 1 and any(v >= 60 for v in vals[1:]):
        return None          # 分/秒位不可能 ≥60（时位不受限）
    total = 0.0
    for v in vals:
        total = total * 60 + v
    return round(total, 3)


def _refresh_kept_indices(clips=None, kept=None):
    """按当前 clips 的标记重算 kept 集合（与 _sync_marks 同口径）。

    有任一标记时只保留 √ 的索引；完全无标记时保持"全选"（导出不过滤，老行为）。
    传入 clips/kept 时只更新该场次（如批量快照），不动全局 state。
    """
    if clips is None:
        clips = state.last_goal_clips
        marks = [c.get("mark") for c in clips]
        n_keep = sum(1 for m in marks if m == "keep")
        n_reject = sum(1 for m in marks if m == "reject")
        state.set_kept({i for i, m in enumerate(marks) if m == "keep"}
                       if (n_keep or n_reject)
                       else set(range(len(clips))))
        return
    if kept is None:
        return
    marks = [c.get("mark") for c in clips]
    n_keep = sum(1 for m in marks if m == "keep")
    n_reject = sum(1 for m in marks if m == "reject")
    new_kept = ({i for i, m in enumerate(marks) if m == "keep"}
                if (n_keep or n_reject) else set(range(len(clips))))
    kept.clear()
    kept.update(new_kept)


def _flush_pending_manual_goals(video_path):
    """补写检测期间手动补录的进球（收尾 add_history 之后调用）。"""
    ts_list = state.take_pending_manual_goals(video_path)
    if not ts_list:
        return 0
    n_ok = 0
    for t in ts_list:
        try:
            status, actual, msg = state.add_manual_goal(video_path, t)
            if status == "exists":
                # 与随后检测出的球重合：确保该时刻仍是 √（人工补录语义）
                state.update_history_labels(
                    video_path, kept_ts_list=[actual], deleted_ts_list=[],
                    manual_scope=[actual])
            if status in ("added", "exists"):
                n_ok += 1
        except Exception as e:
            log.warning(f"[MANUAL] 检测期间手动补录补写失败 {t}s: {e}")
    if n_ok:
        log.info(f"[MANUAL] 已补写检测期间手动补录 {n_ok} 条")
    if n_ok < len(ts_list):
        log.warning(f"[MANUAL] 检测期间手动补录未全部写入（{n_ok}/{len(ts_list)}）")
    return n_ok


def add_manual_goal(ts, person=None, video_path=None,
                    clips_override=None, goals_override=None):
    """人工插入一个进球时间点（补漏检）。ts 可以是秒数，也可以是 '4:16.5' 文本。

    做四件事：① 落盘（`manual_goals` + `labels.kept`，跨重检保留；检测期间先暂存，
    收尾补写）；② 为它切一个预览片段；③ 加进目标场次候选列表并按时间重排；
    ④ 保持 goals 列表同步。
    clips_override/goals_override 用于批量快照模式，不改全局 state。
    返回 (ok, msg, ts)。
    """
    if video_path is None:
        video_path = state.video_state.get("path")
    if not video_path:
        return False, "请先加载视频", None
    sec = parse_ts(ts) if isinstance(ts, str) else (
        round(float(ts), 3) if ts is not None else None)
    if sec is None:
        return False, f"时间点格式不对：{ts!r}（支持 256.5 或 4:16.5）", None
    clips = clips_override if clips_override is not None else state.last_goal_clips
    goals_list = goals_override if goals_override is not None else state.last_goals
    # 检测运行中的当前视频：历史还没落盘（或即将被 add_history 覆盖），先暂存，
    # 由 run_detect 收尾统一补写，避免“批量识别时无法插入补录”。
    live_pending = (clips_override is None
                    and state.current_task() in ("detect", "batch")
                    and video_path == state.video_state.get("path"))
    if clips_override is not None:
        # 批量快照：video_state 可能正指向后台检测中的另一场，时长/帧率必须取快照视频自己的
        total, fps = 0, 30.0
        try:
            rec = state.get_record(video_path) or {}
            total = int(rec.get("video_total_frames") or 0)
            fps = float(rec.get("video_fps") or fps)
        except Exception:
            pass
        if total <= 0 or fps <= 0:
            try:
                _info = get_video_info(video_path)
                total = int(_info["total"])
                fps = float(_info["fps"])
            except Exception:
                total, fps = 0, 30.0
    else:
        total = int(state.video_state.get("total") or 0)
        fps = float(state.video_state.get("fps") or 30.0)
    dur = (total / fps) if (total and fps) else None
    if dur is not None and sec > dur:
        return False, f"时间点 {sec:.1f}s 超出视频时长 {dur:.1f}s", None

    def _refresh_target_kept():
        if clips_override is None:
            _refresh_kept_indices()
            return
        snap = state.batch_results.get(video_path) if video_path else None
        if snap is not None and snap.get("clips") is clips:
            _refresh_kept_indices(clips, snap.get("kept"))

    if live_pending:
        actual = round(float(sec), 3)
        near = next((c for c in clips
                     if abs(float(c.get("ts", -1)) - float(actual)) <= state.MANUAL_DEDUPE_SEC),
                    None)
        if near is not None:
            near["mark"] = "keep"
            near["mark_source"] = "manual"
            near["source"] = near.get("source") or "manual"
            state.queue_pending_label(video_path, near.get("ts", actual), mark="keep")
            _refresh_target_kept()
            return True, f"已在 {actual:.1f}s 有候选（已标 √，未重复添加）", float(actual)
        state.queue_pending_manual_goal(video_path, actual)
        status = "added"
        msg = f"已插入进球 {actual:.1f}s（检测中，收尾写入历史）"
    else:
        status, actual, msg = state.add_manual_goal(video_path, sec, person=person)
        if status == "error":
            return False, msg or "插入失败", None

    # 已有候选（同一进球 / 时间戳重合）：直接标 √ 复用，不制造第二张卡片
    near = next((c for c in clips
                 if abs(float(c.get("ts", -1)) - float(actual)) <= state.MANUAL_DEDUPE_SEC),
                None)
    if near is not None:
        near["mark"] = "keep"
        near["mark_source"] = "manual"
        near["source"] = near.get("source") or "manual"
        if live_pending:
            state.queue_pending_label(video_path, near.get("ts", actual), mark="keep")
        _refresh_target_kept()
        return True, f"已在 {actual:.1f}s 有候选（已标 √，未重复添加）", float(actual)

    clip = {"ts": round(float(actual), 3), "path": None, "idx": len(clips),
            "mark": "keep", "mark_source": "manual", "source": "manual"}
    if live_pending and person:
        state.queue_pending_label(video_path, actual, mark="keep", person=person)
    try:
        made = _generate_preview_clips(video_path, [float(actual)], 0, total,
                                       fps, total, int(time.time()))
        if made and made[0].get("path"):
            clip["path"] = made[0]["path"]
    except Exception as e:
        log.warning(f"[MANUAL] 预览切片失败（候选保留，卡片无预览）: {e}")
    clips.append(clip)
    clips.sort(key=lambda c: float(c.get("ts", 0)))
    for i, c in enumerate(clips):
        c["idx"] = i
    _refresh_target_kept()
    if isinstance(goals_list, list) \
            and not any(abs(float(g) - float(actual)) <= state.MANUAL_DEDUPE_SEC
                        for g in goals_list):
        goals_list.append(float(actual))
        goals_list.sort()
    log.info(f"[MANUAL] 插入进球 {actual:.3f}s（预览 {'OK' if clip['path'] else '无'}）")
    out_msg = msg if live_pending else f"已插入进球 {actual:.1f}s"
    if not clip["path"]:
        out_msg += "（预览切片失败，卡片无预览）"
    return True, out_msg, float(actual)


def remove_manual_goal(ts, video_path=None):
    """删除一条手动插入（连同标签与卡片）。返回 (ok, msg)。"""
    if video_path is None:
        video_path = state.video_state.get("path")
    if not video_path:
        return False, "请先加载视频"
    sec = parse_ts(ts) if isinstance(ts, str) else (
        round(float(ts), 3) if ts is not None else None)
    if sec is None:
        return False, f"时间点格式不对：{ts!r}"
    ok, msg = state.remove_manual_goal(video_path, sec)
    if not ok:
        return False, msg
    # 只摘掉 manual 来源的卡片：检测出的候选不归这个操作管（那是 √/× 的语义）
    state.last_goal_clips[:] = [
        c for c in state.last_goal_clips
        if not (abs(float(c.get("ts", -1)) - float(sec)) <= 1e-3
                and c.get("source") == "manual")]
    for i, c in enumerate(state.last_goal_clips):
        c["idx"] = i
    _refresh_kept_indices()
    if isinstance(state.last_goals, list):
        state.last_goals[:] = [g for g in state.last_goals
                               if abs(float(g) - float(sec)) > 1e-3]
    log.info(f"[MANUAL] 删除手动插入 {sec:.3f}s")
    return True, msg


def _ball_boxes_from_result(res):
    """把 YOLO 推理结果转成候选球框列表（按置信度降序），无检出返回 []。

    返回 [(cx, cy, x1, y1, x2, y2, conf), ...]。

    必须返回**全部**框，不能只返回最高分那一个：ball_pos 的唯一用途是
    「筐邻域有没有球」这个 YOLO 证据（→ GoalDetector.ball_pos_history →
    _check_yolo_near_hoop）。画面里常驻的稳定误报（远端场地上的球/静置物，
    置信度可达 0.5+）会在真球穿过筐口的瞬间以微弱优势胜过真球，把筐边的真球
    挤掉 → 真进球被 YOLO 硬否决。2026.08.15-1st 的 7:35~10:32 空档即由此产生：
    8:14 那球斑块轨迹完整（上沿→下沿），YOLO 在四帧都检出了筐边真球
    （(435,59)0.47 / (377,118)0.45 / (313,197)0.55 / (277,258)0.39），
    却被 (1738,554)0.68 之类的远端误报顶掉，判定连否 13 次。
    """
    if res.boxes is None or len(res.boxes) == 0:
        return []
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    boxes = [(float((x1 + x2) / 2), float((y1 + y2) / 2),
              float(x1), float(y1), float(x2), float(y2), float(c))
             for (x1, y1, x2, y2), c in zip(xyxy, confs)]
    boxes.sort(key=lambda b: b[6], reverse=True)
    return boxes


# ===== 裁剪推理：只推「筐接受框 + 外扩」，不推整帧 =====
# 依据：ball_pos 的唯一用途是 _check_yolo_near_hoop，它只关心
# GoalDetector.yolo_accept_box() 这个范围；整帧推理把区域外的远端误报也喂给
# 模型（argmax 修复前它们会把筐边真球挤掉），且 1920×1080 letterbox 到 1280 后
# 球只剩 ~13-20px。实测各场接受框 +20% 后约 500×580，按 imgsz 640 推（缩放 ~1.1）：
#   · 单次推理像素量降到约 1/4（1280² → 640²）
#   · 球在输入里约 22-33px，比整帧 1280 路径（13-20px）更大，小目标检出率不牺牲
#   · 区域外的误报天然落在输入之外，是 argmax 修复之外的第二道保险
# 2026.09.21 修正：上述「裁剪」在真球帧上是**系统性削弱**，不是偶发。同帧同权重对比
# （4 场 / 80 个真球 / 518 个「整帧认得出而裁剪认不出」的真硬帧）：
#   · 真裁剪@640          硬帧命中 0%     正常帧 180/180      单次 ~22ms
#   · 抹黑画布@640        硬帧命中 64%    正常帧坏 34%        ~22ms
#   · 抹黑画布@1280       硬帧命中 93%    正常帧仅坏 6%       ~45ms
# 两个坏处各占一半：裁剪把球放大到 ~22px 但画布变成竖版小图（488×583，训练分布是 16:9）；
# 抹黑@640 几何对但 1920→640 后球只剩 ~6.7px。
#
# 但**全局换抹黑@1280 不划算**（库里 5 场 A/B，2026.09.21）：召回净 +1 个真球（±1.5s
# 102→103）、误报持平，代价是检测耗时 +14.5%、候选 +13%。原因是事件级召回对单帧分数
# 不敏感——状态机只要窗口里有**一帧**过阈值就够了，只有「整窗一帧都没过」的事件才会漏
# （08.31-3rd 的 449.16s 就是这种）。
# 故采用**两段式**：默认仍走裁剪@640；只在某条轨迹即将被 YOLO 硬否决（整窗无球证据）时，
# 用 YOLO_PROBE_MODE 的档位在当前帧补检一次（见 GoalDetector.yolo_probe）。
YOLO_CROP_MARGIN = 0.2    # 接受框再外扩 20%；<=0 表示整帧推理（旧行为，仅供对照）
YOLO_INPUT_MODE = 'crop'  # 'crop' 真裁剪（默认）/ 'mask' 抹黑画布 / 'full' 整帧
YOLO_PROBE_MODE = 'mask'  # 两段式兜底档：整窗无证据时用它补检；None/'' = 关闭兜底
# 补检证据的置信度门槛：只有 ≥ 该值才写进 tracker 历史（低分证据一律丢弃）。
# 依据（2026.09.21 两段式首轮 A/B）：补检命中 525 次只救回 4 个候选（08.31-3rd ✓），
# 但在密集出手的 09.04-2nd 上命中 36 次却多带 27 个候选、且扰乱了状态机时序
# （真球 492.84 被复位掉）。真球在抹黑@1280 下的分通常 0.7+（449.16 那 6 帧 0.48~0.87），
# 故最初取 0.5 把"模型自己也不确定"的补检证据挡在门外。
# 2026.09.28 下调到 0.35：新机位（20251007 勒流 11 号篮球公园 1st）主档裁剪@640
# 在真球帧上只有 0.169（低于 ball_conf 0.2），而兜底档抹黑@1280 能给到 0.417 ——
# 恰好被 0.5 挡下；该场整场「补检命中 0 次、被 conf<0.5 挡下 11 次」，门槛只干了挡活。
# 下调后该场 6分04秒 的漏球回收（上线配置 `yolo_step=3` 下端到端候选 11 → 13，
# 新增的两处正是 6分04秒 与 6分27秒 两个真球），且 09.21-2nd 的回声对 15 → 2 无回归。
# 注意：BENCHMARKS「篮球检测权重三代对比」要求「调 YOLO_PROBE_CONF 前必须重测
# 抹黑@1280 在正常帧的命中率」——本次下调未重测该项，属已知未覆盖项。
YOLO_PROBE_CONF = 0.35
YOLO_IMGSZ_MASK = 1280    # 抹黑画布推理的输入尺寸（球 ~13-20px，与整帧路径同量级）
YOLO_IMGSZ_CROP = 640     # 真裁剪推理的输入尺寸（缩放 ~1.1，球 ~22-33px）
YOLO_IMGSZ_FULL = 1280    # 整帧推理的输入尺寸


def _yolo_input_box(accept_box, frame_shape, margin=None):
    """YOLO 裁剪推理的输入框 (x1, y1, x2, y2)，整帧坐标；关闭/退化时返回 None。

    **必须 ⊇ 接受框**（不然球可能落在输入之外 → 静默漏球），所以由接受框外扩
    margin 得到，并 clamp 到画面内。

    margin 默认 None = 取模块常量 YOLO_CROP_MARGIN。**不要写成默认参数值**：
    Python 默认参数在函数定义时求值，运行时改常量对已绑定的默认值无效
    （对照实验切换开关时会静默失效）。
    """
    m = YOLO_CROP_MARGIN if margin is None else float(margin)
    if not m or m <= 0:
        return None
    x_lo, y_lo, x_hi, y_hi = (float(v) for v in accept_box)
    if x_hi <= x_lo or y_hi <= y_lo:
        return None
    mx = (x_hi - x_lo) * m
    my = (y_hi - y_lo) * m
    H, W = int(frame_shape[0]), int(frame_shape[1])
    x1 = max(0, int(x_lo - mx))
    y1 = max(0, int(y_lo - my))
    x2 = min(W, int(round(x_hi + mx)))
    y2 = min(H, int(round(y_hi + my)))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None          # 退化框（标定异常）→ 回退整帧
    return x1, y1, x2, y2


def _filter_probe_balls(balls, min_conf=None):
    """补检证据的置信度过滤（纯函数，便于单测）。

    min_conf 默认 None = 取模块常量 YOLO_PROBE_CONF（**不要写成默认参数值**，同 margin）。
    低于门槛的补检证据一律丢弃：它会让状态机把「本来该否决」的轨迹按通过处理，
    实测（2026.09.21）在密集出手的场次会多带大量候选、并把真球的时序复位掉。
    """
    c = float(YOLO_PROBE_CONF if min_conf is None else min_conf)
    return [b for b in (balls or ()) if b[6] >= c]


def _yolo_input(frame, detector, mode=None):
    """返回 (待推理图, x 偏移, y 偏移, imgsz)。

    mode 默认 None = 取模块常量 YOLO_INPUT_MODE（**不要写成默认参数值**，同 margin）：
      'mask' 抹黑画布：整帧画布不动，只把输入框外抹黑；偏移恒为 0（坐标无需换算）
      'crop' 真裁剪：切出输入框，偏移为框左上角（球被放大但画布变竖版小图，实测硬帧命中 0%）
      'full' 整帧：不做任何处理
    输入框由 `_yolo_input_box(accept_box, frame_shape)` 决定，退化（margin<=0 或框无效）时整帧。
    """
    m = YOLO_INPUT_MODE if mode is None else str(mode)
    if m == 'full':
        return frame, 0, 0, YOLO_IMGSZ_FULL
    box = _yolo_input_box(detector.yolo_accept_box(), frame.shape)
    if box is None:
        return frame, 0, 0, YOLO_IMGSZ_FULL
    x1, y1, x2, y2 = box
    if m == 'crop':
        return frame[y1:y2, x1:x2], x1, y1, YOLO_IMGSZ_CROP
    masked = frame.copy()
    masked[:y1, :] = 0
    masked[y2:, :] = 0
    masked[:, :x1] = 0
    masked[:, x2:] = 0
    return masked, 0, 0, YOLO_IMGSZ_MASK


def _shift_balls_to_frame(balls, ox, oy):
    """把裁剪坐标系下的球框映射回整帧坐标（ox/oy 均为 0 时原样返回）。"""
    if not balls or (ox == 0 and oy == 0):
        return balls
    return [(cx + ox, cy + oy, x1 + ox, y1 + oy, x2 + ox, y2 + oy, c)
            for (cx, cy, x1, y1, x2, y2, c) in balls]


def run_detect(start_frame, end_frame, ball_conf, min_gap_sec,
               diff_threshold=15, min_circularity=0.35, min_in_hoop_frames=2,
               min_blob_area=30, search_margin=80, progress_callback=None,
               auto_threshold=True, yolo_step=2, skip_yolo_no_motion=False,
               task_token=0, auto_hoop=True):
    """运行进球检测。返回 (结果文本, 是否成功)。

    task_token: UI 侧 try_acquire_task 返回的 token。
    传入时锁由本函数持有并在 finally 释放（锁归任务本体：NiceGUI 事件 handler 的
    awaitable 由 background_tasks.create_or_defer 调度为全局任务，页面刷新/断开
    并不会取消它，io_bound 线程会照常跑完；UI 侧无法感知线程何时真正结束，
    若由 UI release 会出现"锁已释放、本线程还在写 state"的并发窗口）。
    """
    def _release_lock():
        if task_token:
            state.release_task(task_token)

    if state.video_state["path"] is None:
        _release_lock()
        return "❌ 请先加载视频", False
    # 有断点、无标定 → 先用断点里的参数把标定补上（跨会话/跨中断恢复）。
    # 断点 params 存着当初那次检测的 hoop + baseline_idx；不补的话只能拦用户重画，
    # 而手画的框与断点指纹不一致 → 断点作废 → 整场重跑（数十分钟）。
    _calib_from_cp = False
    if state.calib["hoop"] is None:
        _rec = recover_calib_from_checkpoint(state.video_state["path"])
        if _rec:
            state.calib["hoop"] = _rec["hoop"]
            state.calib["baseline_idx"] = _rec["baseline_idx"]
            try:
                state.calib["baseline_frame"] = read_frame(
                    state.video_state["path"], _rec["baseline_idx"],
                    total=state.video_state.get("total"),
                    fps=state.video_state.get("fps"))
            except Exception as e:
                log.warning(f"[CALIB] 断点基准帧读取失败: {e}")
                state.calib["baseline_frame"] = None
            _calib_from_cp = state.calib["baseline_frame"] is not None
            if _calib_from_cp:
                log.info(f"[CALIB] 已从断点恢复篮筐标定 hoop={_rec['hoop']} "
                         f"baseline_idx={_rec['baseline_idx']}（无需重新画框）")
            else:
                log.warning(f"[CALIB] 断点有标定但基准帧读取失败，退回要求手动标定")
    # 不做 CPU 降级：无 CUDA 时直接拒绝检测（CPU 推理慢约 10 倍，
    # 静默降级会让用户误以为服务正常而空等数小时）
    _device = get_device()

    def _report(pct, msg):
        if progress_callback:
            try:
                progress_callback(pct, msg)
            except Exception:
                pass

    # ===== 自动标定：没有手动框选时用 hoop 模型开局锁定篮筐 =====
    # 只在没有手动标定/断点标定时触发；失败则保留原有手动标定提示。
    if auto_hoop and state.calib["hoop"] is None and _device != "cpu":
        _report(4, '自动检测篮筐位置...')
        _a_fps = state.video_state.get("fps") or 30.0
        _a_total = state.video_state.get("total") or 0
        try:
            _located = hoop_locator.auto_locate_hoop(
                state.video_state["path"],
                start_frame=int(start_frame or 0),
                end_frame=_a_total or None,
                fps=_a_fps, total=_a_total,
                device=_device, conf=hoop_locator.AUTO_HOOP_CONF)
        except Exception as _e:
            log.warning(f"[CALIB] 自动标定异常（回退手动标定）: {_e}")
            _located = None
        if _located:
            _auto_hoop = tuple(int(v) for v in _located["hoop"])
            _auto_base_idx = int(_located["baseline_idx"])
            try:
                _auto_base_frame = read_frame(
                    state.video_state["path"], _auto_base_idx,
                    total=_a_total or None, fps=_a_fps)
            except Exception as _e:
                log.warning(f"[CALIB] 自动标定基准帧读取失败: {_e}")
                _auto_base_frame = None
            if _auto_base_frame is not None:
                state.calib["hoop"] = _auto_hoop
                state.calib["baseline_idx"] = _auto_base_idx
                state.calib["baseline_frame"] = _auto_base_frame
                state.calib["clicks"] = []
                log.info(f"[CALIB] 自动标定成功: hoop={list(_auto_hoop)} "
                         f"baseline_idx={_auto_base_idx} "
                         f"hits={_located.get('hits')} conf={_located.get('confidence')}")

    if state.calib["hoop"] is None:
        _release_lock()
        return "❌ 未检测到篮筐，请先点击画面框住篮筐+篮网（2 个点）", False
    if state.calib["baseline_frame"] is None:
        _release_lock()
        return "❌ 基准帧差法需要基准帧，请重新标定", False
    if _device == "cpu":
        _release_lock()
        return "❌ 未检测到可用 CUDA，请检查显卡驱动/CUDA 环境后重启服务（不支持 CPU 推理）", False

    hoop = state.calib["hoop"]
    fps = state.video_state["fps"]
    total = state.video_state["total"]
    start = max(0, int(start_frame or 0))
    end = int(end_frame) if end_frame and int(end_frame) > 0 else total
    # 区间合法性必须先于 clamp 校验：旧实现先 `max(start+1, end)` 强制抬升，
    # 使"结束 ≤ 起始"（如 500→100）永远检查不到，静默对 1 帧跑完整流程并
    # 返回"成功"，结果误导。
    if end <= start:
        _release_lock()
        return "❌ 结束帧必须大于起始帧", False
    end = min(max(start + 1, end), total)
    if end <= start:
        _release_lock()
        return "❌ 结束帧必须大于起始帧（且不超出视频总帧数）", False

    # ===== 断点续识别辅助量（必须在恢复逻辑改写 start 之前确定）=====
    # _orig_start: 完整检测区间的原始起始帧。断点恢复会把 start 改写为断点帧，
    #   但预览片段边界（恢复点之前的进球也要有片段）和统计口径
    #   （video_duration_sec / processed_frames 等）都必须用完整区间，不能被恢复点截断
    # _resume_frame: 下一帧待处理帧号。feed 完一帧后更新为 fidx+1，
    #   三处 checkpoint 保存点统一存它：存"已 feed 的帧号"会导致恢复时该帧被
    #   二次 feed（blob_in_hoop_frames 同帧 +2 等状态机污染）
    # _prev_elapsed: 断点之前的累计检测耗时（秒），恢复后 proc_fps /
    #   speed_vs_realtime / elapsed_sec 用全程口径，与从头跑可比
    _orig_start = start
    _resume_frame = start
    _prev_elapsed = 0.0
    processed = 0

    # ===== 入口一次性快照本次检测的全部输入（P1） =====
    # 旧实现生命周期内 4 次读取 state.video_state["path"]（预热 reader / 正式 reader /
    # 预览片段 / 写历史），批量检测运行数十分钟，期间 UI 切换视频会改写全局 path，
    # 导致同一 run_detect 的不同阶段取到不同视频 → 历史记录与实际检测视频错位。
    video_path = state.video_state["path"]
    baseline_frame = state.calib["baseline_frame"]
    baseline_idx = state.calib["baseline_idx"]
    video_width = state.video_state.get("width")
    video_height = state.video_state.get("height")

    # ===== 场次绑定（P0-1）=====
    # 结果写进"本视频自己的场次"，并把全局显示别名指向它。这样单视频/批量
    # 共用同一容器：后台检测某场时，前台切到已完成的另一场可以照常审核。
    _t_entry = time.time()
    _sess = state.session_for(video_path)
    _sess.update(status="running", finished_at="", verify_state="idle",
                 verify_msg="", hoop=list(hoop) if hoop else None,
                 source=("batch" if state.batch_current_video else "single"),
                 timing={"prepare_sec": 0.0, "detect_sec": 0.0,
                         "slice_sec": 0.0, "verify_sec": 0.0, "persist_sec": 0.0})
    state.activate_session(video_path)

    # ===== 退出兜底（P0-2）=====
    # 让正常取消路径在 SIGTERM/SIGINT/atexit 时把最新断点写盘：
    # 取消分支会 save_checkpoint（含当前 _resume_frame / detector 状态），
    # 这比只依赖 300 帧一次的节流保存能救回最多 300 帧的进度。
    def _shutdown_flush(_reason=""):
        try:
            state.cancel_event.set()
            _deadline = time.time() + 4.0
            while state.current_task() == "detect" and time.time() < _deadline:
                time.sleep(0.1)
        except Exception:
            pass

    state.register_shutdown_flusher(_shutdown_flush)

    # ===== 断点续识别：构建参数指纹 + 检查已有 checkpoint =====
    _cp_params = {
        "hoop": hoop, "baseline_idx": baseline_idx, "fps": fps,
        "start_frame": start, "end_frame": end,
        "ball_conf": ball_conf, "min_gap_sec": min_gap_sec,
        "diff_threshold": int(diff_threshold),
        "min_circularity": float(min_circularity),
        "min_in_hoop_frames": int(min_in_hoop_frames),
        "min_blob_area": int(min_blob_area), "search_margin": int(search_margin),
        "auto_threshold": bool(auto_threshold),
        "yolo_step": int(yolo_step), "skip_yolo_no_motion": bool(skip_yolo_no_motion),
    }
    _checkpoint = state.load_checkpoint(video_path, _cp_params)
    _resuming = _checkpoint is not None
    # B7：断点已到/越过本次区间末尾（旧版在"恰好处理完最后一帧才取消"时误存的
    # "已处理到末尾"断点）→ 没有任何可续内容。若照常续跑，start 被改写为 end，
    # 主循环 0 帧空跑后还误写一条重复历史。删除断点按从头跑。
    if _resuming and _checkpoint.get("current_frame") is not None \
            and int(_checkpoint["current_frame"]) >= end:
        log.info(f"[CHECKPOINT] 断点已到区间末尾（帧 {_checkpoint['current_frame']} >= {end}），"
                 f"无可续内容，删除并从头开始")
        state.delete_checkpoint(video_path, _cp_params)
        _checkpoint = None
        _resuming = False
    # H2: 预热未完成的断点视为无效。自适应阈值开启但断点里没有算出的阈值
    # （典型：预热阶段点取消 → 主循环第一帧即 break，保存了 current_frame≈start、
    # _auto_threshold_value=None 的空断点）。若照常续跑：预热 pass 被跳过、
    # 恢复逻辑又拿不到自适应阈值 → 整个视频静默退化成固定阈值，与同参数
    # 从头跑结果不一致且 UI 上自适应开关仍显示开启。删除断点按从头跑（重跑预热）。
    if _resuming and bool(auto_threshold) \
            and _checkpoint.get("detector_state", {}).get("_auto_threshold_value") is None:
        state.delete_checkpoint(video_path, _cp_params)
        _checkpoint = None
        _resuming = False

    _report(5, '初始化检测器...')
    try:
        # 取消短路：预热阶段已被取消时不再加载模型/构建检测器，
        # 直接走取消返回（旧实现仍会跑完模型加载数秒~十几秒才退出）
        if state.cancel_event.is_set():
            state.last_goal_clips.clear()
            state.kept_goal_indices.clear()
            state.last_goals.clear()
            return "已取消（预热阶段）", False
        # ============================================================
        # 步骤A（预热前置 pass）：auto_threshold=True 时先跑前 30s 帧算阈值
        # 预热阶段不跑 YOLO，不判定进球，只收集 P95，算出最终自适应阈值。
        # 然后正式检测用这个阈值 + auto_threshold=False 从帧0完整检测，
        # 避免视频开头进球被预热期跳过。
        # ============================================================
        _warmup_info = None   # 保存预热阶段诊断（auto_threshold_value / median / samples）
        _effective_diff_threshold = int(diff_threshold)
        if bool(auto_threshold) and not _resuming:
            _report(6, '预热：收集前30s帧噪声水平...')
            _warmup_detector = GoalDetector(
                hoop, baseline_frame=baseline_frame,
                min_gap_sec=float(min_gap_sec),
                diff_threshold=int(diff_threshold),
                min_blob_area=int(min_blob_area),
                search_margin=int(search_margin),
                loose_mode=True,
                yolo_confirm=True, rolling_baseline_sec=60.0,
                min_circularity=float(min_circularity),
                min_in_hoop_frames=int(min_in_hoop_frames),
                auto_threshold=True,
                fps=fps)
            # ceil 修正：iter_frames 是半开区间 [start, end)，需要保证区间内存在
            # 满足 (fidx-start)/fps >= 30s 的帧，预热完成判定才能触发。
            # fps=30.0 时 int(900)+1=901 即可（900/30=30.0s 但取不到）；
            # fps=30.04 时 int(901.2)+1=902 → 902/30.04=30.03s ✓
            # 若用 int+1 会得到 901 → 29.99s < 30s，预热永远差 1 帧不触发（ABORT 回退）
            _warmup_end = min(end, start + int(math.ceil(30.0 * max(fps, 1.0))) + 1)
            _warmup_n = max(0, _warmup_end - start)
            _ws = time.time()
            _warmup_reader = VideoReader(video_path)
            try:
                for _wfidx, _wframe in _warmup_reader.iter_frames(start=start, end=_warmup_end, batch=1):
                    # 预热期只跑 diff 收集 P95，ball_pos=None 跳过 YOLO（省显存/耗时）
                    _warmup_detector.feed(None, _wfidx, fps, frame=_wframe)
                    # 预热进度反馈（旧实现停在 6% 无增量，长视频像卡死）
                    if (_wfidx - start) % 150 == 0:
                        _report(6 + 3 * (_wfidx - start) / max(_warmup_n, 1),
                                f'预热采样 {(_wfidx - start)}/{_warmup_n} 帧...')
                    if _warmup_detector._warmup_done:
                        break
                    # 预热循环也响应取消（旧实现不检查，点取消后还要无响应跑完约 900 帧）
                    if state.cancel_event.is_set():
                        break
            finally:
                _warmup_reader.close()
            if _warmup_detector._warmup_done and _warmup_detector._auto_threshold_value is not None:
                _effective_diff_threshold = int(_warmup_detector._auto_threshold_value)
                _we = time.time()
                log.info(f"[WARMUP DONE] 预热 {_we-_ws:.1f}s | "
                         f"阈值 = median(P95)={_warmup_detector._warmup_p95_median:.1f} + 8 = {_effective_diff_threshold} "
                         f"| 采样 {_warmup_detector._warmup_sample_count} 帧")
                _warmup_info = {
                    "auto_threshold_value": _warmup_detector._auto_threshold_value,
                    "warmup_p95_median": _warmup_detector._warmup_p95_median,
                    "warmup_sample_count": _warmup_detector._warmup_sample_count,
                }
            else:
                # 视频短于30s或预热失败，回退到用户传入的 diff_threshold
                _we = time.time()
                log.info(f"[WARMUP ABORT] 视频过短或未完成预热，回退固定阈值 {diff_threshold}")
                _warmup_info = {
                    "auto_threshold_value": None,
                    "warmup_p95_median": (
                        float(np.median(_warmup_detector._warmup_p95s))
                        if _warmup_detector._warmup_p95s else None
                    ),
                    "warmup_sample_count": len(_warmup_detector._warmup_p95s),
                }
            del _warmup_detector

        # ===== 断点续识别：从 checkpoint 恢复阈值/预热信息 =====
        if _resuming:
            _cp_det_state = _checkpoint.get("detector_state", {})
            _cp_auto_thr = _cp_det_state.get("_auto_threshold_value")
            if _cp_auto_thr is not None:
                _effective_diff_threshold = int(_cp_auto_thr)
            _warmup_info = {
                "auto_threshold_value": _cp_det_state.get("_auto_threshold_value"),
                "warmup_p95_median": _cp_det_state.get("_warmup_p95_median"),
                "warmup_sample_count": _cp_det_state.get("_warmup_sample_count", 0),
            }
            # 起始帧 = checkpoint 的下一帧帧号（从该帧继续，不重复 feed 已处理帧）；
            # 原始起始帧保留在 _orig_start：预览片段边界与统计口径仍用完整区间
            _cp_frame = int(_checkpoint.get("current_frame", start))
            if _cp_frame > start:
                start = _cp_frame
            _resume_frame = start
            # 断点前的累计检测耗时（checkpoint extra.elapsed）：
            # 恢复后的 proc_fps / speed_vs_realtime / elapsed_sec 用全程口径
            try:
                _prev_elapsed = float((_checkpoint.get("extra") or {}).get("elapsed") or 0.0)
            except (TypeError, ValueError):
                _prev_elapsed = 0.0
            log.info(f"[RESUME] 从断点恢复: 帧 {start}, 已检测进球 {len(_cp_det_state.get('goals', []))} 个")

        # 步骤B：正式检测器。
        # - auto_threshold=False：使用预热得到的 _effective_diff_threshold 作为固定阈值
        # - 从 start 帧完整检测，前30s不会再跳过进球
        _use_auto_for_detector = False   # 正式检测阶段永远关闭内部预热
        detector = GoalDetector(hoop, baseline_frame=baseline_frame,
                                min_gap_sec=float(min_gap_sec),
                                diff_threshold=_effective_diff_threshold,
                                min_blob_area=int(min_blob_area),
                                search_margin=int(search_margin),
                                loose_mode=True,
                                yolo_confirm=True, rolling_baseline_sec=60.0,
                                min_circularity=float(min_circularity),
                                min_in_hoop_frames=int(min_in_hoop_frames),
                                auto_threshold=_use_auto_for_detector,
                                fps=fps)
        # 把步骤A计算出的自适应阈值信息挂到正式 detector 上，保持旧代码读取逻辑兼容
        if _warmup_info is not None:
            detector._auto_threshold_value = _warmup_info["auto_threshold_value"]
            detector._warmup_p95_median = _warmup_info["warmup_p95_median"]
            detector._warmup_sample_count = _warmup_info["warmup_sample_count"]
            detector.auto_threshold = bool(auto_threshold)   # 保留用户原始意图用于诊断显示/历史写入

        # ===== 断点续识别：恢复检测器状态机（goals/帧号/斑块状态/基准帧等）=====
        if _resuming:
            detector.set_state(_cp_det_state)

        # 预热阶段取消的再短路：预热跑完到主循环之间还有断点恢复/模型加载等
        # 耗时步骤（数秒~十几秒），此时取消应立即退出，不应继续加载 YOLO/跑主循环
        # （与预热前取消 362-366 行为一致，都清空旧结果避免残留误导）
        if state.cancel_event.is_set():
            state.last_goal_clips.clear()
            state.kept_goal_indices.clear()
            state.last_goals.clear()
            return "已取消（预热阶段）", False
        _report(10, '加载 YOLO 模型...')
        # 心跳：预热结束到 DETECT START 之间原本零日志（_report 只推 UI 不落盘），
        # 服务卡死时无法区分「卡在 YOLO 加载」还是「卡在检测循环」
        log.info("[DETECT] 预热结束，开始加载 YOLO 模型…")
        model, _weights_path = get_ball_model()
        # 按 model.names 反查球类别索引：classes=[0] 只对自定义单类权重成立，
        # 回退 COCO 权重（yolov8n.pt）时类 0 是 person，硬编码会误把球员当球确认
        _ball_classes = get_ball_class_ids(model, _weights_path)
        if not _ball_classes:
            # names 解析不出球类别 = 权重不可信：拒绝检测而不是把 person 当球确认
            # 同步清空旧结果：同一视频重跑失败时 UI 卡片不应残留上一次的
            # 进球/片段（与 YOLO 熔断、异常路径的清理策略对齐）
            state.last_goal_clips.clear()
            state.kept_goal_indices.clear()
            state.last_goals.clear()
            return "❌ 无法从模型类别表识别球类别（model.names 异常），请检查权重文件", False

        # ===== 两段式兜底：装配「备用档补检」 =====
        # 只在某条轨迹即将被 YOLO 硬否决（整窗无球证据）时补检一次，命中即把证据
        # 写进 tracker 历史（见 YOLO_PROBE_MODE 与 GoalDetector.yolo_probe 的说明）。
        # 档位为空、或与默认档相同（补检必然给出同样的"无球"结论）时不装配，
        # detector.yolo_probe 保持 None → 判定路径与旧版逐字节一致。
        if YOLO_PROBE_MODE and str(YOLO_PROBE_MODE) != str(YOLO_INPUT_MODE):
            _probe_gated = [0]      # 被置信度门槛挡下的次数（诊断用）

            def _probe_ball(_frame, _fidx):
                """备用档补检：抹黑画布@1280（或其他 YOLO_PROBE_MODE 档）。

                只有 conf ≥ YOLO_PROBE_CONF 的证据才返回（否则等同于"没找到球"）。
                """
                try:
                    _pimg, _pox, _poy, _pimgsz = _yolo_input(_frame, detector,
                                                             mode=YOLO_PROBE_MODE)
                    _pres = model.predict(_pimg, conf=float(ball_conf), imgsz=_pimgsz,
                                          classes=_ball_classes, device=_device,
                                          verbose=False)[0]
                    _balls = _shift_balls_to_frame(
                        _ball_boxes_from_result(_pres), _pox, _poy)
                    _kept = _filter_probe_balls(_balls)
                    if _balls and not _kept:
                        _probe_gated[0] += 1
                    return _kept or None
                except Exception as e:
                    # 兜底路径失败不能影响主判定（此刻主判定本就是"否决"）
                    log.warning(f"[YOLO PROBE] 补检失败（不影响主判定）: {e}")
                    return None

            detector.yolo_probe = _probe_ball
            detector._probe_gated_ref = _probe_gated

        log.info("[DETECT] YOLO 就绪（%d 个球类别），进入检测循环", len(_ball_classes))
        t0 = time.time()
        # 阶段耗时（P1-6）：准备 = 入口到主循环开始（含断点恢复/预热/模型加载）
        _sess["timing"]["prepare_sec"] = round(t0 - _t_entry, 1)
        t0_str = time.strftime('%H:%M:%S', time.localtime(t0))
        # 统计口径：n_frames 为本次运行待处理帧数（ETA/瞬时速率）；
        # _total_frames 为完整区间帧数（进度/历史记录），断点续跑与从头跑可比
        n_frames = end - start
        _done_before = start - _orig_start      # 断点前已处理帧数（从头跑为 0）
        _total_frames = end - _orig_start       # 完整区间帧数（进度/历史统计口径）
        video_dur_min = _total_frames / max(fps, 1) / 60.0

        # ============ DEBUG: 开始信息 ============
        log.info("\n" + "=" * 68)
        log.info(f"[DETECT START] {t0_str}")
        log.info(f"  Video       : {video_path}")
        log.info(f"  Resolution  : {video_width}x{video_height}  @ {fps:.1f} fps")
        log.info(f"  Frames      : {_orig_start}-{end-1}  ({_total_frames} total, {video_dur_min:.1f} min)")
        if bool(auto_threshold):
            # 如实区分预热成功 / 预热失败回退，避免 ABORT 后仍显示"已预热"误导排查
            _warmup_ok = (_warmup_info is not None
                          and _warmup_info.get("auto_threshold_value") is not None)
            if _warmup_ok:
                log.info(f"  Auto-thresh : ON (已预热, 阈值={_effective_diff_threshold}, P95 中位={_warmup_info.get('warmup_p95_median')})")
            else:
                log.info(f"  Auto-thresh : ON (预热未完成, 回退固定阈值 {_effective_diff_threshold})")
        else:
            log.info(f"  Auto-thresh : OFF (固定阈值 {diff_threshold})")
        log.info(f"  YOLO step   : every {yolo_step} frames  ({100/max(1, int(yolo_step)):.0f}% coverage)")
        if skip_yolo_no_motion:
            log.info(f"  条件跳过    : ON (篮筐无运动时跳过 YOLO)")
        log.info(f"  ball_conf   : {ball_conf}  min_gap : {min_gap_sec}s")
        log.info(f"  min_circ    : {min_circularity}  in_hoop_f : {min_in_hoop_frames}")
        log.info("=" * 68)
        _debug_last_print_time = t0
        _debug_last_processed = 0
        # B7：主循环是否因取消而未跑完。区分"检测中取消"（保存断点、丢弃结果）
        # 与"预览生成阶段才取消"（主检测已跑完，结果应当保留）
        _cancelled_in_loop = False

        _report(15, f'开始检测 {n_frames} 帧...')
        reader = VideoReader(video_path)
        # ===== P1 实时出片：进球一确认就切片，边跑边审 =====
        # 检测循环只把新确认的 ts 入队（每帧一次 len 比较，成本可忽略），
        # 切片丢给独立线程串行做：实测 ffmpeg 1.5 s/球，而进球速率约
        # 1.6 球/分钟，占用率 <5%，不拖慢 96 f/s 的检测主循环。
        # 生成的片段直接追加进 state.last_goal_clips，UI 轮询即可增量渲染。
        import queue as _queue
        import threading as _threading
        _inc_q: "_queue.Queue" = _queue.Queue()
        _inc_stop = _threading.Event()
        _inc_stamp = int(time.time())

        def _inc_worker():
            while True:
                try:
                    _ts = _inc_q.get(timeout=0.2)
                except _queue.Empty:
                    if _inc_stop.is_set():
                        return
                    continue
                if _ts is None:
                    return
                try:
                    _made = _generate_preview_clips(
                        video_path, [float(_ts)], 0, total, fps, total, _inc_stamp)
                except Exception as _e:
                    log.warning(f"[INCR] 实时切片失败 {float(_ts):.1f}s: {_e}")
                    continue
                if not _made:
                    continue
                for _c in _made:
                    _ts_c = float(_c.get("ts", _ts))
                    if not any(abs(float(x.get("ts", -1)) - _ts_c) < 0.05
                               for x in state.last_goal_clips):
                        state.last_goal_clips.append(_c)
                if not any(abs(float(x) - float(_ts)) < 0.05 for x in state.last_goals):
                    state.last_goals.append(float(_ts))

        _inc_thread = _threading.Thread(target=_inc_worker, name="incr-slice", daemon=True)
        _inc_thread.start()
        _inc_seen = len(detector.goals)
        # 跳帧检测：每 N 帧跑一次 YOLO，跳过的帧复用上一帧 ball_pos（只跑 diff）
        # 篮球下落速度 ~8m/s，30fps 下每帧位移 <0.3m，连续 2 帧丢失不会漏检
        _yolo_step = max(1, int(yolo_step))
        # (检测帧号, ball_pos)：复用跳帧结果时保留原始检测帧号，
        # 保持 tracker 时间窗口（±N 帧内球在筐边）的语义准确
        _last_ball = None
        _stat_yolo_called = 0
        _stat_yolo_skipped = 0
        _stat_yolo_failed = 0   # YOLO 推理异常次数（如驱动升级后 CUDA 上下文失效）
        # 镜头漂移跟踪：每 ~1s 抽一帧跑 hoop 模型；模型懒加载（零帧/提前取消不加载）
        _hoop_check_step = max(1, int(round(fps * hoop_locator.HOOP_CHECK_SEC)))
        _hoop_model = None
        _hoop_model_checked = False
        _hoop_tracker = None
        _hoop_segments = []
        try:
            for fidx, frame in reader.iter_frames(start=start, end=end, batch=1):
                if state.cancel_event.is_set():
                    _cancelled_in_loop = True  # 主循环未跑完即取消
                    break
                # ===== 篮筐漂移检查：周期性检测 hoop，确认移动后重锚定 =====
                _hoop_paused = False
                if auto_hoop and (processed % _hoop_check_step == 0):
                    if not _hoop_model_checked:
                        _hoop_model_checked = True
                        _hoop_model, _hoop_weights = hoop_locator.get_hoop_model()
                        if _hoop_model is not None:
                            _hoop_tracker = hoop_locator.HoopTracker(
                                (detector.hoop_x1, detector.hoop_y1,
                                 detector.hoop_x2, detector.hoop_y2))
                            log.info(f"[HOOP] 镜头漂移跟踪已启用 ({_hoop_weights})")
                        else:
                            log.info("[HOOP] 未找到 hoop 模型，跳过镜头漂移跟踪")
                    if _hoop_tracker is not None:
                        _hdet = hoop_locator.detect_hoop(
                            _hoop_model, frame,
                            conf=hoop_locator.AUTO_HOOP_CONF, device=_device)
                        _hevt = _hoop_tracker.feed(
                            _hdet[0] if _hdet else None, fidx)
                        if _hevt is not None:
                            if _hevt.action == "reanchor":
                                detector.reanchor(_hevt.box, frame=frame,
                                                  frame_idx=fidx)
                                _last_ball = None
                                _hoop_segments.append({
                                    "frame": int(fidx),
                                    "sec": round(fidx / max(fps, 1), 2),
                                    "hoop": list(_hevt.box),
                                    "previous": list(_hevt.previous or []),
                                })
                                log.info(
                                    f"[HOOP] 镜头移动已确认，重设篮筐 "
                                    f"{list(_hevt.previous or [])} -> "
                                    f"{list(_hevt.box)} @帧{fidx} "
                                    f"({fidx / max(fps, 1):.1f}s)")
                            elif _hevt.action == "pending":
                                log.info(f"[HOOP] 检测到篮筐位置变化，等待画面稳定... @帧{fidx}")
                            elif _hevt.action == "resume":
                                log.info(f"[HOOP] 画面未移动/已恢复，继续检测 @帧{fidx}")
                    _hoop_paused = bool(_hoop_tracker is not None
                                        and _hoop_tracker.pending)
                ball_pos = None
                ball_frame = None    # ball_pos 对应的真实检测帧号
                need_yolo = False
                _yolo_skipped = False  # 条件跳过标记（用于进度显示）
                # 预热已在前置 pass 完成，正式阶段从帧 0 直接跑检测（不再跳过前30s YOLO/进球）
                # 正式检测：每 _yolo_step 帧一次 YOLO，其余帧复用上一帧结果。
                # 相位用 **processed（本次运行的帧计数）** 而不是 fidx：fidx 由 pts 算出
                # （video_io: fidx = round((pts-start_pts)*tb*fps)），在 pts 稀疏的视频
                # 上一个 fidx 会跨过多个解码帧——实测 Y:/全场录像/2026.08.31-2nd.mp4
                # （13403 帧覆盖 36203 个帧号）改用 fidx 取模后 YOLO 调用从 773 次掉到
                # 204 次，等于把"进球硬确认"的覆盖率砍掉近 3/4（漏球风险）。
                # 续跑相位确实会相对从头跑错开 (start % _yolo_step)，但断点按 300 帧
                # 节流保存、线上 _yolo_step ∈ {2,3} 都整除 300，相位实际仍对齐；
                # 只有"取消时保存"的断点会错开，属边缘场景。**覆盖率优先**。
                need_yolo = ((not _hoop_paused)
                             and (processed % _yolo_step) == 0)
                # ROI 每帧至多算一次：条件跳过判定与 feed 共用
                # （旧实现 has_motion_near_hoop 与 feed 内部各算一次，~1-2ms/帧纯浪费）
                _pending_roi = detector.compute_roi(frame) if (need_yolo and skip_yolo_no_motion) else None
                if need_yolo and skip_yolo_no_motion:
                    # 条件跳过：篮筐区域无运动像素时跳过 YOLO（省 ~60ms）
                    if not detector.has_motion_near_hoop(frame, frame_roi=_pending_roi):
                        need_yolo = False
                        ball_pos = None
                        _last_ball = None
                        _yolo_skipped = True
                        _stat_yolo_skipped += 1
                if need_yolo:
                    _stat_yolo_called += 1
                    try:
                        # classes 过滤：ultralytics 在 NMS 后直接过滤，只保留球类
                        # 省去 CPU 侧全量 .cpu().numpy() 拷贝 + 遍历查找。
                        # _ball_classes 按 model.names 反查（自定义权重=[0]，
                        # COCO 回退权重=[32] sports ball），不再硬编码 [0]
                        # device 用循环外缓存的 _device：运行中设备不会变化，
                        # 每次推理重新 import torch + is_available 属纯冗余（全程 ~2 万次）
                        # 输入范围与 imgsz：见上方「裁剪推理」段——线上走**抹黑画布**
                        # （整帧画布 + 接受框外抹黑，imgsz 1280，球 ~13-20px）；
                        # 'crop'/'full' 两档保留用于对照实验。
                        _crop, _ox, _oy, _imgsz = _yolo_input(frame, detector)
                        res = model.predict(_crop, conf=float(ball_conf), imgsz=_imgsz,
                                            classes=_ball_classes,
                                            device=_device, verbose=False)[0]
                        if res.boxes is not None and len(res.boxes) > 0:
                            # 保留全部球框（见 _ball_boxes_from_result 的说明）；
                            # 第一个（最高分）仍是主球，供跳帧复用等读取方使用。
                            # 'crop' 模式的框要平移回整帧坐标（抹黑/整帧模式偏移为 0），
                            # _check_yolo_near_hoop 的接受框是整帧坐标。
                            ball_pos = _shift_balls_to_frame(
                                _ball_boxes_from_result(res), _ox, _oy) or None
                        _last_ball = (fidx, ball_pos)
                    except Exception as e:
                        # 不能静默吞掉：CUDA 失效（如升级显卡驱动后未重启服务）会
                        # 持续抛异常 → 球位置永远为空 → 所有进球被"YOLO确认"拒绝 → 0 进球空跑全程
                        _stat_yolo_failed += 1
                        if _stat_yolo_failed == 1:
                            import traceback
                            log.error(f"[YOLO ERROR] 首次推理失败: {e}\n{traceback.format_exc()}")
                        # 失败率过高时立即中止（旧实现跑完全程才检查，
                        # CUDA 失效时仍会空跑几十分钟才报错）
                        if (_stat_yolo_called >= 10
                                and _stat_yolo_failed >= _stat_yolo_called * 0.5):
                            log.error(f"[YOLO FAIL] 推理失败率过高，提前中止: "
                                      f"{_stat_yolo_failed}/{_stat_yolo_called}")
                            break
                else:
                    # 跳帧：复用最近一次 YOLO 结果（只在篮筐附近有效），
                    # 帧号用原始检测帧号（位置是 1-2 帧前的，不能用当前帧号）
                    if _last_ball is not None:
                        ball_frame, ball_pos = _last_ball
                if _hoop_paused:
                    # 镜头平移过渡/等待确认：跳过 feed，避免旧筐位产生假候选
                    _last_ball = None
                else:
                    detector.feed(ball_pos, fidx, fps, frame=frame,
                                  ball_frame=ball_frame, frame_roi=_pending_roi)
                    # 新确认的进球 → 交给实时切片线程（只取增量，O(新增)）
                    _ng = len(detector.goals)
                    if _ng > _inc_seen:
                        for _g in detector.goals[_inc_seen:]:
                            _inc_q.put(_g)
                        _inc_seen = _ng
                processed += 1
                # 该帧已完整 feed：恢复点 = 下一帧（存 fidx 会让恢复时重复 feed 此帧）
                _resume_frame = fidx + 1
                # ===== 断点续识别：每 300 帧保存一次 checkpoint =====
                # 存 _resume_frame（下一帧帧号，而非 processed 计数）
                # 已到区间末尾（_resume_frame == end）不必存：恢复后 0 帧空跑
                if processed % 300 == 0 and _resume_frame < end:
                    state.save_checkpoint(
                        video_path, _cp_params, _resume_frame,
                        detector.get_state(),
                        extra={
                            "processed": processed,
                            "yolo_called": _stat_yolo_called,
                            "yolo_skipped": _stat_yolo_skipped,
                            "yolo_failed": _stat_yolo_failed,
                            "elapsed": _prev_elapsed + (time.time() - t0),
                        })
                # 每 10 帧更新一次进度
                if processed % 10 == 0:
                    pct = 15 + 60 * (_done_before + processed) / _total_frames
                    if _hoop_paused:
                        phase = '镜头'
                    elif need_yolo:
                        phase = '检测'
                    elif _yolo_skipped:
                        phase = '跳过'
                    else:
                        phase = '跳帧'
                    # 预计剩余时间：按当前处理速率线性外推（跳过/跳帧比例稳定时准确）
                    _eta_min = ((n_frames - processed) / max(processed, 1)
                                * max(time.time() - t0, 0.001)) / 60.0
                    _report(pct, f'{phase}帧 {_done_before + processed}/{_total_frames} '
                                 f'({(_done_before + processed) * 100 // _total_frames}%) | '
                                 f'预计剩余 {_eta_min:.1f} 分钟')
                # 定期释放 CUDA 缓存：每 500 帧一次（100 帧太频繁，empty_cache 本身会同步阻塞）
                if processed % 500 == 0:
                    try:
                        import torch as _torch
                        if _torch.cuda.is_available():
                            _torch.cuda.empty_cache()
                    except Exception:
                        pass
                # ============ DEBUG: 周期进度（每 30 秒打印一次）============
                _now = time.time()
                if (_now - _debug_last_print_time) >= 30.0 and processed < n_frames:
                    _dt = _now - _debug_last_print_time
                    _df = processed - _debug_last_processed
                    _instant_fps = _df / max(_dt, 0.001)
                    _overall_fps = processed / max((_now - t0), 0.001)
                    _pct = processed / max(n_frames, 1)
                    _eta = (n_frames - processed) / max(_overall_fps, 0.1)
                    _phase_label = '检测'
                    log.info(f"[{time.strftime('%H:%M:%S')}] {_phase_label} {processed:>6d}/{n_frames:<6d} "
                             f"({_pct*100:5.1f}%) | 瞬时 {_instant_fps:>5.0f} f/s  平均 {_overall_fps:>5.1f} f/s | "
                             f"ETA {_eta/60:>4.1f} min | 进球累计 {len(detector.goals):>3d}")
                    _debug_last_print_time = _now
                    _debug_last_processed = processed
        finally:
            reader.close()

        # 主循环结束：让实时切片线程排空队列再收尾（断点续跑时队列可能有积压）。
        # 取消场景不陪着排空——否则用户点了取消还要等十几秒才响应
        _inc_cancelled = state.cancel_event.is_set()
        if _inc_cancelled:
            _inc_stop.set()
        _inc_q.put(None)
        _inc_thread.join(timeout=15 if _inc_cancelled else 180)

        # YOLO 失败率报警：推理环境损坏（如驱动升级后旧进程 CUDA 上下文失效）时，
        # 结果不可信（所有候选进球都会被 YOLO 确认拒绝），直接报错让用户重启服务
        # （循环内已提前中止，这里统一返回错误；两个条件保持一致）
        if _stat_yolo_called >= 10 and _stat_yolo_failed >= _stat_yolo_called * 0.5:
            _fail_pct = _stat_yolo_failed / _stat_yolo_called * 100
            log.error(f"[YOLO FAIL] 推理失败率过高: {_stat_yolo_failed}/{_stat_yolo_called} "
                      f"({_fail_pct:.0f}%)，本次结果不可信，已中止")
            state.last_goal_clips.clear()
            state.kept_goal_indices.clear()
            state.last_goals.clear()
            return (f"❌ YOLO 推理失败率过高 ({_stat_yolo_failed}/{_stat_yolo_called})，"
                    f"疑似 CUDA 环境失效（如升级显卡驱动后未重启服务），请重启服务后重试", False)

        _t1 = time.time()
        _detect_elapsed = _t1 - t0
        _sess["timing"]["detect_sec"] = round(_detect_elapsed, 1)

        # ===== 解码告警：全程 0 帧 =====
        # iter_frames 对损坏 NAL 是逐包容错跳过；若整个区间没有一帧可解码
        # （容器损坏/编码器不支持），主循环空转结束 processed==0，旧实现会
        # 以"检测完成/0 进球"收尾并写一条空历史，把解码失败伪装成正常空结果。
        # 用户主动取消的情况不在此列（走下方取消分支）。
        if processed == 0 and not state.cancel_event.is_set():
            state.last_goal_clips.clear()
            state.kept_goal_indices.clear()
            state.last_goals.clear()
            log.error(f"[DECODE FAIL] {video_path} 区间 {_orig_start}-{end} 未解码到任何帧"
                      f"（decode_errors={getattr(reader, 'decode_errors', 0)}）")
            return ("❌ 视频区间内未解码到任何帧（容器损坏或编码不受支持），"
                    "本次结果未持久化，请检查视频后重试", False)
        # 有帧但跳过部分损坏数据块：留痕便于排查漏检（不影响结果有效性）
        if processed > 0 and getattr(reader, "decode_errors", 0) > 0:
            log.warning(f"[WARN] 解码跳过 {reader.decode_errors} 个损坏数据块"
                        f"（已容错继续，正常处理 {processed} 帧）")

        # ===== 完整性校验：提前 EOF 不能当"检测完成"（N1）=====
        # video_io.iter_frames 读到真实数据末尾时（容器层 demux 异常）是**静默
        # return**，decode_errors 甚至不计数。旧实现只查 processed==0，一旦解出过
        # 任何一帧就按成功收尾：写历史 + 删掉该视频全部断点，后半段进球永久缺失
        # 且无法续跑，UI 只显示"检测完成 | 处理 N 帧"。
        # 真实成因：截断/拷贝中断的 mp4、VFR、容器 frames 头虚高。
        # 处理：保留断点（用户可续跑补齐），历史照写但显式标注"结果不完整"。
        _partial_decode = _is_partial_decode(_resume_frame, end,
                                             state.cancel_event.is_set(), processed)
        if _partial_decode:
            log.error(f"[DECODE PARTIAL] {video_path} 帧号只推进到 {_resume_frame}/{end}"
                      f"（已解码 {processed} 帧，decode_errors="
                      f"{getattr(reader, 'decode_errors', 0)}）：疑似视频截断，"
                      f"保留断点并标注结果不完整")

        goals = sorted(detector.goals)
        if _hoop_segments:
            _sess["hoop_segments"] = list(_hoop_segments)

        # 分桶计时：_t1 之后的三段成本必须分开记。旧口径把「切片 + AI 复核 +
        # 收尾」合并成一个 preview 桶，导致 4~6 分钟的复核被读成「切片慢」
        # （08.31-2nd: preview 5.2 min 里 4.6 min 是复核、切片只占 0.6 min）
        _t_slice_done = _t1
        _t_verify_done = _t1

        # ===== 预览片段生成（B7 取消语义）=====
        # 主循环被取消（_cancelled_in_loop）时不再花数分钟生成预览片段——
        # 生成完也会在下方取消分支被全部删除，纯属浪费，直接走取消收尾。
        # 主循环跑完、取消发生在预览阶段时才生成：cancel_check 会停止
        # 后续尚未开始的切片，已完成的片段保留。
        if not _cancelled_in_loop:
            _report(80, '生成预览片段...')
            # P1：实时切片已经生成的片段保留，只补缺口（按 ts 去重）
            _done_ts = {round(float(c.get("ts", -1)), 3) for c in state.last_goal_clips}
            state.kept_goal_indices.clear()

            _stamp = int(time.time())
            _todo = [g for g in goals if round(float(g), 3) not in _done_ts]
            try:
                state.last_goal_clips.extend(
                    # 片段边界用完整区间 _orig_start（而非恢复后的 start）：
                    # 恢复点之前检测到的进球若距恢复点超过 3 秒，片段会被
                    # _cut_one 的边界钳制直接丢弃（进球卡片无预览、集锦缺球）
                    _generate_preview_clips(video_path, _todo, _orig_start, end,
                                            fps, total, _stamp, progress_callback=_report,
                                            cancel_check=state.cancel_event.is_set)
                )
            except Exception as e:
                # 切片失败不能连坐整场检测：进球已检出、主循环已跑到区间末尾，异常
                # 冒泡会走总 except → 清空结果 + 因 _resume_frame==end 不存断点 +
                # 跳过后面的 add_history = 数十分钟检测成果全部丢弃。这里只降级：
                # 已切好的片段保留（extend 增量消费生成器），缺口由下方
                # _missing_previews 在状态文本里提示。
                log.error(f"[PREVIEW FAIL] 预览片段生成异常"
                          f"（保留已切片段，继续收尾）: {e}")
            # 实时切片与补切的片段混在一起，按进球时间排序保证卡片顺序
            try:
                state.last_goal_clips.sort(key=lambda c: float(c.get("ts", 0)))
            except Exception:
                pass
            _t_slice_done = time.time()
            _sess["timing"]["slice_sec"] = round(_t_slice_done - _t1, 1)

            # ===== AI 复核已解耦（P1-5）=====
            # 复核不再阻塞检测流程收尾：这里只登记"待复核"，检测结果立即落盘，
            # 用户马上就能人工审核；复核由 run_verify 独立后台任务执行，
            # 有自己的进度槽与取消标志（不占用检测锁、不被检测取消连带杀掉）。
            _verify_pending = bool(state.last_goal_clips) and goal_verifier.is_enabled()
            if _verify_pending:
                _sess["verify_state"] = "queued"
                _sess["verify_msg"] = "等待后台复核"
                log.info(f"[VERIFY] 已排队后台复核 {len(state.last_goal_clips)} 个候选")
            _t_verify_done = _t_slice_done
        else:
            # 主循环被取消：不生成预览，列表保持为空（下方取消分支清空并保存断点）
            state.last_goal_clips.clear()
            state.kept_goal_indices.clear()

        if state.cancel_event.is_set():
            if _cancelled_in_loop or processed == 0:
                # 真正的中断（主循环未跑完 / 一帧未处理）：删除本次已生成的片段
                # 文件，清空内存列表，不写入历史（B7）
                _t2 = time.time()
                for _c in list(state.last_goal_clips):
                    try:
                        os.remove(_c["path"])
                    except OSError:
                        pass
                state.last_goal_clips.clear()
                state.kept_goal_indices.clear()
                state.last_goals.clear()
                # ===== 断点续识别：取消时保存最终 checkpoint（用户可从此处继续）=====
                # 仅在有可恢复进度时保存：① 已 feed 过帧（processed > 0）
                # ② 仍有剩余帧（_resume_frame < end）。预热阶段取消、0 帧、
                # 或恰好处理到区间末尾才取消（_resume_frame == end）都没有可
                # 恢复的进度——保存只会制造"已处理到末尾"的假断点，下次继续
                # 后 0 帧空跑并误写一条重复历史（B7）
                if _cancelled_in_loop and processed > 0 and _resume_frame < end:
                    state.save_checkpoint(
                        video_path, _cp_params, _resume_frame,
                        detector.get_state(),
                        extra={
                            "processed": processed,
                            "yolo_called": _stat_yolo_called,
                            "yolo_skipped": _stat_yolo_skipped,
                            "yolo_failed": _stat_yolo_failed,
                            "elapsed": _prev_elapsed + _detect_elapsed,
                        })
                    log.info(f"[{time.strftime('%H:%M:%S')}] [CANCELLED] 已处理 {processed} 帧，取消后退出（可断点续跑）")
                    _sess["status"] = "cancelled"
                    return f"已取消 | 已处理 {processed} 帧（可断点续跑）", False
                log.info(f"[{time.strftime('%H:%M:%S')}] [CANCELLED] 已处理 {processed} 帧，取消后退出")
                _sess["status"] = "cancelled"
                return f"已取消 | 已处理 {processed} 帧", False
            # _cancelled_in_loop=False：取消发生在预览生成阶段，主检测已全部
            # 跑完（_resume_frame==end）。检测结果与已生成的片段全部保留——
            # 旧实现把跑完的结果整体删除并另存一个"已处理到末尾"的假断点，
            # 等于白删数十分钟的检测成果（B7）。片段若有缺失，下方状态文本会提示
            log.info(f"[{time.strftime('%H:%M:%S')}] [CANCELLED-PREVIEW] 取消于预览阶段，保留已完成的检测结果")

        # 检测成功后写入片段缓存并持久化（key 统一走 clip_cache_key，排序+round）
        if state.last_goal_clips:
            state.put_clip_cache(state.clip_cache_key(video_path, goals),
                                 state.last_goal_clips)

        # clips < goals 时显式提示：预览失败的进球是真实的，
        # 用户应知晓集锦将缺少这些球（旧实现静默缩水）
        _missing_previews = len(goals) - len(state.last_goal_clips)

        _report(100, '完成！')
        # ===== 断点续识别：检测成功，清理该视频全部 checkpoint =====
        # 不只删当前参数指纹的一个：残留其他参数的旧断点会让"发现未完成检测"
        # 弹窗每次必现，且用户点"继续"后因指纹不匹配实际从头跑（UI 承诺与
        # 行为不一致）。检测已成功，任何参数组合的旧断点都已无意义
        # 例外（N1）：本次解码不完整（提前 EOF）时**保留断点**——用户点
        # 「继续识别」还能把后半段补齐；删了那部分就永久丢失
        if _partial_decode:
            log.warning("[DECODE PARTIAL] 保留断点不删除，可点「继续识别」补齐剩余帧")
        # 断点删除已延后到 add_history 成功之后（见下方）：先删再写历史时，一旦历史
        # 落盘失败（磁盘/权限/Windows 文件被占用）断点已经没了 → 整场只能从头重跑
        # 就地更新而非重新赋值：kept 集合是场次对象持有的同一份引用，
        # 重新赋值会让场次与全局别名脱钩（切回该场次时拿到空集合）
        state.kept_goal_indices.clear()
        state.kept_goal_indices.update(range(len(state.last_goal_clips)))
        state.last_goals.clear()
        state.last_goals.extend(detector.goals)

        d = detector.diag
        total_yolo = d['yolo_confirmed'] + d['yolo_rejected']
        confirm_rate = d['yolo_confirmed'] / max(total_yolo, 1) * 100

        _t2 = time.time()
        # 全程口径：断点续跑时叠加断点前累计耗时，与从头跑同字段可比（L2）
        _total_elapsed = _prev_elapsed + (_t2 - t0)
        _preview_elapsed = _t_slice_done - _t1            # 仅切片
        _verify_elapsed = _t_verify_done - _t_slice_done  # 仅 AI 复核（四臂）
        _tail_elapsed = _t2 - _t_verify_done              # 缓存落盘/断点清理/统计
        _detect_total = _prev_elapsed + _detect_elapsed
        _proc_fps = (_done_before + processed) / max(_detect_total, 0.001)
        _end_str = time.strftime('%H:%M:%S', time.localtime(_t2))

        # ============ DEBUG: 结束统计 ============
        log.info("")
        log.info("=" * 68)
        log.info(f"[DETECT  END] {_end_str}")
        log.info(f"  Timing      : detect {_detect_total/60:.1f} min + preview {_preview_elapsed/60:.1f} min + verify {_verify_elapsed/60:.1f} min + tail {_tail_elapsed/60:.1f} min = {_total_elapsed/60:.1f} min total")
        log.info(f"  Speed       : {_proc_fps:.1f} frames/sec  (video {video_dur_min:.1f} min / detect {_detect_total/60:.1f} min = {video_dur_min/max(_detect_total/60,0.001):.2f}x vs realtime)")
        log.info(f"  Goals       : {len(goals)} detected")
        if goals:
            _timestamps_str = ", ".join(f"{g:.1f}s" for g in goals[:8]) + ("..." if len(goals) > 8 else "")
            log.info(f"                {_timestamps_str}")
        if _hoop_segments:
            log.info(f"  Hoop drift  : {len(_hoop_segments)} 次自动重标定  |  "
                     + ", ".join(f"{s['sec']:.1f}s->{s['hoop']}" for s in _hoop_segments))
        if skip_yolo_no_motion:
            _yolo_total_scheduled = _stat_yolo_called + _stat_yolo_skipped
            _skip_rate = _stat_yolo_skipped / max(_yolo_total_scheduled, 1) * 100
            log.info(f"  YOLO 调用   : 实际推理 {_stat_yolo_called} 次  |  条件跳过 {_stat_yolo_skipped} 次  ({_skip_rate:.0f}% 跳过率)")
        if _stat_yolo_failed > 0:
            log.info(f"  YOLO 异常   : {_stat_yolo_failed}/{_stat_yolo_called} 次推理失败（详见 [YOLO ERROR] 日志）")
        log.info(f"  YOLO 确认   : {d['yolo_confirmed']}/{total_yolo} ({confirm_rate:.0f}%)  |  "
                 f"上方: {d['cross_above']}  下方: {d['cross_below']}  筐内: {d['in_hoop']}  冷却拒: {d['reject_cooldown']}")
        if d.get('probe_called'):
            _gated = getattr(detector, '_probe_gated_ref', [0])[0]
            log.info(f"  YOLO 兜底   : {YOLO_PROBE_MODE} 档补检 {d['probe_called']} 次  |  "
                     f"补检命中 {d.get('probe_confirmed', 0)} 次"
                     f"（命中率 {100.0 * d.get('probe_confirmed', 0) / max(d['probe_called'], 1):.0f}%）"
                     f"  |  被 conf<{YOLO_PROBE_CONF} 挡下 {_gated} 次")
        if d.get('yolo_static_dropped'):
            log.info(f"  静止剔除    : {d['yolo_static_dropped']} 条球证据被判为静止物体"
                     f"（同一位置持续 ≥{STATIC_BALL_SEC:g}s，见 tracker.STATIC_BALL_*）")
        if detector.auto_threshold:
            if detector._auto_threshold_value is not None:
                if detector._warmup_p95_median is not None:
                    log.info(f"  AutoThresh  : value={detector._auto_threshold_value}  |  median(P95)={detector._warmup_p95_median:.1f}  +8  clamp[8,50]  |  samples={detector._warmup_sample_count}")
                else:
                    log.info(f"  AutoThresh  : value={detector._auto_threshold_value}  |  (P95 数据未保存)")
            else:
                log.info(f"  AutoThresh  : 预热未完成，实际使用固定阈值 {detector.diff_threshold}")
        else:
            log.info(f"  DiffThresh  : 固定 {diff_threshold}")
        log.info("=" * 68 + "\n")

        status = (f"检测完成 | 处理 {processed} 帧 | 耗时 {_total_elapsed:.0f}s\n"
                  f"进球: {len(detector.goals)} 个 | "
                  f"YOLO确认: {d['yolo_confirmed']}/{total_yolo} ({confirm_rate:.0f}%)")
        if _calib_from_cp:
            status += "\nℹ 篮筐标定取自未完成的断点（本次未重新画框）"
        if _hoop_segments:
            status += (f"\nℹ 检测到镜头移动，已自动重设篮筐位置 "
                       f"{len(_hoop_segments)} 次")
        if _missing_previews > 0:
            status += f"\n⚠ {_missing_previews} 个进球的预览片段生成失败（集锦将缺少这些球）"
        if _partial_decode:
            status += (f"\n⚠ 解码不完整：帧号只推进到 {_resume_frame}/{end}"
                       f"（疑似视频截断或帧数头虚高），后半段结果缺失；"
                       f"断点已保留，可点「继续识别」补齐")
        if detector.auto_threshold and detector._auto_threshold_value is not None:
            status += f"\n自适应阈值: {detector._auto_threshold_value} (P95+8)"
        # ===== 准备历史记录写入数据 =====
        # auto_threshold 传入值 = 用户UI开关的意图；即使固定阈值模式（UI关闭）但预热算出了值，也一并保存便于诊断
        _diff_for_history = (
            'auto' if auto_threshold else
            (detector._auto_threshold_value if (detector._auto_threshold_value is not None) else diff_threshold)
        )
        # auto_threshold_value 的最终值：
        #   只要用户 UI 开了自动阈值且预热成功（_warmup_info is not None），
        #   就直接用 _effective_diff_threshold（预热算出的最终 int 阈值），
        #   不再依赖 detector 内部属性（主循环 feed 可能覆盖 _auto_threshold_value）。
        if auto_threshold and _warmup_info is not None:
            _auto_thr_for_history = int(_effective_diff_threshold)
        else:
            _auto_thr_for_history = detector._auto_threshold_value
        _warmup_p95_for_history = (
            detector._warmup_p95_median
            if (detector._warmup_p95_median is not None)
            else (_warmup_info.get("warmup_p95_median") if _warmup_info else None)
        )
        _warmup_count_for_history = (
            detector._warmup_sample_count
            if (detector._warmup_sample_count and detector._warmup_sample_count > 0)
            else (_warmup_info.get("warmup_sample_count") if _warmup_info else 0)
        )
        _batch_idx = None
        _batch_total = None
        if state.batch_files and state.batch_current_video in state.batch_files:
            _batch_total = len(state.batch_files)
            try:
                _batch_idx = state.batch_files.index(state.batch_current_video) + 1
            except ValueError:
                _batch_idx = None
        _start_abs = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))
        _end_abs = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(_t2))
        # YOLO 跳过统计（即使未开条件跳过也保存，便于对比）
        _yolo_total_sched = _stat_yolo_called + _stat_yolo_skipped
        _yolo_skip_rate_pct = _stat_yolo_skipped / max(_yolo_total_sched, 1) * 100
        # YOLO 确认/否决统计
        _total_yolo_path = d['yolo_confirmed'] + d['yolo_rejected']
        _confirm_rate_pct = d['yolo_confirmed'] / max(_total_yolo_path, 1) * 100
        # 速度 vs 实时倍数（全程口径：视频时长与检测耗时都含断点前部分）
        _speed_vs_realtime = video_dur_min / max(_detect_total / 60.0, 0.001)

        _saved_record = state.add_history(video_path, hoop, detector.goals,
                          baseline_idx=baseline_idx,
                          ball_conf=ball_conf,
                          min_gap_sec=min_gap_sec,
                          diff_threshold=_diff_for_history,
                          auto_threshold=auto_threshold,
                          yolo_step=yolo_step,
                          skip_yolo_no_motion=skip_yolo_no_motion,
                          min_circularity=min_circularity,
                          min_in_hoop_frames=min_in_hoop_frames,
                          min_blob_area=min_blob_area,
                          search_margin=search_margin,
                          elapsed_sec=_total_elapsed,
                          batch_idx=_batch_idx,
                          batch_total=_batch_total,
                          detect_start_time=_start_abs,
                          detect_end_time=_end_abs,
                          # ===== 视频元信息 =====
                          video_fps=fps,
                          video_width=video_width,
                          video_height=video_height,
                          video_total_frames=total,
                          video_duration_sec=video_dur_min * 60.0,
                          # ===== 处理速度指标（全程口径，断点续跑与从头跑可比）=====
                          processed_frames=_done_before + processed,
                          proc_fps=_proc_fps,
                          speed_vs_realtime=_speed_vs_realtime,
                          # ===== YOLO 跳过统计 =====
                          yolo_called=_stat_yolo_called,
                          yolo_cond_skipped=_stat_yolo_skipped,
                          yolo_skip_rate_pct=_yolo_skip_rate_pct,
                          # ===== YOLO 确认/否决 =====
                          yolo_confirmed=d['yolo_confirmed'],
                          yolo_rejected=d['yolo_rejected'],
                          yolo_confirm_rate_pct=_confirm_rate_pct,
                          # ===== 进球路径细分 =====
                          cross_above=d['cross_above'],
                          cross_below=d['cross_below'],
                          in_hoop=d['in_hoop'],
                          reject_cooldown=d['reject_cooldown'],
                          # ===== 自适应阈值详情 =====
                          auto_threshold_value=_auto_thr_for_history,
                          warmup_p95_median=_warmup_p95_for_history,
                          warmup_sample_count=_warmup_count_for_history,
                          # ===== AI 复核当次分带留档 =====
                          # 复核已解耦：若本次排队了后台复核，此刻还没有分数，
                          # 由 run_verify 结束时补写（state.update_history_verify）。
                          verify_snapshot=_build_verify_snapshot(state.last_goal_clips),
                          # ===== 耗时构成（P1-6）=====
                          timing_prepare_sec=_sess["timing"].get("prepare_sec", 0.0),
                          timing_detect_sec=_sess["timing"].get("detect_sec", 0.0),
                          timing_slice_sec=_sess["timing"].get("slice_sec", 0.0),
                          timing_verify_sec=0.0,
                          timing_persist_sec=0.0)
        # 历史已落盘 → 现在才安全删断点（顺序反了会在 add_history 失败时丢掉唯一的
        # 恢复手段；N1 的 _partial_decode 例外仍优先）
        if _saved_record is not None and not _partial_decode:
            state.delete_checkpoint(video_path)
        # ===== AI 自动 √ 落盘 =====
        # 必须放在 add_history 之后：add_history 只保留磁盘上已有人工标签、
        # 从不读 clips 上的 mark，先写会被随后的整条记录覆盖掉。
        # write_manual=False：本次 clips 是新生成的、不带人工标记，只能写 auto_*；
        # 人工标签归 add_history 的重映射（否则空列表会被当成"清空"抹掉上一轮的 √/×）。
        if any(c.get("mark_source") == "auto" for c in state.last_goal_clips):
            _k, _r = _sync_marks(video_path, state.last_goal_clips, write_manual=False)
            log.info(f"[VERIFY] 自动 √ 已同步（√ {_k} · × {_r} / "
                     f"{len(state.last_goal_clips)} 个片段）")
        # ===== 检测期间点过的人工标注补写（P1 边跑边审）=====
        # 必须放在 add_history 之后（此前没有历史记录可写），且只覆盖暂存过的 ts
        _n_live = _flush_pending_labels(video_path)
        # 检测期间手动补录的进球：同样在 add_history 之后写入 manual_goals / kept
        _n_manual = _flush_pending_manual_goals(video_path)
        if (_n_live or _n_manual) and any(c.get("mark") for c in state.last_goal_clips):
            # 有 √/× 时 kept 索引要重算（导出集锦只取 √），否则收尾阶段被 clear
            # 过的 kept_goal_indices 会让集锦少球
            _refresh_kept_indices()
        # ===== 落盘阶段耗时 + 场次状态（P1-6）=====
        _t_persist = time.time()
        _sess["timing"]["persist_sec"] = round(_t_persist - _t2, 1)
        _sess["status"] = "done"
        _sess["finished_at"] = time.strftime("%H:%M:%S")
        if _saved_record is not None:
            try:
                state.update_history_fields(
                    video_path, timing_persist_sec=_sess["timing"]["persist_sec"])
            except Exception:
                pass
        # ===== 后台 AI 复核（P1-5）=====
        # 放在历史/断点/自动标记都处理完之后：复核要写快照、要更新自动 √，
        # 必须保证记录已存在，且此刻检测结果已对用户可见（可立即人工审核）。
        if _verify_pending:
            schedule_verify(video_path)
        if _saved_record is None:
            # 磁盘/权限问题导致未落盘：显式告知（旧实现静默，用户下次启动才发现历史缺失）
            status += "\n⚠ 历史记录写入失败（磁盘/权限问题），本次结果未持久化"
        return status, True
    except Exception as e:
        import traceback
        # 异常路径清理旧结果：同一视频重跑失败时，UI 卡片不应残留上一次成功的
        # 进球/片段，避免用户把旧结果误当本次结果（与 YOLO 熔断路径对齐）
        state.last_goal_clips.clear()
        state.kept_goal_indices.clear()
        state.last_goals.clear()
        # ===== 断点续识别：异常时尽量保存 checkpoint（若已进入主循环）=====
        # processed 提前初始化为 0：异常发生在主循环前（模型加载/构建检测器）
        # 时 processed == 0，不保存无进度的空断点；_resume_frame 同理已初始化，
        # 此处不会再因 fidx 未定义抛 NameError（旧实现的 'fidx' in dir() 防了一半）
        try:
            # 异常路径保存 checkpoint 同样要求有剩余帧（_resume_frame < end）：
            # 与取消路径同一口径，避免存"已处理到末尾"的假断点导致续跑 0 帧空跑（B7）
            if 'detector' in dir() and processed > 0 and _resume_frame < end:
                state.save_checkpoint(
                    video_path, _cp_params, _resume_frame,
                    detector.get_state(),
                    extra={"processed": processed,
                           "elapsed": _prev_elapsed + (time.time() - t0)})
        except Exception:
            pass
        try:
            _sess["status"] = "failed"
            _sess["verify_state"] = "idle"
        except Exception:
            pass
        return f"❌ 检测失败: {e}\n{traceback.format_exc()}", False
    finally:
        try:
            state.unregister_shutdown_flusher(_shutdown_flush)
        except Exception:
            pass
        # 锁归任务本体：无论成功/失败/取消，线程真正结束时才释放。
        # UI 侧不再 release（页面刷新后本线程照常跑到结束、期间一直持锁，
        # UI 侧无从判断它何时结束）
        _release_lock()


# ============ AI 复核（独立后台任务，P1-5）============

def run_verify(video_path=None, progress_callback=None, task_token=0,
               only_missing=False, only_ts=None, force=False):
    """对本场次已生成的片段跑四臂 AI 复核（可排队 / 可取消的独立任务）。

    与检测解耦：检测流程只登记"待复核"并立即收尾落盘，本函数在检测锁释放后
    由后台线程调用。复核只加 clip["auto"] / 分数（不删候选），完成后补写
    历史里的 verify_snapshot 与自动 √ 标签，并记入本场耗时构成。

    only_missing: 只给还没有 score 的片段补分数（审核台「补跑 AI」按钮用）。
    历史记录若是「直接加载」跳过了补跑，之后想补时不必重算已打过分数的片段。
    only_ts: 只复核指定时间码的那一个片段（审核台「补本球」按钮用），
    用于单条片段没分/分数可疑时定点重跑，不动其它片段。
    """
    own = task_token
    if not own:
        own = state.try_acquire_task("verify")
        if not own:
            return "⏳ 已有任务在运行，复核未启动", False
    try:
        video_path = video_path or state.video_state["path"]
        if not video_path:
            return "❌ 未加载视频", False
        sess = state.session_for(video_path)
        clips = sess.get("clips") or []
        if not clips:
            sess["verify_state"] = "idle"
            sess["verify_msg"] = "本场没有可复核片段"
            return "本场没有可复核片段", False
        if not goal_verifier.is_enabled() and not force:
            sess["verify_state"] = "idle"
            sess["verify_msg"] = "AI 识别已关闭"
            return "AI 识别已关闭（跳过复核）", False
        # 补跑只针对没打过分的片段；已打分的保持原分数，避免重复烧 GPU
        if only_ts is not None:
            targets = [c for c in clips
                       if abs(float(c.get("ts") or 0) - float(only_ts)) < 1e-3]
            if not targets:
                sess["verify_state"] = "idle"
                sess["verify_msg"] = "该片段已不在本场次里"
                return "该片段已不在本场次里", False
        else:
            targets = [c for c in clips if "score" not in c] if only_missing else clips
        if not targets:
            sess["verify_state"] = "idle"
            sess["verify_msg"] = "所有片段都已有 AI 分数"
            return "本场片段都已有 AI 分数，无需补跑", True
        state.verify_cancel_event.clear()
        sess["verify_state"] = "running"
        sess["verify_msg"] = "复核中..."
        hoop = sess.get("hoop") or state.calib["hoop"]

        def _prog(frac, stage):
            msg = f"AI 复核 {stage}"
            sess["verify_msg"] = msg
            if progress_callback:
                try:
                    progress_callback(
                        85 + 14 * min(max(frac, 0.0), 1.0), msg)
                except Exception:
                    pass

        _t = time.time()
        n_auto = goal_verifier.mark_auto(
            targets, video_path, hoop, progress=_prog,
            cancel_check=state.verify_cancel_event.is_set, force=force)
        _sec = round(time.time() - _t, 1)
        if len(targets) < len(clips):
            # 只补部分片段时，校准平移必须按整场分布重算（拿 1 个片段算 p95
            # 会把平移量拉飞，导致这一球的分带明显偏乐观/偏悲观）
            n_auto = goal_verifier.refresh_auto(clips)
        sess["timing"]["verify_sec"] = _sec
        if state.verify_cancel_event.is_set():
            sess["verify_state"] = "cancelled"
            sess["verify_msg"] = "已取消"
            log.info(f"[VERIFY] 已取消（耗时 {_sec:.0f}s）")
            return "已取消 AI 复核", False
        sess["verify_state"] = "done"
        # 用分带分布报结果：mark_auto 的返回值只算「本轮新增自动 √」，已有人工
        # 标记的片段按人工优先被跳过、不计入，单报这个数会被读成"模型一个都没
        # 通过"（实测踩过：历史里片段大多带人工标记时恒显示「自动通过 0/41」，
        # 而实际高带有十几个）
        _n_hi = sum(1 for c in clips if c.get("auto"))
        _n_lo = sum(1 for c in clips if c.get("auto_reject"))
        _n_mid = len(clips) - _n_hi - _n_lo
        sess["verify_msg"] = (f"复核完成 · 高 {_n_hi} / 中 {_n_mid} / 低 {_n_lo}"
                              f"（自动 √ {n_auto}，{_sec:.0f}s）")
        # 分数必须回写片段缓存：否则重启/重新加载历史后只剩 ts/path/idx，
        # 卡片与审核台上的 AI 分数整批消失（看起来像「复核白跑了」），
        # history_missing_scores 也会误判为全部缺分数
        try:
            state.put_clip_cache(
                state.clip_cache_key(video_path, [float(c.get("ts") or 0) for c in clips]),
                clips)
        except Exception as e:
            log.warning(f"[VERIFY] 复核分数写片段缓存失败: {e}")
        # 快照与自动 √ 必须在记录存在后补写（检测已先落盘）
        try:
            state.update_history_verify(video_path, _build_verify_snapshot(clips))
            state.update_history_fields(video_path, timing_verify_sec=_sec)
        except Exception as e:
            log.warning(f"[VERIFY] 复核结果补写历史失败: {e}")
        if any(c.get("mark_source") == "auto" for c in clips):
            try:
                _k, _r = _sync_marks(video_path, clips, write_manual=False)
                log.info(f"[VERIFY] 自动 √ 已同步（√ {_k} · × {_r} / {len(clips)}）")
            except Exception as e:
                log.warning(f"[VERIFY] 自动 √ 同步失败: {e}")
        log.info(f"[VERIFY] {_describe_bands(clips, n_auto)}"
                 f"（阈值 {goal_verifier.auto_threshold():.3f}，耗时 {_sec:.0f}s）")
        return sess["verify_msg"], True
    except Exception as e:
        try:
            state.session_for(video_path)["verify_state"] = "failed"
            state.session_for(video_path)["verify_msg"] = f"复核失败: {e}"
        except Exception:
            pass
        return f"❌ AI 复核失败: {e}", False
    finally:
        state.clear_live("verify")
        # 收尾必须清掉取消标记：否则「取消过一次」会让后续所有排队复核
        # （schedule_verify 在拿锁前就会检查）直接判成已取消
        state.verify_cancel_event.clear()
        if own:
            state.release_task(own)


def schedule_verify(video_path):
    """把复核排进后台线程：等其它任务锁释放后独立执行。"""
    def _worker():
        sess = state.session_for(video_path)
        tok = 0
        # 新请求意味着上一次的取消标记已过期：run_verify 只在真正开跑后才 clear，
        # 若上次是排队期被取消（或取消后 worker 提前 return），标记会一直留着，
        # 这里每一次新复核都会在拿到锁之前就被判「已取消」→ 点了补跑毫无反应。
        state.verify_cancel_event.clear()
        # 排队等锁：批量检测会整批持锁数十分钟，复核如实排队即可（P1-5 允许排队），
        # 期间可随时取消（verify_cancel_event 与检测取消互不影响）
        while not tok:
            if state.verify_cancel_event.is_set():
                sess["verify_state"] = "cancelled"
                sess["verify_msg"] = "已取消"
                state.clear_live("verify")
                state.verify_cancel_event.clear()  # 排队期取消：别把标记漏给下一次复核
                return
            tok = state.try_acquire_task("verify")
            if not tok:
                sess["verify_state"] = "queued"
                sess["verify_msg"] = "排队等待其它任务结束..."
                state.set_live("verify", 0, "AI 复核排队中...")
                time.sleep(0.5)

        def _prog(pct, msg):
            state.set_live("verify", pct, msg)

        run_verify(video_path, progress_callback=_prog, task_token=tok)

    threading.Thread(target=_worker, name="ai-verify", daemon=True).start()


def clip_action(action, idx, video_path=None, person=None, points=None,
                clips_override=None, history_path=None):
    """处理卡片按钮操作。

    video_path=None: 单视频模式，操作全局 last_goal_clips（原逻辑不变）。
    video_path 非空: 流水线快照模式，操作 batch_results[video_path] 内的数据，
                     不触碰全局 state（后台批量检测运行中也可安全调用）。
    person: set_person 动作的人物名（"" = 清除分类）。
    points: set_points 动作的得分（1/2/3；0/None = 清除）。设分即视为进球（√），
            与"球队/个人得分只统计 √ 片段"的口径一致。
    """
    # 边跑边审：单视频检测与批量检测运行中，历史尚未落盘时先暂存标注，
    # 由 run_detect 收尾 _flush_pending_labels 补写（批量两字共用同一暂存通道）。
    _live_task = state.current_task() in ("detect", "batch")
    # ===== 选择数据源：快照模式 or 全局模式 =====
    if clips_override is not None:
        clips = clips_override
        kept = set(i for i, c in enumerate(clips) if c.get("mark") == "keep")
    elif video_path is not None:
        snap = state.batch_results.get(video_path)
        if not snap:
            return None, ""
        clips = snap["clips"]
        kept = snap["kept"]
    else:
        clips = state.last_goal_clips
        kept = state.kept_goal_indices

    if idx < 0 or idx >= len(clips):
        return None, ""
    if action == "preview":
        clip = clips[idx]
        _note = ""
        # **点「预览」= 人工复核这个片段**：AI 已判的片段，看过之后没改 → 记为人工
        # 确认（改了的话走 √/× 分支，本来也就是人工来源）。用户不必为了"记一笔"
        # 多点一次，也不用重复点两下。仅在「AI 识别」开着时生效——那时卡片上才看得到
        # AI 标记，预览才算"看了 AI 的判断"；关掉开关时标记不参与呈现，不该被顺带确认
        if goal_verifier.is_enabled() and clip.get("mark") in ("keep", "reject") \
                and clip.get("mark_source") == "auto":
            clip["mark_source"] = "manual"
            _saved = _persist_marks(history_path or video_path or state.video_state["path"], clips)
            _sym = "√" if clip["mark"] == "keep" else "×"
            _note = f" | 已记为人工复核（{_sym}）"
            if not _saved:
                _note += "（⚠ 复核标签未能写入历史）"
        return clip["path"], f"▶ 正在预览第 {idx+1} 个片段{_note}"
    elif action == "export":
        return clips[idx]["path"], f"已导出: {clips[idx]['path']}"
    elif action == "set_person":
        # 人物分类：clip["person"] = 名字（""=清除）；持久化到历史 labels.persons
        clip = clips[idx]
        ts = clip["ts"]
        name = (str(person) or "").strip()
        clip["person"] = name or None
        # M9：落盘结果必须反馈给用户——内存已改、磁盘没写时若仍报"成功"，
        # 用户以为分类存下了，重启后才发现丢了（且忽略返回值时连日志都没有）
        try:
            if _live_task:
                _points_p, _persons_p = None, {ts: name}
            else:
                _points_p, _persons_p = _full_label_maps(clips)
            _ok_person = state.update_history_labels(
                history_path or video_path or state.video_state["path"],
                kept_ts_list=None, deleted_ts_list=None,
                person_map=_persons_p, points_map=_points_p,
            )
        except Exception as e:
            _ok_person = False
            log.warning(f"[PERSON] 人物分类落盘异常: {e}")
        if _live_task:
            # 检测途中历史记录还没落盘（收尾才 add_history）：先暂存，
            # 收尾 _flush_pending_labels 补写（P1 边跑边审，批量同样适用）。
            # 即使 _persist 命中上一轮旧历史也暂存，确保收尾的新记录不丢标注。
            state.queue_pending_label(
                history_path or video_path or state.video_state["path"],
                ts, person=name)
        # 跨视频复用：登记进全局人物名单（最近使用在前；空名不登记）
        if name:
            try:
                state.add_person(name)
            except Exception:
                pass
        # 已分类片段的 √ 标记语义不受影响，kept 集合无需变更
        shown = name if name else "已清除分类"
        msg = f"第 {idx+1} 个片段（{ts:.1f}s）→ {shown}"
        if not _ok_person:
            msg += ("（检测中，收尾自动写入历史）" if _live_task
                    else "（⚠ 未能写入历史，重启后会丢失）")
        return None, msg
    elif action == "set_points":
        # 得分：1/2/3 分；0/None = 清除。设了分就视为进球（√），
        # 免得用户还要再点一次 ✓（得分本身已经表达了"进了"）
        clip = clips[idx]
        ts = clip["ts"]
        try:
            pts = int(points or 0)
        except (TypeError, ValueError):
            pts = 0
        if pts < 0 or pts > 3:
            pts = 0
        clip["points"] = pts or None
        if pts:
            clip["mark"] = "keep"
            clip["mark_source"] = "manual"
        kept.clear()
        kept.update(i for i, c in enumerate(clips) if c.get("mark") == "keep")
        if _live_task:
            _points_p, _persons_p = {ts: pts}, None
        else:
            _points_p, _persons_p = _full_label_maps(clips)
        _saved = _persist_marks(history_path or video_path or state.video_state["path"],
                                clips, points_map=_points_p,
                                person_map=_persons_p)
        if _live_task:
            # 检测途中历史未落盘：暂存得分（含顺带的 √），收尾补写
            state.queue_pending_label(
                history_path or video_path or state.video_state["path"],
                ts, mark=clip.get("mark"), points=pts)
        shown = f'{pts} 分' if pts else '已清除得分'
        msg = f'第 {idx+1} 个片段（{ts:.1f}s）→ {shown}'
        if not _saved:
            msg += ('（检测中，收尾自动写入历史）' if _live_task
                    else '（⚠ 未能写入历史，重启后会丢失）')
        return None, msg
    elif action in ("mark_keep", "mark_reject"):
        # √/× 仅做标记，不删除片段（列表保持完整，导出集锦只取 √）
        target = "keep" if action == "mark_keep" else "reject"
        clip = clips[idx]
        # toggle：再次点击同标记 = 取消。基准必须是**用户屏幕上看到的**标记，不能直接用
        # clip["mark"] 原值：AI 识别关闭时 auto 标记不参与呈现（按钮是灰的 = 看起来没标），
        # 照原值 toggle 会把那个看不见的 auto 标记取消掉 → 屏幕毫无变化，用户以为没点上，
        # 要连点两下才有反应（实测某场 88 个片段里 49 个带 auto 的 ×，即 56% 的卡片中招）。
        # 口径与 demo_nicegui._eff_mark 一致：AI 关闭时 auto 标记视为"未判定"。
        _cur = clip.get("mark")
        if not goal_verifier.is_enabled() and clip.get("mark_source") == "auto":
            _cur = None
        clip["mark"] = None if _cur == target else target
        clip["mark_source"] = "manual" if clip["mark"] else None
        ts = clip["ts"]
        # kept 集合 = √ 标记的索引（导出集锦/历史标签都以 mark 为准）
        kept.clear()
        kept.update(i for i, c in enumerate(clips) if c.get("mark") == "keep")
        # 标签飞轮：按来源分流落盘（与 _sync_marks 同一个出口，见 _persist_marks）
        if _live_task:
            _points_p, _persons_p = None, None
        else:
            _points_p, _persons_p = _full_label_maps(clips)
        _saved = _persist_marks(history_path or video_path or state.video_state["path"],
                                clips, points_map=_points_p,
                                person_map=_persons_p)
        if _live_task:
            # 检测途中历史未落盘（收尾才 add_history）：暂存这次点击，收尾补写。
            # 暂存的是"点击后的值"，连点取消（mark=None）也照样记，收尾才能把
            # 范围里的旧值清掉（manual_scope 内以暂存值为准）
            state.queue_pending_label(
                history_path or video_path or state.video_state["path"],
                ts, mark=clip.get("mark"))
        sym = {"keep": "√ 确认", "reject": "× 误报"}.get(clip["mark"], "已取消标记")
        # 提示里的计数含模型判定（人工只需知道"这一场现在有多少 √ / ×"）
        n_keep = sum(1 for c in clips if c.get("mark") == "keep")
        n_reject = sum(1 for c in clips if c.get("mark") == "reject")
        msg = (f"第 {idx+1} 个片段（{ts:.1f}s）{sym} | "
               f"√ {n_keep} · × {n_reject} · 待标 {len(clips) - n_keep - n_reject}")
        if not _saved:
            msg += (' | 检测中，收尾自动写入历史' if _live_task
                    else " | ⚠ 标签未能写入历史，重启后会丢失")
        return None, msg
    return None, ""


def export_single_clip_hq(idx, video_path=None, pre_roll=5, post_roll=5,
                          task_token=0):
    """按集锦规格现场导出单个进球片段（高质量 hq + 前后时长可调）。

    检测完成后每球会生成一个 ±3s 的轻量预览片段（cq26 低码率、边界固定），
    用于卡片内快速浏览；旧实现卡片「导出」直接把这个预览文件原样下载——
    导出物与集锦成品规格不一致（时长短、码率低）。

    本函数改为现场用与 generate_highlights 相同的参数（cut_clips 内部固定
    hq: NVENC cq20 / libx264 crf18）按 (ts-pre_roll, ts+post_roll) 重切该球，
    产出与集锦同规格的单球视频再交由 UI 下载。

    idx: 片段索引（卡片第几个球）
    video_path: 快照模式传批量视频路径；None=单视频模式用全局状态
    pre_roll / post_roll: 进球前后时长（秒），UI 集锦滑块当前值
    task_token: 非零时由调用方持有任务锁，异常/完成在 finally 释放（锁归任务本体）
    返回: (输出文件路径或 None, 状态文本)
    """
    try:
        # ===== 数据源定位（与 clip_action 同一规则）=====
        if video_path is not None:
            snap = state.batch_results.get(video_path)
            if not snap:
                return None, "❌ 该视频没有检测结果"
            clips = snap["clips"]
            src = video_path
        else:
            if state.video_state["path"] is None:
                return None, "❌ 请先加载视频并检测进球"
            clips = state.last_goal_clips
            src = state.video_state["path"]
        if idx < 0 or idx >= len(clips):
            return None, "❌ 片段索引无效"
        ts = float(clips[idx]["ts"])
        if not os.path.exists(src):
            return None, f"❌ 源视频不存在: {src}"

        # 输出到 demo_output，命名带进球时刻避免覆盖：{源名}-{ts}-单球.mp4
        _vname = os.path.splitext(os.path.basename(src))[0]
        out_path = os.path.join(state.DEMO_OUTPUT_DIR,
                                f"{_vname}-goal-{ts:.1f}s.mp4")
        from cutter.ffmpeg_cutter import cut_clips
        path = cut_clips(src, [ts], pre_roll=int(pre_roll),
                         post_roll=int(post_roll), min_gap=0,
                         output_path=out_path)
        if path and os.path.exists(path):
            return path, (f"已按集锦规格导出（{ts:.1f}s ±{pre_roll:.0f}/{post_roll:.0f}s，高质量）\n"
                          f"输出: {path}")
        return None, "❌ 单球导出失败（见日志）"
    except Exception as e:
        import traceback
        return None, f"❌ 单球导出异常: {e}\n{traceback.format_exc()}"
    finally:
        if task_token:
            state.release_task(task_token)


# 人物筛选哨兵值：仅导出"已分类"（任意人物）的片段，不含未分类片段。
# 用双下划线包裹降低与真实人名撞车的概率；UI 下拉以 detection.PERSON_FILTER_CLASSIFIED 为键。
PERSON_FILTER_CLASSIFIED = "__classified__"


def _export_goals(clips, all_goals, person=None):
    """导出集锦的进球时间戳筛选：

    person 非空 → 只导出该人物的片段；person 为 PERSON_FILTER_CLASSIFIED
                  哨兵 → 只导出任意已分类的片段（不含未分类）。筛选后再叠加
                  √/× 标记规则；
    有 √ 标记 → 只导出 √ 的；
    无 √ 但有 × → 导出未标记的（× 排除在外）；
    完全没标记 → 导出全部（老行为兼容）。
    """
    pool = clips
    if person == PERSON_FILTER_CLASSIFIED:
        pool = [c for c in clips if c.get("person")]
        if not pool:
            return []
    elif person:
        pool = [c for c in clips if c.get("person") == person]
        if not pool:
            return []
    keep_ts = [float(c["ts"]) for c in pool if c.get("mark") == "keep"]
    if keep_ts:
        return sorted(keep_ts)
    if any(c.get("mark") == "reject" for c in pool):
        return sorted(float(c["ts"]) for c in pool if c.get("mark") != "reject")
    if person:
        # 人物/已分类筛选下无任何标记 → 只导筛选池内的
        return sorted(float(c["ts"]) for c in pool)
    return [float(t) for t in all_goals]


def _filter_desc(person_filter):
    """导出筛选的状态栏描述：「小明」/「已分类」/ ''（全部）。"""
    if not person_filter:
        return ""
    if person_filter == PERSON_FILTER_CLASSIFIED:
        return "「已分类」"
    return f"「{person_filter}」"


def _person_highlights_path(src_video, person):
    """按人物导出的输出路径：{视频名}-{人物}-highlights.mp4。

    person 为 PERSON_FILTER_CLASSIFIED 哨兵 → {视频名}-已分类-highlights.mp4
    （与默认全部导出、各人物导出互不覆盖）。
    人名做文件名安全化：Windows 非法字符剔除 + 截断 30 字符（防超长人名
    撑爆路径限制）+ 全非法时回落 "person"。
    不带人物名的话，多个人物的个人集锦会互相覆盖同一个 {视频名}-highlights.mp4。
    """
    _vname = os.path.splitext(os.path.basename(src_video))[0]
    if person == PERSON_FILTER_CLASSIFIED:
        _safe = "已分类"
    else:
        _safe = "".join(c for c in person if c not in '\\/:*?"<>|').strip()[:30]
        _safe = _safe or "person"
    return os.path.join(state.CACHE_ROOT, "demo_output",
                        f"{_vname}-{_safe}-highlights.mp4")


def generate_highlights(pre_roll, post_roll, min_gap, progress_callback=None,
                        video_path=None, task_token=0, person_filter=None):
    """生成集锦视频。

    video_path=None: 单视频模式，用全局 video_state + last_goals（原逻辑不变）。
    video_path 非空: 流水线快照模式，用 batch_results[video_path] 的 goals 生成，
                     批量检测运行中也可调用（NVENC 硬编与 CUDA 推理是 GPU 独立单元，可并行）。
                     - hl_busy 小锁由本函数持有并在 finally 释放（生命周期归任务本体：
                       页面刷新后旧线程照常跑到结束，UI 侧提前重置会让新页面
                       对同一视频再次启动集锦，两线程写同一输出文件）
                     - 取消走独立的 hl_cancel_event：批量检测的「取消」不应连带杀死集锦
    task_token: 非零时全局任务锁由本函数持有并在 finally 释放（锁归任务本体）。
    person_filter: 非空 → 只导出该人物分类的片段（按人物导出集锦）。
    """
    _pipeline = video_path is not None
    try:
        if _pipeline:
            if state.hl_busy["on"]:
                return None, "❌ 该视频的集锦正在生成中，请稍候"
            state.hl_busy["on"] = True
        if video_path is not None:
            snap = state.batch_results.get(video_path)
            if not snap:
                return None, "❌ 该视频没有检测结果"
            clips = snap["clips"]
            goals = _export_goals(clips, list(snap["goals"]), person_filter)
            src = video_path
        else:
            if state.video_state["path"] is None:
                return None, "❌ 请先加载视频并检测进球"
            goals = _export_goals(state.last_goal_clips, list(state.last_goals), person_filter)
            src = state.video_state["path"]
        if not goals:
            return None, f"❌ {_filter_desc(person_filter)}没有可导出的进球片段"
        # 按人物导出：文件名带人物名，多个人物集锦互不覆盖
        _out_path = _person_highlights_path(src, person_filter) if person_filter else None
        # 流水线模式取消走独立事件：批量「取消」不连带杀死集锦
        _cancel = state.hl_cancel_event.is_set if _pipeline else state.cancel_event.is_set
        # 实际剪切段数：相邻过近的进球按 min_gap 合并成一段（与 cut_clips 同算法），
        # 界面/进度与结果消息统一展示"N 球 → M 段"，避免误以为漏切
        _seg_n = len(merge_segments(src, goals,
                                    pre_roll=int(pre_roll), post_roll=int(post_roll),
                                    min_gap=int(min_gap)))
        _stats = {}
        out_path = cut_clips(src, goals,
                             pre_roll=int(pre_roll), post_roll=int(post_roll),
                             min_gap=int(min_gap),
                             progress_callback=progress_callback,
                             cancel_check=_cancel,
                             output_path=_out_path,
                             stats=_stats)
        if out_path and os.path.exists(out_path):
            _merged = len(goals) - _seg_n
            # 实际入片段数：个别段切片失败会被跳过（cut_clips 的 failed_segments），
            # 消息必须反映真实段数而非 merge_segments 的期望段数，否则用户以为
            # 全部入片（N10）。无失败时文案与旧实现逐字一致。
            _failed = int(_stats.get("failed") or 0)
            _written = int(_stats.get("written", _seg_n))
            _detail = f"（{len(goals)} 个进球 → {_seg_n} 段"
            if _merged > 0:
                _detail += f"，{_merged} 处相邻已合并"
            if _failed > 0:
                _detail += f"，实际写入 {_written} 段、跳过 {_failed} 段失败"
            _detail += "）"
            return out_path, (f"集锦已生成{_filter_desc(person_filter)}{_detail}\n输出: {out_path}")
        if _cancel():
            return None, "已取消集锦生成"
        return None, "❌ 集锦生成失败"
    except Exception as e:
        import traceback
        return None, f"❌ 剪辑失败: {e}\n{traceback.format_exc()}"
    finally:
        if _pipeline:
            state.hl_busy["on"] = False
        if task_token:
            state.release_task(task_token)


def _clips_from_record(r):
    """从历史记录轻量重建 (ts, mark, person) 片段视图（不生成预览）。

    整场导出只需要进球时间戳 + 标记 + 人物分类，不需要预览片段文件；
    直接从记录的 goals + labels 重建，避免逐视频跑 ffmpeg。

    正负样本都取**人工 ∪ 模型**，但优先级与单视频路径（_on_load_history_impl）
    必须一致：**人工 × > 人工 √ > 模型 √ > 模型 ×**。旧实现直接用 label_sets
    的并集且 √ 先判，于是同一 ts 既在人工 deleted 又在模型 auto_kept 时，
    单视频显示 ×（不导）、整场却按 √ 导出——用户已判误报的球被整场集锦照导。
    """
    labels = r.get("labels") or {}

    def _ts_set(key):
        return {round(float(t), 3) for t in (labels.get(key) or [])}

    m_keep, m_rej = _ts_set("kept"), _ts_set("deleted")
    a_keep, a_rej = _ts_set("auto_kept"), _ts_set("auto_rejected")
    persons = {}
    for k, v in (labels.get("persons") or {}).items():
        try:
            persons[float(k)] = v
        except (TypeError, ValueError):
            continue
    clips = []
    manual_set = {round(float(t), 3) for t in (r.get("manual_goals") or [])}
    # 进球集合走 state.record_goals：检测到的 ∪ 手动插入的（整场导出靠这里才看得到手动补的球）
    for t in state.record_goals(r):
        # 标签键（kept/deleted/persons）统一存 round(ts,3)，goals 是全精度：
        # 与 _on_load_history_impl 相同的舍入匹配，否则 31.2789 对不上 31.279
        ts = round(float(t), 3)
        if ts in m_rej:
            mark = "reject"
        elif ts in m_keep:
            mark = "keep"
        elif ts in a_keep:
            mark = "keep"
        elif ts in a_rej:
            mark = "reject"
        elif ts in manual_set:
            mark = "keep"          # 手动插入的球默认按 √ 导出（标签缺失时的兜底）
        else:
            mark = None
        clip = {"ts": ts, "mark": mark, "person": persons.get(ts)}
        if ts in manual_set:
            clip["source"] = "manual"
        clips.append(clip)
    return clips


def _game_highlights_path(videos, person):
    """整场（多视频合并）集锦输出路径：{文件夹名}-[人物]-highlights.mp4。

    文件夹名取全部视频的公共父目录名（如 2026.09.04）；
    无公共目录（跨盘符等）回落首视频名 + "-game"。
    人物名安全化规则与单视频导出一致。
    """
    folder = ""
    try:
        dirs = {os.path.dirname(os.path.abspath(v)) for v in videos}
        if len(dirs) == 1:
            folder = os.path.basename(dirs.pop())
    except Exception:
        folder = ""
    if not folder:
        folder = os.path.splitext(os.path.basename(videos[0]))[0] + "-game"
    _safe_folder = "".join(c for c in folder if c not in '\\/:*?"<>|').strip()[:40]
    _safe_folder = _safe_folder or "game"
    if person == PERSON_FILTER_CLASSIFIED:
        _safe = "已分类"
    elif person:
        _safe = "".join(c for c in person if c not in '\\/:*?"<>|').strip()[:30]
        _safe = _safe or "person"
    else:
        _safe = ""
    suffix = f"-{_safe}-highlights.mp4" if _safe else "-highlights.mp4"
    return os.path.join(state.CACHE_ROOT, "demo_output", f"{_safe_folder}{suffix}")


def generate_highlights_fullgame(person_filter, pre_roll, post_roll, min_gap,
                                 progress_callback=None, task_token=0):
    """整场（四节合并）集锦导出：跨批量文件夹内全部视频。

    视频集合 = state.batch_files（当前扫描的文件夹，按文件名排序 = 第1节→第4节）。
    每个视频的片段来源：历史记录优先（labels 含跨会话人物分类 + √/× 标记，
    每个视频检测完成时已重映射合并旧标签），历史缺失时回退流水线快照。
    同一人物筛选规则与单视频一致
    （有√只导√ → 无√排除× → 无标记导筛选池全部）。
    输出：{文件夹名}-{人物}-highlights.mp4（与各单节导出互不覆盖）。
    """
    _pipeline = state.current_task() == 'batch'
    try:
        if _pipeline:
            if state.hl_busy["on"]:
                return None, "❌ 集锦正在生成中，请稍候"
            state.hl_busy["on"] = True
        # 视频集合：批量模式 = 扫描过的文件夹；
        # 单视频模式（batch_files 空）= 回退到当前视频所在文件夹自动发现同场视频
        # （单视频加载路径会清空 batch_files，用户没扫过文件夹也应能整场导出）
        if state.batch_files:
            videos = sorted(v for v in state.batch_files if v)
        elif state.video_state.get("path"):
            _folder = os.path.dirname(state.video_state["path"])
            videos = video_utils.scan_video_files(_folder)
        else:
            videos = []
        if not videos:
            return None, "❌ 整场导出需要批量视频列表或已加载视频，请先扫描文件夹/加载视频"
        sources = []
        for v in videos:
            # 数据源：历史记录优先（含跨会话人物分类 + √/× 标记，add_history 已在
            # 每个视频完成时重映射合并旧标签）；历史缺失（如本轮 add_history 因
            # IO 失败返回 None）才回退到流水线快照。旧实现优先快照 → 快照 clips
            # 是检测刚完成时的原始列表，不含此前会话分类的人物，导致整场按人物
            # 导出静默漏掉历史里已有的分类进球。
            r = state.get_record(v)
            if r and r.get("goals"):
                clips = _clips_from_record(r)
                goals = [float(t) for t in r.get("goals", [])]
            else:
                snap = state.batch_results.get(v)
                if not snap:
                    continue  # 该视频无历史也无快照 → 跳过（如某节漏检测）
                clips = snap["clips"]
                goals = list(snap["goals"])
            if not clips:
                continue
            ts_list = _export_goals(clips, goals, person_filter)
            if ts_list:
                sources.append((v, ts_list))
        if not sources:
            return None, f"❌ {_filter_desc(person_filter)}整场没有可导出的进球片段"
        _out_path = _game_highlights_path([v for v, _ in sources], person_filter)
        # 流水线模式取消走独立事件：批量「取消」不连带杀死集锦
        _cancel = state.hl_cancel_event.is_set if _pipeline else state.cancel_event.is_set
        _n_goals = sum(len(t) for _, t in sources)
        # 实际剪切段数：跨源各节独立按 min_gap 合并（与 cut_clips 同算法）
        _seg_n = len(merge_segments(sources, None,
                                    pre_roll=int(pre_roll), post_roll=int(post_roll),
                                    min_gap=int(min_gap)))
        _stats = {}
        out_path = cut_clips(sources, None,
                             pre_roll=int(pre_roll), post_roll=int(post_roll),
                             min_gap=int(min_gap),
                             progress_callback=progress_callback,
                             cancel_check=_cancel,
                             output_path=_out_path,
                             stats=_stats)
        if out_path and os.path.exists(out_path):
            _merged = _n_goals - _seg_n
            # 实际入片段数：个别段切片失败被跳过时消息要反映真实段数（N10）。
            # 无失败时文案与旧实现逐字一致。
            _failed = int(_stats.get("failed") or 0)
            _written = int(_stats.get("written", _seg_n))
            _detail = f"（{len(sources)} 个视频 · {_n_goals} 个进球 → {_seg_n} 段"
            if _merged > 0:
                _detail += f"，{_merged} 处相邻已合并"
            if _failed > 0:
                _detail += f"，实际写入 {_written} 段、跳过 {_failed} 段失败"
            _detail += "）"
            return out_path, (f"整场集锦已生成{_filter_desc(person_filter)}{_detail}\n"
                              f"输出: {out_path}")
        if _cancel():
            return None, "已取消集锦生成"
        return None, "❌ 集锦生成失败"
    except Exception as e:
        import traceback
        return None, f"❌ 剪辑失败: {e}\n{traceback.format_exc()}"
    finally:
        if _pipeline:
            state.hl_busy["on"] = False
        if task_token:
            state.release_task(task_token)


def history_missing_scores(video_path):
    """这条历史记录的片段是否缺 AI 分数（加载前问用户「要不要补跑复核」用）。

    只读历史记录 + 片段缓存，不生成预览、不碰 GPU，秒回。返回
    (need_ai, n_missing, n_total)：
      - 缓存未命中（片段要重新生成）→ 分数必然全缺
      - 缓存命中 → 按已存 score 统计缺几个
      - 无该记录 / 无进球 / 读取异常 → 一律 (False, 0, 0)：
        宁可少问一次，也不能让弹窗挡住正常加载
    """
    try:
        records = state.load_history()
        r = next((x for x in records if x.get("video") == video_path), None)
        if r is None:
            return False, 0, 0
        goals = [float(t) for t in r.get("goals", [])]
        if not goals:
            return False, 0, 0
        cached = state.clip_cache.get(state.clip_cache_key(video_path, goals))
        # 与 _on_load_history_impl 的 cache_hit 同口径：片段文件缺失时
        # 缓存会被判定失效、全部重新生成，那分数一样是全缺
        if not cached or not all(os.path.exists(c["path"]) for c in cached):
            return True, len(goals), len(goals)
        n_missing = sum(1 for c in cached if "score" not in c)
        return n_missing > 0, n_missing, len(cached)
    except Exception as e:
        log.warning(f"[LOAD] 检查 AI 分数缺失失败（按不弹窗处理）: {e}")
        return False, 0, 0


def on_load_history(idx_choice, progress_callback=None, task_token=0,
                    ai_backfill=True):
    """从历史记录加载。

    ai_backfill: 片段缺 AI 分数时是否补跑四臂复核。由 UI 弹窗征求用户意见后
    传入（补跑是分钟级开销，静默跑会让界面看着像卡死）；False 时只加载不补跑，
    片段全部留人工判定，历史标签与缓存分数都不动，之后重开该记录仍可补跑。

    task_token: 非零时锁由本函数持有并在 finally 释放（锁归任务本体：
    未命中片段缓存时本函数会跑 ffmpeg 生成预览（可达数十秒），
    页面刷新/断开并不会取消后台任务，线程仍会继续写 state，
    锁必须等线程真正结束才释放）。
    """
    try:
        return _on_load_history_impl(idx_choice, progress_callback, ai_backfill)
    finally:
        if task_token:
            state.release_task(task_token)


def _on_load_history_impl(idx_choice, progress_callback, ai_backfill=True):
    """on_load_history 的实际实现（锁由外层 wrapper 管理）。"""
    def _report(pct, msg):
        if progress_callback:
            try:
                progress_callback(pct, msg)
            except Exception:
                pass

    _report(5, '读取历史记录...')
    if idx_choice is None:
        return None, "请先选择一条历史记录", ""
    try:
        records = state.load_history()
    except OSError as e:
        return None, f"历史记录暂时无法读取（{e}），请稍后重试", ""
    if idx_choice < 0 or idx_choice >= len(records):
        return None, "历史记录不存在", ""
    r = records[idx_choice]
    video_path = r.get("video", "")
    if not os.path.exists(video_path):
        return None, f"视频文件不存在: {video_path}", ""
    # 加载历史 = 回到单视频模式：清空批量状态，
    # 否则残留的 batch_files/batch_current_video 会让后续单视频检测的历史
    # 被误标 batch_idx/batch_total（UI 侧同步隐藏批量面板）
    state.batch_files = []
    state.batch_calibs = {}
    state.batch_current_video = None
    state.batch_selected = set()

    _report(15, '读取视频信息...')
    try:
        info = get_video_info(video_path)
    except Exception as e:
        return None, f"读取视频失败: {e}", ""
    state.video_state.update(path=video_path, total=info["total"], fps=info["fps"],
                             codec=info["codec"], current_frame=0,
                             width=info["width"], height=info["height"])
    # 历史回读也切到该视频自己的场次（P0-1）：否则下面的 clear/extend
    # 会清掉"当前显示的另一场"的结果，造成加载历史把别的场次洗掉
    _hsess = state.activate_session(video_path)
    _hoop_rec = r.get("hoop")
    _hsess["hoop"] = list(_hoop_rec) if _hoop_rec and len(_hoop_rec) == 4 else None
    _hsess["timing"] = {k: r.get(f"timing_{k.replace('_sec', '')}_sec", 0.0)
                        for k in ("prepare_sec", "detect_sec", "slice_sec",
                                  "verify_sec", "persist_sec")}
    _hsess["finished_at"] = r.get("time", "")
    _hsess["source"] = "history"
    hoop = r.get("hoop")
    if hoop and len(hoop) == 4:
        state.calib["hoop"] = tuple(int(v) for v in hoop)
        state.calib["clicks"] = []
        # 用保存的标定帧号读取基准帧；旧记录无该字段则回退到第 0 帧
        saved_baseline_idx = int(r.get("baseline_idx", 0))
        base_frame = read_frame(video_path, saved_baseline_idx,
                                total=info["total"], fps=info["fps"])
        if base_frame is not None:
            state.calib["baseline_frame"] = base_frame  # read_frame 返回全新数组，无需 copy
            state.calib["baseline_idx"] = saved_baseline_idx
        else:
            state.calib["baseline_frame"] = None
            state.calib["baseline_idx"] = -1
    # 进球集合 = 检测到的 ∪ 手动插入的（手动插入单独存 record["manual_goals"]，
    # 重检测不会覆盖它；不在这里合并的话，历史回读就「看不见手动插入的球」）
    all_goals = [float(t) for t in state.record_goals(r)]
    state.last_goals.clear()
    state.last_goals.extend(all_goals)

    fps = info["fps"]
    total = info["total"]
    _stamp = int(time.time())
    state.last_goal_clips.clear()
    state.kept_goal_indices.clear()

    _report(30, f'生成 {len(all_goals)} 个预览片段...')
    cache_key = state.clip_cache_key(video_path, all_goals)
    cached = state.clip_cache.get(cache_key)
    cache_hit = bool(cached and all(os.path.exists(c["path"]) for c in cached))
    if cache_hit:
        # 命中缓存：直接复用已生成的片段，跳过 ffmpeg
        state.last_goal_clips.extend(list(cached))
        _report(30, f'命中缓存，复用 {len(state.last_goal_clips)} 个片段')
    elif all_goals:
        state.last_goal_clips.extend(
            _generate_preview_clips(video_path, all_goals, 0, total,
                                    fps, total, _stamp, progress_callback=_report)
        )
        # 写入缓存并持久化
        if state.last_goal_clips:
            state.put_clip_cache(cache_key, state.last_goal_clips)
    # 缓存/新生成都不带 source：按历史 manual_goals 回填，手动卡片才能显示
    # 「手动」徽章并允许 ✕ 撤销
    _mark_manual_sources(state.last_goal_clips, video_path)
    # 旧版本补跑只写历史快照、没回写片段缓存：这里按快照把分数补回来
    _restore_scores_from_snapshot(video_path, state.last_goal_clips)
    log.info(f"[LOAD] {os.path.basename(video_path)} | "
             f"cache={'HIT' if cache_hit else 'MISS'} | "
             f"clips={len(state.last_goal_clips)}/{len(all_goals)}")

    # 先清空所有 clip 的 mark/mark_source，避免缓存共享引用携带上一次加载的
    # 残留标记（cache 命中时 last_goal_clips 与 clip_cache 共享同一批 dict，
    # 若 get_labels 因瞬态 IO 错误返回空，残留 mark 不会被覆盖，造成误显/漏显）。
    for c in state.last_goal_clips:
        c.pop("mark", None)
        c.pop("mark_source", None)
        c.pop("person", None)

    # 若历史里已有标签（人工 kept=√ / deleted=×，模型 auto_kept / auto_rejected，
    # persons=人物分类），恢复而非清空。**来源要一并恢复**：模型自动 √ 不能被当成
    # 人工 √（否则重读一次历史就把模型的判断洗成人工标签，再回灌训练集）
    labels = state.get_labels(video_path)
    deleted_set = set(labels["deleted"]) if labels.get("deleted") else set()
    kept_set = set(labels["kept"]) if labels.get("kept") else set()
    auto_kept_set = set(labels["auto_kept"]) if labels.get("auto_kept") else set()
    auto_rej_set = set(labels["auto_rejected"]) if labels.get("auto_rejected") else set()
    persons_map = labels.get("persons") or {}
    log.info(f"[LOAD] labels: kept={len(kept_set)} deleted={len(deleted_set)} "
             f"auto_kept={len(auto_kept_set)} auto_rejected={len(auto_rej_set)} "
             f"persons={len(persons_map)} label_time={labels.get('label_time')}")
    if kept_set or deleted_set or auto_kept_set or auto_rej_set:
        kept_indices = []
        n_match_keep = 0
        n_match_reject = 0
        n_auto = 0
        # 优先级：人工 × > 人工 √ > 模型 √ > 模型 ×。跨轮次留下的陈旧标签可能
        # 同时命中两个集合（如某 ts 早先被模型判 ×、后来人工改成 √），人工优先
        for idx, c in enumerate(state.last_goal_clips):
            ts = round(float(c["ts"]), 3)
            if ts in deleted_set:
                c["mark"] = "reject"
                c["mark_source"] = "manual"
                n_match_reject += 1
            elif ts in kept_set:
                c["mark"] = "keep"
                c["mark_source"] = "manual"
                kept_indices.append(idx)
                n_match_keep += 1
            elif ts in auto_kept_set:
                c["mark"] = "keep"
                c["mark_source"] = "auto"
                c["auto"] = True
                kept_indices.append(idx)
                n_auto += 1
            elif ts in auto_rej_set:
                c["mark"] = "reject"
                c["mark_source"] = "auto"
                c["auto_reject"] = True
                n_auto += 1
        state.set_kept(kept_indices)
        log.info(f"[LOAD] matched: keep={n_match_keep} reject={n_match_reject} "
                 f"auto={n_auto} "
                 f"(unmatched={len(state.last_goal_clips) - n_match_keep - n_match_reject - n_auto})")
    else:
        state.set_kept(range(len(state.last_goal_clips)))
    # 人物分类回填（键为 round(ts,3) 精确匹配，与 mark 回填同一口径）
    if persons_map:
        n_person = 0
        for c in state.last_goal_clips:
            ts = round(float(c["ts"]), 3)
            if ts in persons_map:
                c["person"] = persons_map[ts]
                n_person += 1
        if n_person:
            log.info(f"[LOAD] persons matched: {n_person}")
    # 得分回填（1/2/3 分）：get_labels 已把键转回 float ts，这里必须按 float 查；
    # 旧实现用 str(ts) 查 float 键，永远匹配不上 —— 重启后手动分数全丢的根因
    points_map = labels.get("points") or {}
    if points_map:
        n_pts = 0
        for c in state.last_goal_clips:
            ts = round(float(c["ts"]), 3)
            _p = points_map.get(ts, points_map.get(str(ts)))
            if _p:
                try:
                    c["points"] = int(_p)
                    n_pts += 1
                except (TypeError, ValueError):
                    pass
        if n_pts:
            log.info(f"[LOAD] points matched: {n_pts}")

    # ===== AI 复核：历史片段缺分数时补跑四臂集成打分 =====
    # 片段缓存历史上只存 ts/path/idx（旧条目连 score 都没有），历史回读若拿到
    # 无分片段，卡片就没有「AI 自动通过」徽标。这里就地补跑一次并回写缓存，
    # 补过之后分数随 put_clip_cache 落盘，后续重启/再读历史都不会再丢。
    # UI 关闭「AI 识别」时整段跳过：不补跑、不重推阈值、不自动打标记，
    # 卡片上的 AI 标记只在重新开启后由缓存分数即时重推（缓存与历史标签都不动）。
    # ai_backfill=False（用户在弹窗里选了「直接加载」）同样跳过。
    if state.last_goal_clips and hoop and ai_backfill \
            and goal_verifier.is_enabled():
        # 判定口径变更（换 B 骨干 / 调权重 / 改阈值）→ 旧分数与新阈值组合会给出
        # 错误判决，先作废再走重算分支
        _n_stale = goal_verifier.invalidate_stale(state.last_goal_clips)
        if _n_stale:
            log.info(f"[LOAD] AI 判定口径已变更（ver={goal_verifier.model_fingerprint()}），"
                     f"作废 {_n_stale} 个片段的旧分数")
        _n_missing = sum(1 for c in state.last_goal_clips if "score" not in c)
        _defer_verify = False
        if _n_missing:
            # P1-5：补跑不再阻塞"加载历史"（用户点取消要等几分钟的问题也来自这里），
            # 缺分数的片段转后台复核任务，加载结果立即可看、可人工判定。
            _defer_verify = True
            _n_auto = 0
            _hsess["verify_state"] = "queued"
            _hsess["verify_msg"] = f"{_n_missing} 个片段缺分数，后台复核中"
            log.info(f"[LOAD] AI 复核已转后台：{_n_missing} 个片段缺分数")
        else:
            # 分数已就绪：按当前阈值重推 auto 并自动 √（阈值可被手改，缓存里的旧标记会过时）
            _n_auto = goal_verifier.refresh_auto(state.last_goal_clips)
            log.info(f"[LOAD] AI 复核分数已就绪 → "
                     f"{_describe_bands(state.last_goal_clips, _n_auto)}"
                     f"（阈值 {goal_verifier.auto_threshold():.3f}）")
        state.put_clip_cache(cache_key, state.last_goal_clips)
        # 分带同步进 kept 索引 + 历史标签（否则重读历史时标记又没了）
        # M3/N5：**无条件**同步，不能只在"有 auto 标记"时做——阈值调高后所有片段
        # 落回中间带（refresh_auto 刚把模型标记清空），旧实现跳过同步，于是
        # kept_goal_indices 与历史 auto_kept 停在**旧阈值**的判定上：单场与整场
        # 导出继续按旧的自动 √ 出片，与卡片显示的分带分裂（用户撤掉的 √ 还在导）。
        _k, _r = _sync_marks(video_path, state.last_goal_clips)
        log.info(f"[LOAD] 分带已同步（√ {_k} · × {_r}）")
        if _defer_verify:
            schedule_verify(video_path)

    frame = read_frame(video_path, 0, total=total, fps=fps)
    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame is not None else None
    info_str = (f"{info['total']} 帧 | {info['fps']:.1f} fps | "
                f"{info['width']}x{info['height']} | {info['codec']}")
    n_show = len(state.last_goal_clips)
    n_keep = len(state.kept_goal_indices)
    n_reject = sum(1 for c in state.last_goal_clips if c.get("mark") == "reject")
    if labels.get("label_time") and (n_keep or n_reject):
        status = (f"已加载历史记录\n视频: {r.get('video_name', '')}\n"
                  f"进球: {n_show} 个（恢复上次标记 √ {n_keep} · × {n_reject}）\n"
                  f"已生成 {n_show} 个预览片段")
    else:
        status = (f"已加载历史记录\n视频: {r.get('video_name', '')}\n"
                  f"进球: {len(all_goals)} 个\n"
                  f"已生成 {len(state.last_goal_clips)} 个预览片段")
    return preview, info_str, status


# ============ 文件夹批量模式 ============

def _manual_ts_of(video_path):
    """该视频历史记录里「手动补录」的时间点集合（无记录/无手动返回空集）。"""
    try:
        rec = state.get_record(video_path)
    except Exception:
        return set()
    out = set()
    for t in ((rec or {}).get("manual_goals") or []):
        try:
            out.add(round(float(t), 3))
        except (TypeError, ValueError):
            continue
    return out


def _mark_manual_sources(clips, video_path):
    """把来自手动补录的片段打上 source="manual"。

    片段缓存（load_clip_cache）只保留 ts/path/idx 与 AI 分数，不保留 source；
    重新生成的片段同样没有 source。不按 manual_goals 回填的话，切走再切回后
    这些卡片既没有「手动」徽章，也没法用 ✕ 撤销。
    """
    ts_set = _manual_ts_of(video_path)
    if not ts_set:
        return
    for c in clips:
        try:
            if round(float(c.get("ts", -1)), 3) in ts_set:
                c["source"] = "manual"
        except (TypeError, ValueError):
            continue


def _restore_labels_to_clips(clips, video_path, keep_existing_manual=False):
    """把历史人工标签（kept=√ / deleted=× / persons=人物）回填到 clips。

    与单视频历史加载（_on_load_history_impl）同一口径：mark/mark_source
    先清掉再按历史 labels 覆盖（防缓存共享引用携带残留标记），人物分类
    独立回填（已有分类保留、缺失才补）。
    keep_existing_manual=True：快照水合路径保留 clip 上本会话流水线已打的
    人工标记（其值也已同步进历史，通常一致；可兜底历史写入失败的极端情况），
    未打标记的 clip 仍按历史回填。
    返回 (kept 索引集合, has_marks)：has_marks = 历史存在任何 √/× 或保留的
    人工标记（调用方据此决定 kept 集合语义，对齐单视频路径）。
    """
    try:
        labels = state.get_labels(video_path)
    except Exception:
        labels = None
    deleted_set = set()
    kept_set = set()
    auto_kept_set = set()
    auto_rej_set = set()
    persons_map = {}
    points_map = {}
    if labels:
        deleted_set = {float(t) for t in (labels.get("deleted") or [])}
        kept_set = {float(t) for t in (labels.get("kept") or [])}
        auto_kept_set = {float(t) for t in (labels.get("auto_kept") or [])}
        auto_rej_set = {float(t) for t in (labels.get("auto_rejected") or [])}
        persons_map = labels.get("persons") or {}
        points_map = labels.get("points") or {}
    kept_idx = []
    has_marks = bool(deleted_set or kept_set or auto_kept_set or auto_rej_set)
    for idx, c in enumerate(clips):
        ts = round(float(c["ts"]), 3)
        manual = c.get("mark_source") == "manual" and c.get("mark") in ("keep", "reject")
        if keep_existing_manual and manual:
            if c.get("mark") == "keep":
                kept_idx.append(idx)
            has_marks = True
        else:
            c["mark"] = None
            c["mark_source"] = None
            # 与 _on_load_history_impl 同口径、同优先级（人工 > 模型）
            if ts in deleted_set:
                c["mark"] = "reject"
                c["mark_source"] = "manual"
            elif ts in kept_set:
                c["mark"] = "keep"
                c["mark_source"] = "manual"
                kept_idx.append(idx)
            elif ts in auto_kept_set:
                c["mark"] = "keep"
                c["mark_source"] = "auto"
                c["auto"] = True
                kept_idx.append(idx)
            elif ts in auto_rej_set:
                c["mark"] = "reject"
                c["mark_source"] = "auto"
                c["auto_reject"] = True
        # 人物分类独立回填：已有保留、缺失才补历史值
        if not c.get("person") and persons_map.get(ts):
            c["person"] = persons_map[ts]
        # 得分回填（1/2/3 分）：同口径，已有值保留
        _pts = points_map.get(str(ts)) or points_map.get(ts)
        if _pts and c.get("points") is None:
            try:
                c["points"] = int(_pts)
            except (TypeError, ValueError):
                pass
    return set(kept_idx), has_marks


def on_batch_load_video(selected, progress_callback=None, task_token=0):
    """批量模式：加载选中的视频，应用该视频已保存的标定。

    若该视频已有历史检测记录（批量识别完成后再点击下拉框），
    自动加载检测结果和预览片段，无需再去历史记录里找。
    task_token: 非零时锁由本函数持有并在 finally 释放（锁归任务本体：
    未命中片段缓存时本函数会跑 ffmpeg 生成预览（可达数十秒），
    页面刷新后后台线程仍会继续写 state，锁必须等线程结束才释放）。
    """
    try:
        return _on_batch_load_video_impl(selected, progress_callback)
    finally:
        if task_token:
            state.release_task(task_token)


def _on_batch_load_video_impl(selected, progress_callback):
    """on_batch_load_video 的实际实现（锁由外层 wrapper 管理）。"""
    def _report(pct, msg):
        if progress_callback:
            try:
                progress_callback(pct, msg)
            except Exception:
                pass

    if not selected or not state.batch_files:
        return None, "", "请先扫描文件夹并选择视频"
    video_path = selected
    state.batch_current_video = video_path
    # 场次绑定：先把全局显示别名切到**本视频自己的场次**再清空/填充。
    # 否则清掉的是"上一个显示视频"的场次列表，又把本视频的结果写进那个场次，
    # 表现为：切来切去之后某一场的审核结果消失/串到别的视频上。
    state.activate_session(video_path)
    # 快照/场次是同一份存储：清空列表前必须先取副本，否则下面会读到刚被清空的
    # 同一个 list（表现为"切回已完成视频，进球全部消失"）
    _snap = state.batch_results.get(video_path)
    _snap_goals = list(_snap["goals"]) if _snap else []
    _snap_clips = list(_snap["clips"]) if _snap else []
    # —— 切换批量视频：先统一清空上一个视频的进球 state（不论后续是否命中历史记录，都先清再填）——
    # 这样避免「提前 return 分支漏清空」或者「异步生成预览期间 UI 残留旧卡片」。
    # 和单文件模式的 load_video 保持一致的先清后填策略。
    state.last_goal_clips.clear()
    state.last_goals.clear()
    state.kept_goal_indices.clear()
    if video_path in state.batch_calibs:
        cal = state.batch_calibs[video_path]
        state.calib["hoop"] = cal["hoop"]
        # 基准帧按保存的帧号现读（~百 ms，已在 io_bound 线程）：
        # 旧实现 batch_calibs 常驻整帧 BGR（1080p ~6MB/个），
        # 50 个视频批量 ≈300MB 常驻至程序结束，而帧只在检测瞬间用一次。
        # total=0：read_frame 内部 `if total > 0` 才 clamp，传 None 会抛 TypeError；
        # fps=0：read_frame 内部自动读流 fps。超界帧号由 decode 循环自然返回 None 兜底
        base_frame = read_frame(video_path, cal["baseline_idx"],
                                total=0, fps=0)
        state.calib["baseline_frame"] = base_frame
        state.calib["baseline_idx"] = cal["baseline_idx"] if base_frame is not None else -1
        state.calib["clicks"] = []
    else:
        # 跨会话复用标定：重启后 batch_calibs 清空，但该视频的历史记录里
        # 存有 hoop + baseline_idx（上次批量识别时写入）→ 恢复并登记进
        # batch_calibs（状态行显示「已标定」，且可直接跑批量识别无需重标）
        rec = None
        try:
            rec = state.get_record(video_path)
        except Exception:
            rec = None
        hoop = rec.get("hoop") if rec else None
        if hoop and len(hoop) == 4:
            hoop = tuple(int(v) for v in hoop)
            base_idx = int(rec.get("baseline_idx", 0))
            state.batch_calibs[video_path] = {"hoop": hoop, "baseline_idx": base_idx}
            state.calib["hoop"] = hoop
            base_frame = read_frame(video_path, base_idx, total=0, fps=0)
            state.calib["baseline_frame"] = base_frame
            state.calib["baseline_idx"] = base_idx if base_frame is not None else -1
            state.calib["clicks"] = []
            log.info(f"[CALIB] {os.path.basename(video_path)} 从历史记录恢复篮筐标定")
        else:
            state.calib["hoop"] = None
            state.calib["baseline_frame"] = None
            state.calib["baseline_idx"] = -1
            state.calib["clicks"] = []
    try:
        info = get_video_info(video_path)
    except Exception as e:
        return None, "", f"读取失败: {e}"
    state.video_state.update(path=video_path, total=info["total"], fps=info["fps"],
                             codec=info["codec"], current_frame=0,
                             width=info["width"], height=info["height"])
    frame = read_frame(video_path, 0, total=info["total"], fps=info["fps"])
    if frame is not None and state.calib["hoop"]:
        x1, y1, x2, y2 = state.calib["hoop"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, "HOOP", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame is not None else None
    info_str = (f"{info['total']} 帧 | {info['fps']:.1f} fps | "
                f"{info['width']}x{info['height']} | {info['codec']}")

    # —— 流水线快照优先：批量识别后点视频，优先从快照水合 ——
    # 快照就是本视频自己的场次（上面已 activate_session 并清空），回填用清理前的副本；
    # 快照保留了人工删减后的 goals/clips，比走历史记录重新生成预览更快，且不丢删减结果
    if _snap_clips:
        state.last_goals.extend(_snap_goals)
        state.last_goal_clips.extend(_snap_clips)
        # 手动补录的进球不在快照里（快照只存检测当次的结果）→ 切走再切回会
        # 「消失」。按历史 manual_goals 把缺失的补回来（预览片段就地生成）
        _manual_missing = sorted(
            t for t in _manual_ts_of(video_path)
            if not any(abs(t - float(c.get("ts", -1))) <= state.MANUAL_DEDUPE_SEC
                       for c in state.last_goal_clips))
        if _manual_missing:
            _made = {}
            try:
                for _c in _generate_preview_clips(
                        video_path, _manual_missing, 0, info["total"],
                        info["fps"], info["total"], int(time.time())):
                    _made[round(float(_c["ts"]), 3)] = _c
            except Exception as e:
                log.warning(f"[BATCH LOAD] 手动进球预览生成失败: {e}")
            for _t in _manual_missing:
                _c = _made.get(_t) or {"ts": _t, "path": None}
                _c["source"] = "manual"
                state.last_goal_clips.append(_c)
            state.last_goal_clips.sort(key=lambda c: float(c.get("ts", 0)))
            for _i, _c in enumerate(state.last_goal_clips):
                _c["idx"] = _i
            state.last_goals.extend(_manual_missing)
            state.last_goals.sort()
        # 与单视频历史加载对齐：回填历史 √/× 与人物分类。
        # 快照是检测刚完成时的原始 clips，不含跨会话的 kept/deleted/persons；
        # 只补人物会导致之前 × 误报的片段被当未标记展示/导出。
        # keep_existing_manual=True：保留快照上本会话流水线已打的人工标记
        _restored_kept, _has_marks = _restore_labels_to_clips(
            state.last_goal_clips, video_path, keep_existing_manual=True)
        _mark_manual_sources(state.last_goal_clips, video_path)
        state.set_kept(_restored_kept if _has_marks
                       else set(range(len(state.last_goal_clips))))
        # 快照与场次是同一份 list（alias），补录/回填已就地生效，不再拷贝同步
        # （旧实现 `snap["clips"] = [dict(c) ...]` 会把别名指向新 list，之后两边各改各的）
        status = (f"已加载: {os.path.basename(video_path)}\n"
                  f"{'已标定' if video_path in state.batch_calibs else '未标定'}\n"
                  f"进球: {len(state.last_goals)} 个（含人工删减/补录）\n"
                  f"复用 {len(state.last_goal_clips)} 个预览片段")
        return preview, info_str, status

    # —— 查找历史记录：批量识别完成后，下拉框选视频时自动加载检测结果 ——
    records = state.load_history()
    matched = None
    for r in records:
        if r.get("video") == video_path:
            matched = r
            break

    if matched:
        _report(10, '找到检测记录，加载进球数据...')
        all_goals = [float(t) for t in state.record_goals(matched)]
        # 注：last_goals / last_goal_clips / kept_goal_indices 已在函数入口统一清空，
        # 这里直接 extend，不需要再 .clear() 一次
        state.last_goals.extend(all_goals)

        fps = info["fps"]
        total = info["total"]
        _stamp = int(time.time())

        _report(30, f'生成 {len(all_goals)} 个预览片段...')
        cache_key = state.clip_cache_key(video_path, all_goals)
        cached = state.clip_cache.get(cache_key)
        if cached and all(os.path.exists(c["path"]) for c in cached):
            state.last_goal_clips.extend(list(cached))
            _report(30, f'命中缓存，复用 {len(state.last_goal_clips)} 个片段')
        elif all_goals:
            state.last_goal_clips.extend(
                _generate_preview_clips(video_path, all_goals, 0, total,
                                        fps, total, _stamp, progress_callback=_report)
            )
            if state.last_goal_clips:
                state.put_clip_cache(cache_key, state.last_goal_clips)

        # 与单视频历史加载对齐：回填历史 √/× 与人物分类（此前该路径只回填
        # 人物、不恢复 √/×，导致批量重跑后之前 × 误报的片段被当未标记导出）
        _restored_kept, _has_marks = _restore_labels_to_clips(
            state.last_goal_clips, video_path)
        state.set_kept(_restored_kept if _has_marks
                       else set(range(len(state.last_goal_clips))))
        # 手动补录的片段也走同一套回填（缓存/新生成都不带 source）
        _mark_manual_sources(state.last_goal_clips, video_path)

        # ===== AI 复核：批量回看同样要补分数 / 按当前阈值重推 auto =====
        # 批量识别本身走 run_detect，已在检测时就打过复核；但这条路是「重开
        # 程序后从历史回看」：命中片段缓存的分是旧阈值算的，未命中缓存重新
        # 生成的片段则一个分数都没有 → 流水线确认界面看不到任何 AI 徽标。
        # 与单视频历史加载（_on_load_history_impl）保持同一口径。
        # UI 关闭「AI 识别」时整段跳过，理由同该处。
        _hoop = state.calib["hoop"]
        if state.last_goal_clips and _hoop and goal_verifier.is_enabled():
            # 判定口径变更（换 B 骨干 / 调权重 / 改阈值）→ 旧分数与新阈值
            # 组合会给出错误判决，先作废再走重算分支
            _n_stale = goal_verifier.invalidate_stale(state.last_goal_clips)
            if _n_stale:
                log.info(f"[BATCH LOAD] AI 判定口径已变更"
                         f"（ver={goal_verifier.model_fingerprint()}），"
                         f"作废 {_n_stale} 个片段的旧分数")
            _n_missing = sum(1 for c in state.last_goal_clips if "score" not in c)
            if _n_missing:
                _report(70, f'AI 复核（{_n_missing}/{len(state.last_goal_clips)} '
                            f'个片段缺分数）...')
                _t_verify = time.time()

                def _verify_progress(frac, stage):
                    _report(70 + 25 * min(max(frac, 0.0), 1.0), f'AI 复核 {stage}')

                _n_auto = goal_verifier.mark_auto(
                    state.last_goal_clips, video_path, _hoop,
                    progress=_verify_progress,
                    cancel_check=state.cancel_event.is_set)
                log.info(f"[BATCH LOAD] AI 复核补跑：{_n_missing} 个片段缺分数 → "
                         f"{_describe_bands(state.last_goal_clips, _n_auto)}"
                         f"（耗时 {time.time() - _t_verify:.0f}s）")
            else:
                _n_auto = goal_verifier.refresh_auto(state.last_goal_clips)
                log.info(f"[BATCH LOAD] AI 复核分数已就绪 → "
                         f"{_describe_bands(state.last_goal_clips, _n_auto)}"
                         f"（阈值 {goal_verifier.auto_threshold():.3f}）")
            # 分数随缓存落盘，下次回看不再重算
            state.put_clip_cache(cache_key, state.last_goal_clips)
            # 分带同步进 kept 索引 + 历史标签（人工标记优先，不被覆盖）
            # M3/N5：无条件同步，理由同 _on_load_history_impl——只在"有 auto 标记"
            # 时同步会让旧阈值的判定残留（用户撤掉的 √ 仍被导出）
            _k, _r = _sync_marks(video_path, state.last_goal_clips)
            log.info(f"[BATCH LOAD] 分带已同步（√ {_k} · × {_r}）")

        status = (f"已加载: {os.path.basename(video_path)}\n"
                  f"{'已标定' if video_path in state.batch_calibs else '未标定'}\n"
                  f"进球: {len(all_goals)} 个\n"
                  f"已加载 {len(state.last_goal_clips)} 个预览片段")
    else:
        # 未检测过：函数入口已统一清空 state，这里只写状态文本，无需再清
        status = (f"已加载: {os.path.basename(video_path)}\n"
                  f"{'已标定' if video_path in state.batch_calibs else '未标定，请拖拽框选篮筐+篮网'}")
    return preview, info_str, status


def recover_calib_from_checkpoint(video_path=None):
    """从断点文件回填篮筐标定（有断点、无标定时的兜底来源）。

    断点（cache/checkpoints/<视频名>__<MD5>__<参数指纹>.json）里存着发起那次检测的
    全部参数，含 hoop / baseline_idx。检测跑到一半被打断（服务被杀、关了控制台窗口、
    断电），既没写成历史记录、也没在批量面板点过「保存标定」时，断点是唯一还留着
    篮筐标定的地方。旧实现只拿断点做参数指纹比对，找不到标定就直接拦用户重画 ——
    而手画的框哪怕差 1 像素也会让指纹对不上、断点作废、整场重跑（数十分钟）。

    Returns:
        {"hoop": (l, t, r, b), "baseline_idx": int}；无断点或参数不合法返回 None
    """
    vp = video_path or state.video_state.get("path")
    if not vp:
        return None
    try:
        cp = state.load_checkpoint(vp)  # params=None → 该视频最新的断点
    except Exception as e:
        log.warning(f"[CALIB] 断点标定回填失败: {e}")
        return None
    params = (cp or {}).get("params") or {}
    hoop = params.get("hoop")
    try:
        if not hoop or len(hoop) != 4:
            return None
        return {"hoop": tuple(int(v) for v in hoop),
                "baseline_idx": int(params.get("baseline_idx") or 0)}
    except (TypeError, ValueError):
        return None


def backfill_batch_calibs():
    """回填批量标定（跨会话复用篮筐标定）。三个来源，优先级从高到低：

    1. ``cache/batch_calibs.json`` —— 批量面板点过「保存标定」的视频，即使
       从没跑过检测也在（on_batch_save_calib 落盘的缓存）；
    2. 历史检测记录 —— 跑过检测的视频，记录里存有 hoop + baseline_idx；
    3. 断点文件 —— 检测被打断（没写历史、也没点过保存标定）的视频，
       断点 params 里存着当时的 hoop + baseline_idx（recover_calib_from_checkpoint）。

    扫描文件夹时 batch_calibs 清空；本次会话已保存的标定优先（不被回填覆盖）；
    三个来源都没有的视频跳过（批量列表显示 ○未标定，由用户手动框）。
    返回回填的视频数量。
    """
    if not state.batch_files:
        return 0
    n_cache = 0
    try:
        saved = state.load_batch_calibs()
    except Exception as e:
        log.warning(f"[CALIB] 批量标定缓存读取失败: {e}")
        saved = {}
    for vp in state.batch_files:
        if vp in state.batch_calibs:
            continue
        c = saved.get(vp)
        if c:
            state.batch_calibs[vp] = c
            n_cache += 1
    if n_cache:
        log.info(f"[CALIB] 从批量标定缓存回填 {n_cache}/{len(state.batch_files)} 个视频的篮筐标定")
    try:
        records = state.load_history()
    except Exception as e:
        log.warning(f"[CALIB] 历史标定回填失败: {e}")
        return n_cache
    by_path = {}
    for r in records:
        v = r.get("video")
        if v and v not in by_path:
            by_path[v] = r
    n = 0
    for vp in state.batch_files:
        if vp in state.batch_calibs:
            continue
        r = by_path.get(vp)
        if not r:
            continue
        hoop = r.get("hoop")
        if not hoop or len(hoop) != 4:
            continue
        state.batch_calibs[vp] = {
            "hoop": tuple(int(v) for v in hoop),
            "baseline_idx": int(r.get("baseline_idx", 0)),
        }
        n += 1
    if n:
        log.info(f"[CALIB] 从历史记录回填 {n}/{len(state.batch_files)} 个视频的篮筐标定")
    # 第三来源：断点文件。检测被打断的视频既没写历史、也没点过「保存标定」，
    # 断点 params 是它唯一的篮筐标定来源（旧实现会把这些视频判成"未标定"跳过）
    n_cp = 0
    for vp in state.batch_files:
        if vp in state.batch_calibs:
            continue
        rec = recover_calib_from_checkpoint(vp)
        if rec:
            state.batch_calibs[vp] = rec
            n_cp += 1
    if n_cp:
        log.info(f"[CALIB] 从断点回填 {n_cp}/{len(state.batch_files)} 个视频的篮筐标定")
    return n_cache + n + n_cp


def on_batch_save_calib():
    """保存当前标定到当前批量视频（内存 + 落盘）。

    只存 hoop + baseline_idx（不存整帧 BGR）：50 个视频的整帧常驻 ~300MB，
    而基准帧只在检测启动瞬间用到，检测/加载时按帧号现读。
    同时落盘 cache/batch_calibs.json：不落盘的话关掉应用标定就丢，只有跑过
    检测的视频能靠历史记录回填，没跑过的只能重新逐个框。
    """
    if state.batch_current_video is None:
        return "请先从列表选择视频"
    if state.calib["hoop"] is None or state.calib["baseline_frame"] is None:
        return "请先标定篮筐+篮网"
    state.batch_calibs[state.batch_current_video] = {
        "hoop": state.calib["hoop"],
        "baseline_idx": state.calib["baseline_idx"],
    }
    _persisted = state.upsert_batch_calib(state.batch_current_video,
                                          state.calib["hoop"], state.calib["baseline_idx"])
    n_calib = len(state.batch_calibs)
    n_total = len(state.batch_files)
    status = f"已保存: {os.path.basename(state.batch_current_video)} | 已标定: {n_calib}/{n_total}"
    if not _persisted:
        status += "（写盘失败，仅本次会话有效）"
    if n_calib >= n_total:
        status += "，全部标定完成，可点击「批量识别」"
    return status


def run_batch_detect(start_frame, end_frame, ball_conf, min_gap_sec,
                     diff_threshold=15, min_circularity=0.35, min_in_hoop_frames=2,
                     min_blob_area=30, search_margin=80, progress_callback=None,
                     auto_threshold=True, yolo_step=2, skip_yolo_no_motion=False,
                     per_video_callback=None, task_token=0, video_paths=None,
                     auto_hoop=True):
    """批量识别：遍历文件夹内全部视频逐个检测，每个视频独立写入历史。

    返回 (状态文本, 是否成功)。状态文本逐条列出每个视频的结果，
    未标定/读取失败/检测失败都会单独说明，不再静默跳过。

    per_video_callback(video_path, goal_count): 每个视频检测成功后回调（UI 打完成标记）。
    结果同时存入 state.batch_results 快照，供流水线模式前台人工确认。
    task_token: 非零时锁由本函数持有并在 finally 释放（锁归任务本体）。
    video_paths: 只跑这些视频（None = 跑 state.batch_files 全部）。UI 的「单节勾选」走它，
                 只影响本轮跑哪些，不动 batch_files/batch_calibs（列表与标定保持完整）。
    """
    try:
        return _run_batch_detect_impl(start_frame, end_frame, ball_conf, min_gap_sec,
                                      diff_threshold, min_circularity, min_in_hoop_frames,
                                      min_blob_area, search_margin, progress_callback,
                                      auto_threshold, yolo_step, skip_yolo_no_motion,
                                      per_video_callback, video_paths, auto_hoop)
    finally:
        if task_token:
            state.release_task(task_token)


def _run_batch_detect_impl(start_frame, end_frame, ball_conf, min_gap_sec,
                           diff_threshold, min_circularity, min_in_hoop_frames,
                           min_blob_area, search_margin, progress_callback,
                           auto_threshold, yolo_step, skip_yolo_no_motion,
                           per_video_callback, video_paths=None, auto_hoop=True):
    """run_batch_detect 的实际实现（锁由外层 wrapper 管理）。"""
    paths = list(video_paths) if video_paths is not None else list(state.batch_files)
    if not paths:
        return "请先加载文件夹", False
    # 流水线快照：只重置**本轮要跑的视频**的场次。
    # 旧实现 clear_batch_sessions() 清掉全部批量来源场次——「先单个试识别一场、
    # 再批量跑其余几场」时，上一场已完成的结果会被连带删除，回到列表点开就没有
    # 可审核的内容；勾选子集重跑同理（没勾的视频不该被清）。
    for _p in paths:
        state.sessions.pop(_p, None)
    # 当前视频若已标定但未点「保存标定」，批量前自动保存，避免漏处理
    cur = state.batch_current_video
    if (cur and cur in paths and cur not in state.batch_calibs
            and state.calib["hoop"] is not None and state.calib["baseline_frame"] is not None):
        state.batch_calibs[cur] = {
            "hoop": state.calib["hoop"],
            "baseline_idx": state.calib["baseline_idx"],
        }
    lines = []
    n_ok = 0
    total_goals = 0
    n_total = len(paths)
    cancelled = False
    _batch_t0 = time.time()
    # ============ DEBUG: BATCH 开始 ============
    log.info("\n" + "#" * 68)
    log.info(f"[BATCH START] {time.strftime('%H:%M:%S')}  |  {n_total} videos"
             + (f"（勾选子集，目录共 {len(state.batch_files)} 个）"
                if n_total != len(state.batch_files) else ""))
    log.info(f"  Auto-thresh : {bool(auto_threshold)}")
    log.info(f"  YOLO step   : every {yolo_step} frames")
    if skip_yolo_no_motion:
        log.info(f"  条件跳过    : ON (篮筐无运动时跳过 YOLO)")
    log.info(f"  ball_conf   : {ball_conf}  min_gap : {min_gap_sec}s")
    log.info("#" * 68)
    for i, video_path in enumerate(paths):
        if state.cancel_event.is_set():
            cancelled = True
            break
        name = os.path.basename(video_path)
        log.info(f"\n>>> [{i+1}/{n_total}] {name} <<<")
        state.batch_current_video = video_path  # 同步当前视频，供 run_detect 内写历史时查 batch_idx
        try:
            info = get_video_info(video_path)
        except Exception as e:
            lines.append(f"✗ {name}: 读取失败 ({e})")
            log.info(f"    ↳ READ FAIL: {e}")
            continue
        if video_path not in state.batch_calibs:
            # 批量里未标定的视频先尝试 hoop 模型自动标定；仍失败才跳过
            _located = None
            _bdev = get_device()
            if auto_hoop and _bdev != "cpu":
                try:
                    _located = hoop_locator.auto_locate_hoop(
                        video_path, start_frame=int(start_frame or 0),
                        end_frame=info["total"], fps=info["fps"],
                        total=info["total"], device=_bdev,
                        conf=hoop_locator.AUTO_HOOP_CONF)
                except Exception as e:
                    log.warning(f"    ↳ AUTO CALIB FAIL: {e}")
            if _located:
                _bh = tuple(int(v) for v in _located["hoop"])
                _bi = int(_located["baseline_idx"])
                state.batch_calibs[video_path] = {
                    "hoop": _bh, "baseline_idx": _bi}
                try:
                    state.upsert_batch_calib(video_path, _bh, _bi)
                except Exception:
                    pass
                log.info(f"    ↳ 自动标定成功 hoop={list(_bh)} baseline_idx={_bi} "
                         f"hits={_located.get('hits')} conf={_located.get('confidence')}")
            else:
                lines.append(f"✗ {name}: 未标定，跳过")
                log.info(f"    ↳ SKIP (未标定)")
                continue
        cal = state.batch_calibs[video_path]
        state.video_state.update(path=video_path, total=info["total"], fps=info["fps"],
                                  codec=info["codec"], current_frame=0,
                                  width=info["width"], height=info["height"])
        # 基准帧按标定保存的帧号现读（batch_calibs 不再常驻整帧，~6MB/视频）
        base_frame = read_frame(video_path, cal["baseline_idx"], total=info["total"], fps=info["fps"])
        if base_frame is None:
            lines.append(f"✗ {name}: 基准帧读取失败（帧 {cal['baseline_idx']}），跳过")
            log.info(f"    ↳ BASELINE READ FAIL @ frame {cal['baseline_idx']}")
            continue
        state.calib["hoop"] = cal["hoop"]
        state.calib["baseline_frame"] = base_frame
        state.calib["baseline_idx"] = cal["baseline_idx"]
        state.calib["clicks"] = []

        def _cb(pct, msg, vname=name, idx=i):
            if progress_callback:
                try:
                    # 归一化：每个视频占 1/n_total 份，pct 为当前视频的 0-100
                    overall = (idx + max(0, min(100, pct)) / 100.0) / n_total * 100.0
                    # 整批预计剩余时间：按已耗时与整体进度线性外推
                    # （前几个视频偏慢时估算偏保守，随进度收敛）
                    _elapsed = time.time() - _batch_t0
                    if overall > 1.0:
                        _eta_min = _elapsed * (100.0 - overall) / overall / 60.0
                        msg = f'{msg} | 整批预计剩余 {_eta_min:.0f} 分钟'
                    progress_callback(overall, f'[{idx+1}/{n_total}] {vname} · {msg}')
                except Exception:
                    pass

        try:
            _status, ok = run_detect(start_frame, end_frame, ball_conf, min_gap_sec,
                                     diff_threshold, min_circularity, min_in_hoop_frames,
                                     min_blob_area, search_margin, progress_callback=_cb,
                                     auto_threshold=auto_threshold, yolo_step=yolo_step,
                                     skip_yolo_no_motion=skip_yolo_no_motion)
        except Exception as e:
            _status, ok = f"异常: {e}", False
        if state.cancel_event.is_set():
            cancelled = True
            reason = _status.splitlines()[0] if _status else "已取消"
            lines.append(f"⏹ {name}: {reason}")
            log.info(f"    ↳ CANCELLED: {reason}")
            break
        if ok:
            n_ok += 1
            total_goals += len(state.last_goals)
            lines.append(f"✓ {name}: 成功，{len(state.last_goals)} 个进球")
            log.info(f"    ↳ OK: {len(state.last_goals)} goals")
            # ===== 场次快照：结果本就按视频独立存放，这里只补完成标记 =====
            # 不再深拷贝：run_detect 已把结果写进该视频自己的场次，且后台复核
            # 的调度拿到的是同一份 clips 引用——拷贝会让复核标记写到旧列表上，
            # 前台看到的是另一份（标记静默丢失）。
            _snap = state.session_for(video_path)
            _snap["finished_at"] = time.strftime("%H:%M:%S")
            _snap["source"] = "batch"
            _snap.setdefault("status", "done")
            if per_video_callback:
                try:
                    per_video_callback(video_path, len(state.last_goals))
                except Exception:
                    pass
        else:
            reason = _status.splitlines()[0] if _status else "失败"
            lines.append(f"✗ {name}: {reason}")
            log.info(f"    ↳ FAIL: {reason}")
    # ============ DEBUG: BATCH 结束 ============
    # 批量结束（含取消路径）重置当前视频标记：防止之后切单视频检测时
    # 残留的 batch_current_video 让历史记录误带 batch_idx/batch_total
    state.batch_current_video = None
    _batch_elapsed = time.time() - _batch_t0
    _end_time = time.strftime('%H:%M:%S')
    log.info("")
    log.info("#" * 68)
    log.info(f"[BATCH  END ] {_end_time}  |  total {_batch_elapsed/60:.1f} min")
    log.info(f"  Result: {n_ok}/{n_total} success  |  {total_goals} goals total")
    if cancelled:
        log.info(f"  Status: CANCELLED")
    log.info("#" * 68 + "\n")
    if cancelled:
        msg = f"已取消 | 已完成 {n_ok}/{n_total} 个视频 | 共 {total_goals} 个进球"
    else:
        msg = f"批量识别完成: {n_ok}/{n_total} 个视频 | 共 {total_goals} 个进球"
    return msg + "\n" + "\n".join(lines), n_ok > 0
