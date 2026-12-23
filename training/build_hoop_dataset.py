# -*- coding: utf-8 -*-
"""用历史人工标定构建单类 hoop 检测数据集。

思路：
  · 历史 JSON 里的 hoop + baseline_idx 是人工框选时留下的可靠标注；
  · 在 baseline_idx 前后若干秒抽帧，这些帧机位与标定时一致，可直接把 hoop 框
    作为 YOLO 标签（单类 0=hoop，口径与现有“篮筐+篮网”标定框一致）；
  · 按视频划分 train/val，避免同视频相邻帧泄漏到验证集；
  · 默认排除 2026.12.23-4th 作为后续镜头平移回归测试视频。

用法：
  env\\Scripts\\python.exe training\\build_hoop_dataset.py
产物：
  training/hoop_data/{images,labels}/{train,val}
  training/hoop_data/data.yaml
  training/hoop_data/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from video_io import VideoReader  # noqa: E402

DEFAULT_HISTORY_DIRS = [
    r"D:\Program Files\Basketball Clipper\cache\history",
    str(PROJECT_ROOT / "cache" / "history"),
]
_HISTORY_RE = re.compile(r"__[0-9a-f]{8}\.json$")


def _valid_box(hoop, w, h):
    try:
        x1, y1, x2, y2 = [int(round(float(v))) for v in hoop]
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    bw, bh = x2 - x1, y2 - y1
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return None
    if bw < 24 or bh < 24:
        return None
    if bw > w * 0.5 or bh > h * 0.5:
        return None
    return x1, y1, x2, y2


def load_records(history_dirs, excludes):
    """读取历史标定，按 video 去重（靠前目录优先），返回有效记录列表。"""
    records = {}
    for d in history_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            if not _HISTORY_RE.search(p.name):
                continue
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            video = r.get("video")
            hoop = r.get("hoop")
            base = r.get("baseline_idx")
            if not video or not hoop or len(hoop) != 4:
                continue
            if any(ex and ex in video for ex in excludes):
                continue
            if base is None or int(base) < 0:
                continue
            if video in records:
                continue  # 前面的目录优先（D 盘运行态历史更新）
            records[video] = {
                "video": video,
                "hoop": list(hoop),
                "baseline_idx": int(base),
            }
    return list(records.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT_ROOT / "training" / "hoop_data"))
    ap.add_argument("--history-dirs", default="|".join(DEFAULT_HISTORY_DIRS))
    ap.add_argument("--offsets", default="-1.0,-0.5,0.0,0.5,1.0",
                    help="baseline_idx 前后抽帧偏移（秒）")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", default="2026.12.23-4th",
                    help="排除的视频关键字，逗号分隔；用于留出回归测试")
    ap.add_argument("--max-videos", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    img_dirs = {s: out_dir / "images" / s for s in ("train", "val")}
    lbl_dirs = {s: out_dir / "labels" / s for s in ("train", "val")}
    for d in list(img_dirs.values()) + list(lbl_dirs.values()):
        d.mkdir(parents=True, exist_ok=True)

    offsets_sec = [float(x) for x in args.offsets.split(",") if x.strip()]
    excludes = [x.strip() for x in args.exclude.split(",") if x.strip()]
    history_dirs = [x for x in args.history_dirs.split("|") if x]
    records = load_records(history_dirs, excludes)
    records = [r for r in records if Path(r["video"]).exists()]
    if args.max_videos and len(records) > args.max_videos:
        random.Random(args.seed).shuffle(records)
        records = records[:args.max_videos]
    if not records:
        raise SystemExit("没有找到可用的历史标定记录")

    rng = random.Random(args.seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    n_val = max(1, int(round(len(records) * args.val_ratio)))
    val_ids = set(order[:n_val])
    splits = {i: ("val" if i in val_ids else "train") for i in range(len(records))}

    manifest_path = out_dir / "manifest.jsonl"
    n_saved = 0
    n_failed_videos = 0
    t0 = time.time()
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for ri, rec in enumerate(records):
            split = splits[ri]
            video = rec["video"]
            hoop = rec["hoop"]
            base = rec["baseline_idx"]
            stem_prefix = f"v{ri:03d}"
            try:
                reader = VideoReader(video, single_thread=True)
            except Exception as e:
                print(f"[SKIP] 无法打开 {video}: {e}", flush=True)
                n_failed_videos += 1
                continue
            try:
                fps = float(reader.fps or 30.0)
                total = int(reader.total or 0)
                if total <= 0:
                    n_failed_videos += 1
                    continue
                base = min(max(0, base), total - 1)
                targets = {}
                for sec in offsets_sec:
                    fi = base + int(round(sec * fps))
                    if 0 <= fi < total:
                        targets.setdefault(fi, sec)
                if not targets:
                    continue
                start = max(0, min(targets))
                end = min(total, max(targets) + 1)
                got = 0
                for fidx, frame in reader.iter_frames(start=start, end=end, batch=1):
                    if fidx not in targets:
                        continue
                    h, w = frame.shape[:2]
                    box = _valid_box(hoop, w, h)
                    if box is None:
                        print(f"[SKIP-BOX] {video} box={hoop} frame={w}x{h}",
                              flush=True)
                        break
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
                    bw, bh = (x2 - x1) / w, (y2 - y1) / h
                    sec = targets[fidx]
                    stem = f"{stem_prefix}_b{base}_o{sec:+.1f}"
                    img_path = img_dirs[split] / f"{stem}.jpg"
                    lbl_path = lbl_dirs[split] / f"{stem}.txt"
                    cv2.imwrite(str(img_path), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    lbl_path.write_text(
                        f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
                        encoding="utf-8")
                    mf.write(json.dumps({
                        "image": str(img_path.relative_to(out_dir)).replace("\\", "/"),
                        "label": str(lbl_path.relative_to(out_dir)).replace("\\", "/"),
                        "split": split,
                        "video": video,
                        "frame": int(fidx),
                        "baseline_idx": base,
                        "offset_sec": sec,
                        "hoop": [x1, y1, x2, y2],
                        "frame_wh": [w, h],
                    }, ensure_ascii=False) + "\n")
                    n_saved += 1
                    got += 1
                print(f"[{ri + 1}/{len(records)}] {split} {stem_prefix} "
                      f"base={base} saved={got} {Path(video).name}", flush=True)
            except Exception as e:
                print(f"[WARN] {video}: {e}", flush=True)
                n_failed_videos += 1
            finally:
                try:
                    reader.close()
                except Exception:
                    pass

    if n_saved == 0:
        raise SystemExit("未生成任何样本，请检查历史记录与视频路径")

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "path: " + str(out_dir).replace("\\", "/") + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: hoop\n",
        encoding="utf-8")
    n_train = sum(1 for _ in img_dirs["train"].glob("*.jpg"))
    n_val = sum(1 for _ in img_dirs["val"].glob("*.jpg"))
    print(f"DONE saved={n_saved} train={n_train} val={n_val} "
          f"videos={len(records)} failed={n_failed_videos} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)
    print("data.yaml:", data_yaml, flush=True)


if __name__ == "__main__":
    main()
