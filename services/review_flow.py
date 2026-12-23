# -*- coding: utf-8 -*-
"""审核流程的纯逻辑（与 UI 解耦，便于单测）。

自动切换下一视频只判断两个条件（针对保留的进球片段）：
  1. 得分已全部确认：每个 keep 片段都有得分（>0）；
  2. 人物已全部确认：每个 keep 片段都有非空人物归属。
只标了得分、只标了人物，都不切换；两个条件同时满足才切换。
未标记的待审片段和已判 × 的误报不作为阻塞条件。
"""
from __future__ import annotations


def clip_points(clip):
    try:
        return int(clip.get("points") or 0)
    except (TypeError, ValueError):
        return 0


def is_video_review_complete(clips):
    """两个条件同时满足才返回 True：保留进球得分齐全 + 人物齐全。"""
    clips = list(clips or [])
    if not clips:
        return False
    kept = [c for c in clips if c.get("mark") == "keep"]
    if not kept:
        return False
    # 条件 1：得分已全部确认
    if any(clip_points(c) <= 0 for c in kept):
        return False
    # 条件 2：人物已全部确认
    if any(not str(c.get("person") or "").strip() for c in kept):
        return False
    return True


def next_batch_video(current, batch_files, available=None):
    """按 batch_files 顺序取当前视频的下一个可用视频；不回头/不绕圈。"""
    files = list(batch_files or [])
    if not current or current not in files:
        return None
    idx = files.index(current)
    for p in files[idx + 1:]:
        if p == current:
            continue
        if available is not None and p not in available:
            continue
        return p
    return None
