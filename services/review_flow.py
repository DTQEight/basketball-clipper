# -*- coding: utf-8 -*-
"""审核流程的纯逻辑（与 UI 解耦，便于单测）。

自动切换下一视频的完成口径：
  · 所有片段都已人工/AI 判定为 keep 或 reject（没有未决定的待审片段）；
  · 至少有一个 keep 片段；
  · 每个 keep 片段都同时有得分（>0）和人物归属；
  · 只标了得分、只标了人物、或还有待审片段，都不算完成。
"""
from __future__ import annotations


def clip_points(clip):
    try:
        return int(clip.get("points") or 0)
    except (TypeError, ValueError):
        return 0


def is_video_review_complete(clips):
    """当前视频是否已完成得分+人物确认（可自动切下一视频）。"""
    clips = list(clips or [])
    if not clips:
        return False
    kept = []
    for c in clips:
        mark = c.get("mark")
        if mark not in ("keep", "reject"):
            return False  # 还有未判定片段
        if mark == "keep":
            kept.append(c)
    if not kept:
        return False
    for c in kept:
        if clip_points(c) <= 0:
            return False
        if not str(c.get("person") or "").strip():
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
