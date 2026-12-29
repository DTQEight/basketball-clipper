# -*- coding: utf-8 -*-
"""审核流程的纯逻辑（与 UI 解耦，便于单测）。

自动切换下一视频的前提：当前视频已经审核完（没有未判定的待审片段），
并在保留（keep）的进球上同时满足两个条件：
  1. 得分已全部确认：每个 keep 片段都有得分（>0）；
  2. 人物已全部确认：每个 keep 片段都有非空人物归属。
只标了得分、只标了人物，或还有片段没审核，都不切换。
"""
from __future__ import annotations


def clip_points(clip):
    try:
        return int(clip.get("points") or 0)
    except (TypeError, ValueError):
        return 0


def is_video_review_complete(clips):
    """整场审核完成返回 True：无待审片段 + 保留进球得分齐全 + 人物齐全。"""
    clips = list(clips or [])
    if not clips:
        return False
    # 还有未判定的待审片段 → 本场未审核完，不能自动切走
    if any(c.get("mark") not in ("keep", "reject") for c in clips):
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
