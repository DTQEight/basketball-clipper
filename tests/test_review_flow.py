# -*- coding: utf-8 -*-
"""批量审核：得分+人物全部确认后自动切下一视频的逻辑测试。"""
from services import review_flow


def _clip(mark="keep", points=2, person="小罗"):
    return {"mark": mark, "points": points, "person": person}


def test_complete_requires_all_kept_have_points_and_person():
    assert review_flow.is_video_review_complete(
        [_clip(points=2, person="小罗"), _clip(points=3, person="智"),
         _clip(mark="reject", points=None, person=None)])
    # 只标了得分，没标人物 → 不切换
    assert not review_flow.is_video_review_complete(
        [_clip(points=2, person="小罗"), _clip(points=3, person=None)])
    # 只标了人物，没标得分 → 不切换
    assert not review_flow.is_video_review_complete(
        [_clip(points=2, person="小罗"), _clip(points=0, person="智")])
    # 还有未审核完的片段 → 即使当前保留进球已齐也不能切走
    assert not review_flow.is_video_review_complete(
        [_clip(points=2, person="小罗"), _clip(mark=None, points=None, person=None)])
    assert not review_flow.is_video_review_complete(
        [_clip(points=2, person="小罗"),
         _clip(points=2, person="小罗"),
         _clip(mark=None, points=None, person=None)])
    # 没有保留片段 / 空列表 → 不自动切
    assert not review_flow.is_video_review_complete(
        [_clip(mark="reject", points=None, person=None)])
    assert not review_flow.is_video_review_complete([])


def test_next_batch_video_respects_order_and_availability():
    files = ["a.mp4", "b.mp4", "c.mp4"]
    assert review_flow.next_batch_video("a.mp4", files) == "b.mp4"
    assert review_flow.next_batch_video("b.mp4", files) == "c.mp4"
    # 最后一个不回卷
    assert review_flow.next_batch_video("c.mp4", files) is None
    # 不在批量列表里的单视频不切换
    assert review_flow.next_batch_video("x.mp4", files) is None
    # 只切到已完成/可用的下一个
    assert review_flow.next_batch_video(
        "a.mp4", files, available={"a.mp4", "c.mp4"}) == "c.mp4"
    assert review_flow.next_batch_video(
        "b.mp4", files, available={"a.mp4", "b.mp4"}) is None
