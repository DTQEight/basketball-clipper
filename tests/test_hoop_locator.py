# -*- coding: utf-8 -*-
"""hoop 自动定位 / 镜头漂移重锚定 单元与集成测试。"""
import numpy as np
import pytest

import services.detection as detection
from services import hoop_locator, state
from tracker import GoalDetector

FPS = 30
OLD = (130, 80, 170, 120)
NEW = (230, 80, 270, 120)


def _base(w=320, h=240):
    return np.full((h, w, 3), 100, dtype=np.uint8)


def _ball_frame(cx, cy, radius=6):
    f = _base()
    import cv2
    cv2.circle(f, (int(cx), int(cy)), radius, (255, 255, 255), -1)
    return f


def _ball_pos(cx, cy, radius=6):
    return [(float(cx), float(cy), cx - radius, cy - radius,
             cx + radius, cy + radius, 0.9)]


class TestAggregateHoop:
    def test_consistent_boxes_use_median_and_filter_outlier(self):
        dets = [((100, 50, 140, 90), 0.9),
                ((102, 48, 142, 88), 0.8),
                ((98, 52, 138, 92), 0.7),
                ((101, 51, 141, 91), 0.6),
                ((500, 300, 560, 360), 0.95)]   # 离群误检
        box, hits = hoop_locator.aggregate_hoop_boxes(dets, min_hits=3)
        assert hits == 4
        assert box == (100, 50, 140, 90)

    def test_too_few_or_inconsistent_returns_none(self):
        assert hoop_locator.aggregate_hoop_boxes(
            [((1, 1, 20, 20), 0.9), ((2, 2, 21, 21), 0.8)], min_hits=3) is None
        # 两个聚簇各 2 帧，都凑不够 3 帧
        dets = [((10, 10, 50, 50), 0.9), ((11, 11, 51, 51), 0.9),
                ((200, 200, 250, 250), 0.9), ((201, 201, 251, 251), 0.9)]
        assert hoop_locator.aggregate_hoop_boxes(dets, min_hits=3) is None


class TestNormalizeHoopBox:
    def test_short_rim_box_expanded_to_include_net(self):
        # 12.29-1st 实测模型框（只框篮圈）应补下沿到篮网口径
        box = hoop_locator.normalize_hoop_box((1518, 163, 1627, 263))
        assert box[0] == 1518 and box[1] == 163 and box[2] == 1627
        assert box[3] == round(163 + (1627 - 1518) * hoop_locator.HOOP_MIN_ASPECT)

    def test_tall_manual_box_kept_unchanged(self):
        manual = (1517, 166, 1631, 297)
        assert hoop_locator.normalize_hoop_box(manual) == manual


class TestHoopTracker:
    def test_static_camera_no_event(self):
        tr = hoop_locator.HoopTracker(OLD)
        for i in range(5):
            assert tr.feed((131 + i, 80, 171 + i, 120), i) is None
        assert tr.pending is False
        assert tr.moves == []

    def test_box_height_semantic_difference_not_reanchor(self):
        """人工框含整张篮网（较高），模型只框篮圈（较矮）→ 不算镜头漂移。"""
        manual = (1517, 166, 1631, 297)
        tr = hoop_locator.HoopTracker(manual, confirm_hits=2)
        for i, det in enumerate([(1518, 163, 1627, 263),
                                 (1517, 170, 1628, 267),
                                 (1516, 165, 1626, 260)]):
            assert tr.feed(det, i * 30) is None
        assert tr.pending is False
        assert tr.anchor_box == manual
        assert tr.moves == []

    def test_single_outlier_pending_then_resume(self):
        tr = hoop_locator.HoopTracker(OLD)
        ev = tr.feed((350, 80, 410, 120), 10)
        assert ev is not None and ev.action == "pending"
        assert tr.pending is True
        ev = tr.feed(OLD, 40)
        assert ev is not None and ev.action == "resume"
        assert tr.pending is False
        assert tr.anchor_box == OLD

    def test_transition_boxes_reset_candidate_then_stable_reanchors(self):
        tr = hoop_locator.HoopTracker(OLD, confirm_hits=2)
        # 平移途中框每帧都在变：候选不断重置，不得误触发
        for i, box in enumerate([(170, 80, 210, 120),
                                 (220, 80, 260, 120),
                                 (270, 80, 310, 120)]):
            ev = tr.feed(box, i * 30)
            assert ev.action == "pending"
        assert tr.pending is True
        # 画面稳定后连续两次一致 → reanchor
        assert tr.feed((300, 80, 340, 120), 120).action == "pending"
        ev = tr.feed((302, 80, 342, 120), 150)
        assert ev is not None and ev.action == "reanchor"
        assert ev.previous == OLD
        assert ev.box == (301, 80, 341, 120)
        assert tr.anchor_box == ev.box
        assert tr.pending is False
        assert len(tr.moves) == 1

    def test_missing_detection_aborts_pending(self):
        tr = hoop_locator.HoopTracker(OLD, confirm_hits=2, max_miss=2)
        tr.feed((230, 80, 270, 120), 0)
        assert tr.pending is True
        assert tr.feed(None, 30) is None
        ev = tr.feed(None, 60)
        assert ev is not None and ev.action == "resume"
        assert tr.pending is False
        assert tr.anchor_box == OLD


class TestDetectorReanchor:
    def test_reanchor_moves_hoop_and_resets_state(self):
        det = GoalDetector(
            hoop_box=OLD, baseline_frame=_base(), min_gap_sec=3.0,
            diff_threshold=25, min_blob_area=20, search_margin=60,
            loose_mode=True, yolo_confirm=True, rolling_baseline_sec=0,
            min_circularity=0.35, min_in_hoop_frames=2,
            auto_threshold=False, fps=FPS)
        # 先在旧位置喂几帧球，制造状态机残留
        for i, cy in enumerate([40, 40, 100]):
            det.feed(_ball_pos(150, cy), i, FPS, frame=_ball_frame(150, cy))
        assert det.blob_above_hoop or det.blob_in_hoop_frames > 0

        det.reanchor(NEW, frame=_base(), frame_idx=500)
        assert (det.hoop_x1, det.hoop_y1, det.hoop_x2, det.hoop_y2) == NEW
        assert det.search_x1 == NEW[0] - 60
        assert det.blob_above_hoop is False
        assert det.blob_in_hoop_frames == 0
        assert det.blob_history == det.blob_history.__class__(maxlen=30)
        assert det.diag["hoop_reanchor"] == 1
        assert det.last_baseline_frame_idx == 500

        # 新位置喂球可以正常进球
        goals = []
        for i, cy in enumerate([40, 40, 100, 100, 100]):
            g = det.feed(_ball_pos(250, cy), 501 + i, FPS,
                         frame=_ball_frame(250, cy))
            if g is not None:
                goals.append(g)
        assert len(goals) == 1

    def test_state_roundtrip_preserves_reanchored_hoop(self):
        det = GoalDetector(
            hoop_box=OLD, baseline_frame=_base(), min_gap_sec=3.0,
            diff_threshold=25, min_blob_area=20, search_margin=60,
            loose_mode=True, yolo_confirm=False, rolling_baseline_sec=0,
            auto_threshold=False, fps=FPS)
        det.reanchor(NEW, frame=_base(), frame_idx=500)
        st = det.get_state()
        assert st["hoop_box"] == list(NEW)

        det2 = GoalDetector(
            hoop_box=OLD, baseline_frame=_base(), min_gap_sec=3.0,
            diff_threshold=25, min_blob_area=20, search_margin=60,
            loose_mode=True, yolo_confirm=False, rolling_baseline_sec=0,
            auto_threshold=False, fps=FPS)
        det2.set_state(st)
        assert (det2.hoop_x1, det2.hoop_y1, det2.hoop_x2, det2.hoop_y2) == NEW
        assert det2.search_x1 == NEW[0] - 60
        assert det2.baseline_gray is not None
        assert det2.baseline_gray.shape == det.baseline_gray.shape


class _FakeReader:
    """按预生成帧序列回放；帧左上角像素写入帧号供 fake hoop detector 判断。"""

    def __init__(self, path):
        self.path = path
        self.total = 120
        self.fps = float(FPS)
        self.decode_errors = 0
        self.frames = []
        for i in range(self.total):
            f = _base()
            # 用左上角像素 0/1 表示镜头是否已平移
            f[0, 0, 0] = 0 if i < 60 else 1
            self.frames.append(f)

    def iter_frames(self, start=0, end=None, batch=1):
        if end is None:
            end = self.total
        batch = max(1, int(batch))
        for i in range(start, end):
            if (i - start) % batch == 0:
                yield i, self.frames[i]

    def close(self):
        pass


class _FakeBallResult:
    boxes = None


class _FakeBallModel:
    def predict(self, *a, **k):
        return [_FakeBallResult()]


def _snapshot_state():
    return {
        "video_state": dict(state.video_state),
        "calib": dict(state.calib),
        "sessions": dict(state.sessions),
        "last_goals": list(state.last_goals),
        "last_clips": list(state.last_goal_clips),
        "batch_current": state.batch_current_video,
        "cancel_set": state.cancel_event.is_set(),
    }


def _restore_state(snap):
    state.video_state.clear()
    state.video_state.update(snap["video_state"])
    state.calib.clear()
    state.calib.update(snap["calib"])
    state.sessions.clear()
    state.sessions.update(snap["sessions"])
    state.last_goals.clear()
    state.last_goals.extend(snap["last_goals"])
    state.last_goal_clips.clear()
    state.last_goal_clips.extend(snap["last_clips"])
    state.batch_current_video = snap["batch_current"]
    state.cancel_event.clear()
    if snap["cancel_set"]:
        state.cancel_event.set()


class TestRunDetectDriftIntegration:
    def test_loop_reanchors_once_when_hoop_moves(self, monkeypatch):
        snap = _snapshot_state()
        vp = "/v/hoop_drift_test.mp4"
        try:
            state.sessions.pop(vp, None)
            state.video_state.update(path=vp, total=120, fps=float(FPS),
                                     current_frame=0, width=320, height=240,
                                     codec="h264")
            state.calib.update(hoop=OLD, baseline_frame=_base(),
                               baseline_idx=0, clicks=[])
            state.cancel_event.clear()
            state.batch_current_video = None
            state.batch_files = []

            monkeypatch.setattr(detection, "get_device", lambda: "cuda:0")
            monkeypatch.setattr(detection, "VideoReader", _FakeReader)
            monkeypatch.setattr(detection, "get_ball_model",
                                lambda: (_FakeBallModel(), "fake_ball.pt"))
            monkeypatch.setattr(detection, "get_ball_class_ids",
                                lambda model, weights_path="": [0])
            monkeypatch.setattr(hoop_locator, "get_hoop_model",
                                lambda: (object(), "fake_hoop.pt"))

            def _fake_detect(model, frame, **kw):
                return (OLD, 0.9) if int(frame[0, 0, 0]) == 0 else (NEW, 0.9)

            monkeypatch.setattr(hoop_locator, "detect_hoop", _fake_detect)

            status, ok = detection.run_detect(
                0, 120, 0.3, 3.0, auto_threshold=False, task_token=0,
                auto_hoop=True)
            assert ok is True
            segs = state.session_for(vp, create=False).get("hoop_segments") or []
            assert len(segs) == 1
            assert tuple(segs[0]["previous"]) == OLD
            assert tuple(segs[0]["hoop"]) == NEW
            assert "自动重设篮筐位置 1 次" in status
        finally:
            _restore_state(snap)

    def test_initial_auto_calibration_when_no_manual_hoop(self, monkeypatch):
        snap = _snapshot_state()
        vp = "/v/hoop_auto_init_test.mp4"
        try:
            state.sessions.pop(vp, None)
            state.video_state.update(path=vp, total=120, fps=float(FPS),
                                     current_frame=0, width=320, height=240,
                                     codec="h264")
            state.calib.update(hoop=None, baseline_frame=None,
                               baseline_idx=-1, clicks=[])
            state.cancel_event.clear()
            state.batch_current_video = None
            state.batch_files = []

            monkeypatch.setattr(detection, "get_device", lambda: "cuda:0")
            monkeypatch.setattr(detection, "VideoReader", _FakeReader)
            monkeypatch.setattr(detection, "read_frame",
                                lambda *a, **k: _base())
            monkeypatch.setattr(detection, "get_ball_model",
                                lambda: (_FakeBallModel(), "fake_ball.pt"))
            monkeypatch.setattr(detection, "get_ball_class_ids",
                                lambda model, weights_path="": [0])
            monkeypatch.setattr(hoop_locator, "get_hoop_model",
                                lambda: (None, ""))
            monkeypatch.setattr(
                hoop_locator, "auto_locate_hoop",
                lambda *a, **k: {"hoop": list(OLD), "baseline_idx": 5,
                                 "hits": 6, "confidence": 0.9})

            status, ok = detection.run_detect(
                0, 120, 0.3, 3.0, auto_threshold=False, task_token=0,
                auto_hoop=True)
            assert ok is True
            assert state.calib["hoop"] == OLD
            assert state.calib["baseline_idx"] == 5
            assert state.calib["baseline_frame"] is not None
        finally:
            _restore_state(snap)


class TestAutoCalibrateEndpoint:
    def test_auto_calibrate_updates_state_and_returns_preview(
            self, monkeypatch, tmp_path):
        snap = _snapshot_state()
        vp_file = tmp_path / "hoop_auto_btn.mp4"
        vp_file.write_bytes(b"x")
        vp = str(vp_file)
        try:
            state.video_state.update(path=vp, total=300, fps=float(FPS),
                                     current_frame=0, width=320, height=240,
                                     codec="h264")
            state.calib.update(hoop=None, baseline_frame=None,
                               baseline_idx=-1, clicks=[])
            monkeypatch.setattr(detection, "get_device", lambda: "cuda:0")
            monkeypatch.setattr(detection, "read_frame",
                                lambda *a, **k: _base())
            monkeypatch.setattr(
                hoop_locator, "auto_locate_hoop",
                lambda *a, **k: {"hoop": list(OLD), "baseline_idx": 9,
                                 "hits": 8, "confidence": 0.88})
            frame, status = detection.auto_calibrate_hoop(vp)
            assert frame is not None
            assert state.calib["hoop"] == OLD
            assert state.calib["baseline_idx"] == 9
            assert state.calib["baseline_frame"] is not None
            assert "自动标定完成" in status
        finally:
            _restore_state(snap)


class TestBatchAutoCalibration:
    def test_batch_auto_locks_hoop_for_uncalibrated_video(self, monkeypatch):
        snap = _snapshot_state()
        vp = "/v/hoop_batch_uncal.mp4"
        old_batch = (state.batch_files, state.batch_calibs,
                     state.batch_selected)
        try:
            state.batch_files = [vp]
            state.batch_calibs = {}
            state.batch_selected = {vp}
            state.batch_current_video = None
            state.cancel_event.clear()
            called = []

            monkeypatch.setattr(
                detection, "get_video_info",
                lambda _p: {"total": 300, "fps": 30.0, "codec": "h264",
                            "width": 320, "height": 240})
            monkeypatch.setattr(detection, "read_frame",
                                lambda *a, **k: _base())
            monkeypatch.setattr(detection, "get_device", lambda: "cuda:0")
            monkeypatch.setattr(
                hoop_locator, "auto_locate_hoop",
                lambda *a, **k: {"hoop": list(OLD), "baseline_idx": 7,
                                 "hits": 5, "confidence": 0.9})

            def _fake_run_detect(*_a, **_kw):
                called.append(state.video_state["path"])
                state.last_goals = [1.0]
                return "ok", True

            monkeypatch.setattr(detection, "run_detect", _fake_run_detect)
            monkeypatch.setattr(state, "upsert_batch_calib",
                                lambda *a, **k: True)

            status, ok = detection.run_batch_detect(0, 0, 0.2, 2.0)
            assert ok is True
            assert called == [vp]
            assert state.batch_calibs[vp] == {
                "hoop": OLD, "baseline_idx": 7}
            assert "1/1" in status
        finally:
            (state.batch_files, state.batch_calibs,
             state.batch_selected) = old_batch
            _restore_state(snap)
