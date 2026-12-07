"""Stage 21: SQPNP head-pose solver with explicit depth validation."""
import math

import cv2
import numpy as np
import pytest

import app.video.mediapipe_processor as mp_mod
from app.video.mediapipe_processor import (
    POSE_LANDMARK_IDX,
    POSE_STATUS_NON_FINITE,
    POSE_STATUS_NON_POSITIVE_DEPTH,
    POSE_STATUS_OK,
    POSE_STATUS_SOLVER_FAILED,
    LandmarkFrameFeatures,
    MediaPipeProcessor,
    _MODEL_3D_POINTS,
    classify_pose_solution,
)
from app.video.features import VIDEO_FEATURES, build_feature_vector, _is_valid_rotation_matrix
from app.video.session import SessionData

W, H = 640, 480


def _make_pts(rvec, tvec):
    K = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1.0]])
    img, _ = cv2.projectPoints(_MODEL_3D_POINTS, rvec, tvec, K, np.zeros((4, 1)))
    pts = np.zeros((478, 3), dtype=np.float64)
    for idx, p in zip(POSE_LANDMARK_IDX.values(), img.reshape(-1, 2)):
        pts[idx, :2] = p
    return pts


def _frontal_pts(yaw_deg=0.0):
    a = np.deg2rad(yaw_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    R = Ry @ np.diag([1.0, -1.0, -1.0])
    rvec, _ = cv2.Rodrigues(R)
    return _make_pts(rvec, np.array([[0.0], [0.0], [600.0]])), R


def _proc():
    return MediaPipeProcessor.__new__(MediaPipeProcessor)  # no MediaPipe init needed


def test_sqpnp_flag_is_used(monkeypatch):
    seen = {}
    real = cv2.solvePnP

    def spy(*a, **k):
        seen["flags"] = k.get("flags")
        return real(*a, **k)

    monkeypatch.setattr(mp_mod.cv2, "solvePnP", spy)
    pts, _ = _frontal_pts()
    _proc().extract_head_pose_with_rotation(pts, W, H)
    assert seen["flags"] == cv2.SOLVEPNP_SQPNP


def test_frontal_pose_positive_depth_and_valid_rotation():
    pts, R_true = _frontal_pts()
    p = _proc()
    yaw, pitch, roll, R = p.extract_head_pose_with_rotation(pts, W, H)
    assert p.last_pose_status == POSE_STATUS_OK
    assert R is not None and R.shape == (3, 3)
    assert np.all(np.isfinite(R)) and _is_valid_rotation_matrix(R)
    assert np.allclose(R, R_true, atol=1e-3)
    # depth of the recovered pose is positive
    rvec, _ = cv2.Rodrigues(R)
    ok, rv, tv = cv2.solvePnP(_MODEL_3D_POINTS, pts[list(POSE_LANDMARK_IDX.values()), :2],
                              np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1.0]]), np.zeros((4, 1)),
                              flags=cv2.SOLVEPNP_SQPNP)
    assert ok and float(np.asarray(tv).reshape(-1)[2]) > 0
    assert all(math.isfinite(v) for v in (yaw, pitch, roll))


def test_turned_pose_remains_valid():
    pts, R_true = _frontal_pts(yaw_deg=35.0)
    _, _, _, R = _proc().extract_head_pose_with_rotation(pts, W, H)
    assert np.allclose(R, R_true, atol=1e-2)


@pytest.mark.parametrize("tz,expected", [(-5.0, POSE_STATUS_NON_POSITIVE_DEPTH),
                                         (0.0, POSE_STATUS_NON_POSITIVE_DEPTH),
                                         (1.0, POSE_STATUS_OK)])
def test_depth_classification(tz, expected):
    rvec = np.zeros((3, 1)); tvec = np.array([[0.0], [0.0], [tz]])
    assert classify_pose_solution(True, rvec, tvec) == expected


def test_solver_failure_and_non_finite_flagged():
    assert classify_pose_solution(False, None, None) == POSE_STATUS_SOLVER_FAILED
    assert classify_pose_solution(True, np.zeros((3, 1)), np.array([[0.0], [0.0], [np.nan]])) == POSE_STATUS_NON_FINITE


def test_negative_depth_solution_returns_none_and_is_flagged(monkeypatch):
    monkeypatch.setattr(mp_mod.cv2, "solvePnP",
                        lambda *a, **k: (True, np.zeros((3, 1)), np.array([[0.0], [0.0], [-100.0]])))
    pts, _ = _frontal_pts()
    p = _proc()
    out = p.extract_head_pose_with_rotation(pts, W, H)
    assert out == (None, None, None, None)
    assert p.last_pose_status == POSE_STATUS_NON_POSITIVE_DEPTH


def test_solver_failure_returns_none(monkeypatch):
    monkeypatch.setattr(mp_mod.cv2, "solvePnP", lambda *a, **k: (False, None, None))
    pts, _ = _frontal_pts()
    p = _proc()
    assert p.extract_head_pose_with_rotation(pts, W, H) == (None, None, None, None)
    assert p.last_pose_status == POSE_STATUS_SOLVER_FAILED


def test_legacy_extract_head_pose_interface_unchanged():
    pts, _ = _frontal_pts()
    out = _proc().extract_head_pose(pts, W, H)
    assert len(out) == 3 and all(isinstance(v, float) for v in out)


def _good(yaw=1.0, R=None):
    return LandmarkFrameFeatures(
        face_detected=True, num_faces=1, ear=0.3, eye_closed=False, yaw=yaw, pitch=-170.0, roll=0.0,
        rotation_matrix=R if R is not None else np.diag([1.0, -1.0, -1.0]), pose_status="ok",
        overall_movement=0.1, mouth_movement=0.1, eyebrow_movement=0.1)


def _bad_depth():
    return LandmarkFrameFeatures(
        face_detected=True, num_faces=1, ear=0.3, eye_closed=False, yaw=None, pitch=None, roll=None,
        rotation_matrix=None, pose_status=POSE_STATUS_NON_POSITIVE_DEPTH,
        overall_movement=0.1, mouth_movement=0.1, eyebrow_movement=0.1)


def test_invalid_pose_is_flagged_not_replaced_and_indices_align():
    s = SessionData()
    t = 0.0
    for _ in range(3):
        s.record_landmark_result(t, _good()); t += 1
    for _ in range(2):
        s.record_landmark_result(t, _bad_depth()); t += 1   # EAR still recorded, pose rejected
    for _ in range(2):
        s.record_landmark_result(t, _good()); t += 1
    assert len(s.yaw) == len(s.rotation_matrices) == 5      # no replacement values inserted
    assert s.pose_invalid_frames == 2
    assert s.pose_invalid_reasons == {POSE_STATUS_NON_POSITIVE_DEPTH: 2}
    assert s.pose_discontinuity_indices == [3]              # pose-sample space (3 samples before the gap)
    assert s.discontinuity_indices == []                    # EAR series unaffected (7 samples, no gap)
    assert len(s.ear) == 7
    assert all(0 < i < len(s.yaw) for i in s.pose_discontinuity_indices)


def test_feature_vector_still_47_complete_and_finite_with_invalid_pose_frames():
    s = SessionData()
    t = 0.0
    for kind in ["g", "g", "b", "g", "g"]:
        s.record_landmark_result(t, _good() if kind == "g" else _bad_depth()); t += 1
    feats = build_feature_vector(s)
    assert len(feats) == 47 and set(feats) == set(VIDEO_FEATURES)
    assert all(math.isfinite(v) for v in feats.values())
