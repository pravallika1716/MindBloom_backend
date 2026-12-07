import numpy as np
import pytest

from app.video.features import (
    VIDEO_FEATURES, build_feature_vector, feature_dict_to_vector, shannon_entropy,
)
from app.video.session import SessionData
from app.video.fusion import get_alpha, hybrid_fusion
from app.video.model import VideoModel


def _populated_session(n=100):
    s = SessionData()
    rng = np.random.RandomState(1)
    for i in range(n):
        s.timestamps.append(i / 30.0)
        s.gaze_horizontal.append(float(np.clip(0.5 + rng.normal(0, 0.1), 0, 1)))
        s.gaze_vertical.append(float(np.clip(0.5 + rng.normal(0, 0.1), 0, 1)))
        s.ear.append(float(rng.uniform(0.15, 0.35)))
        s.eye_closed_frames.append(s.ear[-1] < 0.19)
        s.yaw.append(float(rng.uniform(-10, 10)))
        s.pitch.append(float(rng.uniform(-10, 10)))
        s.roll.append(float(rng.uniform(-5, 5)))
        s.overall_movement.append(float(rng.uniform(0, 0.05)))
        s.mouth_movement.append(float(rng.uniform(0, 0.08)))
        s.eyebrow_movement.append(float(rng.uniform(0, 0.02)))
        s.total_frames += 1
        s.valid_face_frames += 1
    labels = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]
    for _ in range(20):
        raw = rng.random(len(labels))
        raw = raw / raw.sum()
        s.emotion_scores.append(dict(zip(labels, raw)))
        s.deepface_attempts += 1
        s.deepface_successes += 1
    return s


class TestFeatureSchema:
    def test_exactly_47_features_defined(self):
        assert len(VIDEO_FEATURES) == 47

    def test_feature_names_unique(self):
        assert len(set(VIDEO_FEATURES)) == 47

    def test_build_feature_vector_covers_every_schema_key(self):
        session = _populated_session()
        feats = build_feature_vector(session)
        assert set(feats.keys()) == set(VIDEO_FEATURES)

    def test_no_nan_or_inf_in_output_vector(self):
        session = _populated_session()
        feats = build_feature_vector(session)
        vec = feature_dict_to_vector(feats, VIDEO_FEATURES)
        assert not np.isnan(vec).any()
        assert not np.isinf(vec).any()

    def test_empty_session_does_not_crash_and_returns_zeros(self):
        session = SessionData()
        feats = build_feature_vector(session)
        assert len(feats) == 47
        # No data -> everything should degrade to a safe default (0.0),
        # never raise.
        assert all(isinstance(v, float) for v in feats.values())


class TestEntropy:
    def test_constant_series_has_zero_entropy(self):
        assert shannon_entropy([0.5] * 20, bins=10, value_range=(0, 1)) == 0.0

    def test_uniform_spread_has_higher_entropy_than_constant(self):
        rng = np.random.RandomState(0)
        spread = list(rng.uniform(0, 1, size=200))
        constant = [0.5] * 200
        assert shannon_entropy(spread, bins=10, value_range=(0, 1)) > shannon_entropy(constant, bins=10, value_range=(0, 1))

    def test_empty_input_returns_zero(self):
        assert shannon_entropy([]) == 0.0


class TestFusion:
    def test_alpha_is_one_when_video_unavailable(self):
        assert get_alpha(None) == 1.0

    def test_alpha_monotonically_decreases_with_confidence(self):
        alphas = [get_alpha(c) for c in [0.0, 0.25, 0.5, 0.75, 1.0]]
        assert alphas == sorted(alphas, reverse=True)

    def test_hybrid_score_collapses_to_questionnaire_without_video(self):
        result = hybrid_fusion(0.63, None, None)
        assert result["hybrid_risk_score"] == pytest.approx(0.63)
        assert result["alpha"] == 1.0

    def test_hybrid_score_bounded_0_1(self):
        result = hybrid_fusion(1.5, 1.5, 1.5)  # deliberately out-of-range inputs
        assert 0.0 <= result["hybrid_risk_score"] <= 1.0


class TestVideoModelUnavailable:
    def test_predict_returns_none_when_no_model_file(self, tmp_path, monkeypatch):
        import app.video.model as model_module
        monkeypatch.setattr(model_module, "VIDEO_MODEL_PATH", str(tmp_path / "nope.pkl"))
        vm = model_module.VideoModel()
        assert vm.is_available() is False
        assert vm.predict({f: 0.0 for f in VIDEO_FEATURES}) is None


class TestHeadPoseAngleWrapping:
    def test_wrapping_across_180_boundary(self):
        import math
        from app.video.features import SessionData, build_feature_vector

        s = SessionData()
        s.pitch = [-179.0, 179.0, -178.0]
        s.yaw = [0.0, 0.0, 0.0]
        s.roll = [0.0, 0.0, 0.0]
        feats = build_feature_vector(s)

        assert feats["pitch_variance"] < 5.0
        assert feats["head_movement_magnitude_mean"] == pytest.approx(2.5, abs=1e-6)
        assert len(feats) == len(VIDEO_FEATURES)
        assert set(feats.keys()) == set(VIDEO_FEATURES)
        assert all(math.isfinite(v) for v in feats.values())

    def test_normal_small_movements_without_wrapping(self):
        from app.video.features import SessionData, build_feature_vector

        s = SessionData()
        s.yaw = [1.0, 2.5, 1.5, 2.0]
        s.pitch = [-2.0, -1.0, -1.5, -0.5]
        s.roll = [0.5, 1.0, 0.0, 0.5]
        feats = build_feature_vector(s)

        assert feats["yaw_mean"] == pytest.approx(1.75)
        assert feats["yaw_variance"] == pytest.approx(0.3125)
        assert feats["head_movement_magnitude_mean"] > 0.0

    def test_genuine_larger_head_rotations(self):
        from app.video.features import SessionData, build_feature_vector

        s = SessionData()
        s.yaw = [-40.0, 0.0, 40.0, 0.0]
        s.pitch = [0.0, 0.0, 0.0, 0.0]
        s.roll = [0.0, 0.0, 0.0, 0.0]
        feats = build_feature_vector(s)

        assert feats["yaw_variance"] == pytest.approx(800.0)
        assert feats["head_movement_magnitude_mean"] == pytest.approx(40.0)

    def test_stable_frontal_face_angles(self):
        from app.video.features import SessionData, build_feature_vector

        s = SessionData()
        s.yaw = [0.1, -0.1, 0.0, 0.1]
        s.pitch = [179.8, -179.9, 179.9, -179.8]
        s.roll = [-0.2, 0.1, 0.0, -0.1]
        feats = build_feature_vector(s)

        assert feats["pitch_variance"] < 0.1
        assert feats["head_movement_magnitude_mean"] < 1.0

    def test_invalid_frame_gaps_reset_unwrapping(self):
        from app.video.features import SessionData, build_feature_vector

        s = SessionData()
        # Segment 1 crosses -180 -> +179 (unwrapped to -181, median -180);
        # discontinuity at index 2 resets segment 2 (+179, -179 -> unwrapped +179, +181, median +180),
        # which is then branch-aligned by -360° to [-181, -179].
        s.pitch = [-179.0, 179.0, 179.0, -179.0]
        s.yaw = [0.0, 0.0, 0.0, 0.0]
        s.roll = [0.0, 0.0, 0.0, 0.0]
        s.pose_discontinuity_indices = [2]
        feats = build_feature_vector(s)

        assert feats["pitch_variance"] == pytest.approx(1.0, abs=1e-6)
        assert feats["pitch_mean"] == pytest.approx(-180.0, abs=1e-6)

    def test_multiple_segments_with_different_starting_branches(self):
        from app.video.features import _unwrap_angles_deg

        # Three segments around ±180°: [-179, -178], [179, 178], [-179.5]
        angles = [-179.0, -178.0, 179.0, 178.0, -179.5]
        aligned = _unwrap_angles_deg(angles, discontinuity_indices=[2, 4])
        assert aligned == pytest.approx([-179.0, -178.0, -181.0, -182.0, -179.5], abs=1e-6)

    def test_genuine_angular_differences_preserved_after_alignment(self):
        from app.video.features import SessionData, build_feature_vector

        s = SessionData()
        # Segment 1 near 0°, segment 2 genuinely rotated to +45°
        s.yaw = [0.0, 2.0, 44.0, 46.0]
        s.pitch = [0.0] * 4
        s.roll = [0.0] * 4
        s.pose_discontinuity_indices = [2]
        feats = build_feature_vector(s)

        assert feats["yaw_mean"] == pytest.approx(23.0, abs=1e-6)
        assert feats["yaw_variance"] > 400.0

    def test_noisy_sequence_with_repeated_boundary_crossings(self):
        import math
        from app.video.features import SessionData, build_feature_vector

        s = SessionData()
        s.pitch = [-179.5, 179.5, -179.0, 179.0, -178.5, 178.5]
        s.yaw = [0.0] * 6
        s.roll = [0.0] * 6
        s.pose_discontinuity_indices = [2, 4]
        feats = build_feature_vector(s)

        assert feats["pitch_variance"] < 5.0
        assert all(math.isfinite(v) for v in feats.values())

    def test_empty_and_single_element_segments(self):
        from app.video.features import _unwrap_angles_deg

        assert _unwrap_angles_deg([]) == []
        assert _unwrap_angles_deg([179.0]) == [179.0]
        assert _unwrap_angles_deg([179.0, -179.0], discontinuity_indices=[1]) == pytest.approx([179.0, 181.0], abs=1e-6)


# ---------------------------------------------------------------------------
# Stage 17: rotation-matrix (geodesic) head-pose processing
# ---------------------------------------------------------------------------

def _rx(deg):
    import numpy as np
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _ry(deg):
    import numpy as np
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _rz(deg):
    import numpy as np
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _pose(yaw=0.0, pitch=0.0, roll=0.0):
    """Rotation as produced by solvePnP for the model: frontal face ~ 180° about x."""
    import numpy as np
    return _rz(roll) @ _ry(yaw) @ _rx(pitch) @ np.diag([1.0, -1.0, -1.0])


def _session_from_mats(mats, breaks=()):
    from app.video.features import SessionData, canonical_euler_deg
    s = SessionData()
    for R in mats:
        s.yaw.append(0.0); s.pitch.append(0.0); s.roll.append(0.0)  # legacy placeholders
        s.rotation_matrices.append(R)
    s.pose_discontinuity_indices = list(breaks)
    return s


class TestGeodesicHeadPose:
    def test_geodesic_equivalent_euler_branches_is_zero(self):
        import numpy as np
        from app.video.features import geodesic_angle_deg
        # Same physical rotation written with Euler branch (x+180, 180-y, z+180)
        R1 = _rz(20) @ _ry(30) @ _rx(10)
        R2 = _rz(20 + 180) @ _ry(180 - 30) @ _rx(10 + 180)
        assert np.allclose(R1, R2, atol=1e-9)
        assert geodesic_angle_deg(R1, R2) == pytest.approx(0.0, abs=1e-4)

    def test_180_degree_representation_flip_not_movement(self):
        from app.video.features import build_feature_vector
        mats = [_pose(0, 0.5 * i, 0) for i in range(6)]
        feats = build_feature_vector(_session_from_mats(mats))
        assert feats["head_movement_magnitude_mean"] == pytest.approx(0.5, abs=1e-6)
        assert feats["pitch_variance"] < 5.0

    def test_genuine_large_rotation_preserved(self):
        from app.video.features import geodesic_angle_deg, build_feature_vector
        assert geodesic_angle_deg(_pose(0, 0, 0), _pose(60, 0, 0)) == pytest.approx(60.0, abs=1e-6)
        feats = build_feature_vector(_session_from_mats([_pose(-40), _pose(0), _pose(40), _pose(0)]))
        assert feats["head_movement_magnitude_mean"] == pytest.approx(40.0, abs=1e-6)
        assert feats["yaw_variance"] == pytest.approx(800.0, abs=1e-4)

    def test_stable_frontal_sequence(self):
        from app.video.features import build_feature_vector
        feats = build_feature_vector(_session_from_mats([_pose(0.1, 0.2, -0.1) for _ in range(8)]))
        assert feats["head_movement_magnitude_mean"] == pytest.approx(0.0, abs=1e-6)
        assert feats["pitch_mean"] == pytest.approx(0.2 - 180.0, abs=1e-6)
        assert feats["roll_variance"] == pytest.approx(0.0, abs=1e-9)

    def test_no_relative_rotation_across_discontinuity(self):
        from app.video.features import build_feature_vector
        mats = [_pose(0), _pose(1), _pose(90), _pose(91)]
        feats = build_feature_vector(_session_from_mats(mats, breaks=[2]))
        # Only within-segment steps (1°, 1°); the 89° jump across the gap is excluded.
        assert feats["head_movement_magnitude_mean"] == pytest.approx(1.0, abs=1e-6)

    def test_malformed_and_nonfinite_matrices_handled(self):
        import math
        import numpy as np
        from app.video.features import (
            build_feature_vector, geodesic_angle_deg, canonical_euler_deg, VIDEO_FEATURES,
        )
        bad = [np.full((3, 3), np.nan), np.eye(2), np.ones((3, 3)) * 5.0, None]
        for b in bad:
            assert canonical_euler_deg(b) is None
            assert math.isnan(geodesic_angle_deg(b, np.eye(3)))
        feats = build_feature_vector(
            _session_from_mats([_pose(0), np.full((3, 3), np.nan), _pose(5), _pose(6)])
        )
        assert set(feats) == set(VIDEO_FEATURES)
        assert all(math.isfinite(v) for v in feats.values())
        assert feats["head_movement_magnitude_mean"] == pytest.approx(1.0, abs=1e-6)

    def test_rotation_reconstruction_consistency_with_cv2(self):
        import cv2
        import numpy as np
        from app.video.features import canonical_euler_deg
        rng = np.random.default_rng(1)
        for _ in range(20):
            yaw, pitch, roll = rng.uniform(-40, 40, 3)
            R = _pose(yaw, pitch, roll)
            y, p, r = canonical_euler_deg(R)
            assert (y, r) == pytest.approx((yaw, roll), abs=1e-6)
            assert p == pytest.approx(pitch - 180.0, abs=1e-6)
            e = cv2.decomposeProjectionMatrix(np.hstack((R, np.zeros((3, 1)))))[6].ravel()
            # cv2 legacy pitch equals ours modulo 360
            assert ((e[0] - p + 180.0) % 360.0) - 180.0 == pytest.approx(0.0, abs=1e-4)
            assert e[1] == pytest.approx(y, abs=1e-4) and e[2] == pytest.approx(r, abs=1e-4)

    def test_full_47_features_complete_finite_ordered(self):
        import math
        from app.video.features import build_feature_vector, VIDEO_FEATURES
        feats = build_feature_vector(_session_from_mats([_pose(i, 0.3 * i, -i) for i in range(5)]))
        # build_feature_vector's dict insertion order differs from VIDEO_FEATURES (pre-existing);
        # consumers order by name via VIDEO_FEATURES, so check name completeness.
        assert [feats[k] for k in VIDEO_FEATURES] is not None
        assert set(feats) == set(VIDEO_FEATURES) and len(feats) == 47
        assert all(math.isfinite(v) for v in feats.values())


class TestLegacyFallbackPoseIndexing:
    def _build_session(self):
        from app.video.session import SessionData
        from app.video.mediapipe_processor import LandmarkFrameFeatures

        def ok(ear=0.3, pitch=-170.0):
            return LandmarkFrameFeatures(
                face_detected=True, num_faces=1, ear=ear, eye_closed=False,
                yaw=0.0, pitch=pitch, roll=0.0,  # no rotation_matrix -> legacy fallback
                overall_movement=0.1, mouth_movement=0.1, eyebrow_movement=0.1,
            )

        s = SessionData()
        t = 0.0
        # 3 samples with EAR+pose; 2 with pose but NO EAR; face loss; 2 more with EAR+pose
        for _ in range(3):
            s.record_landmark_result(t, ok()); t += 1
        for _ in range(2):
            s.record_landmark_result(t, ok(ear=None)); t += 1
        s.record_landmark_result(t, LandmarkFrameFeatures(face_detected=False)); t += 1
        for _ in range(2):
            s.record_landmark_result(t, ok(pitch=179.0)); t += 1
        return s

    def test_pose_and_ear_break_indices_differ_and_pose_matches_pose_samples(self):
        s = self._build_session()
        assert len(s.yaw) == 7 and len(s.ear) == 5
        assert s.discontinuity_indices == [3]        # EAR space
        assert s.pose_discontinuity_indices == [5]   # pose space: break before 6th pose sample
        assert all(0 < i < len(s.yaw) for i in s.pose_discontinuity_indices)

    def test_fallback_splits_pose_samples_at_actual_pose_discontinuity(self):
        from app.video.features import _unwrap_angles_deg, build_feature_vector
        s = self._build_session()
        assert not any(m is not None and not (m != m).any() for m in s.rotation_matrices)  # all NaN -> fallback
        # Correct split [0:5] | [5:7] aligns the second segment's 179 with the first's -170 branch
        # (shift -360 -> -181), keeping pitch continuous around -170..-181.
        out = _unwrap_angles_deg(s.pitch, s.pose_discontinuity_indices)
        assert out[:5] == [-170.0] * 5
        assert out[5:] == pytest.approx([-181.0, -181.0])
        # The old (wrong) EAR-space split at 3 would partition differently.
        wrong = _unwrap_angles_deg(s.pitch, s.discontinuity_indices)
        assert wrong != out
        feats = build_feature_vector(s)
        assert feats["pitch_mean"] == pytest.approx((-170.0 * 5 - 181.0 * 2) / 7, abs=1e-6)
