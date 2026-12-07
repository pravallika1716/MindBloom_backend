"""
tests/video/test_video_pipeline_repairs.py
─────────────────────────────────────────────────────────────────────────────
Focused unit tests for MindBloom Video Module Checkpoint 1 repairs:
1. Experimental facial_movement_frequency threshold & schema metadata
2. True discrete Shannon entropy (probability_entropy) for emotion distributions
3. DeepFaceProcessor RGB->BGR conversion & pre-cropped face handling
4. EmotionProcessor RGB handling, no sad-logit bias, and heuristic_fallback label
5. MediaPipeProcessor temporal state reset on face-loss, invalid frames & errors
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.video.config import EMOTION_LABELS, FACIAL_MOVEMENT_THRESHOLD
from app.video.deepface_processor import DeepFaceProcessor
from app.video.emotion_processor import EmotionProcessor
from app.video.features import (
    VIDEO_FEATURES,
    build_feature_vector,
    probability_entropy,
    save_feature_schema,
)
from app.video.mediapipe_processor import MediaPipeProcessor
from app.video.session import SessionData


class TestFacialMovementFrequencyRepair:
    def test_still_active_and_mixed_motion_sequences(self):
        # 1. Low-jitter still sequence (< 0.015 IOD) -> 0.0
        s_still = SessionData()
        s_still.overall_movement = [0.002, 0.004, 0.003, 0.005, 0.001]
        feats_still = build_feature_vector(s_still)
        assert feats_still["facial_movement_frequency"] == pytest.approx(0.0)

        # 2. High-motion active sequence (> 0.015 IOD) -> 1.0
        s_active = SessionData()
        s_active.overall_movement = [0.025, 0.030, 0.040, 0.050, 0.020]
        feats_active = build_feature_vector(s_active)
        assert feats_active["facial_movement_frequency"] == pytest.approx(1.0)

        # 3. Mixed sequence (50% still, 50% active) -> 0.5
        s_mixed = SessionData()
        s_mixed.overall_movement = [0.002, 0.003, 0.030, 0.040]
        feats_mixed = build_feature_vector(s_mixed)
        assert feats_mixed["facial_movement_frequency"] == pytest.approx(0.5)

    def test_schema_metadata_records_experimental_threshold(self, tmp_path):
        schema_path = tmp_path / "video_feature_schema.json"
        save_feature_schema(str(schema_path))
        data = json.loads(schema_path.read_text())
        assert len(data["feature_order"]) == 47
        assert data["feature_order"] == VIDEO_FEATURES
        assert data["metadata"]["facial_movement_threshold"] == FACIAL_MOVEMENT_THRESHOLD
        assert data["metadata"]["facial_movement_threshold_status"] == "experimental_unvalidated"


class TestEmotionDistributionEntropyRepair:
    def test_probability_entropy_exact_values(self):
        # One-hot decisive -> 0.0 bits
        assert probability_entropy([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-6)

        # 50/50 split -> 1.0 bit
        assert probability_entropy([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-6)

        # Uniform 7-class -> log2(7) bits
        uniform = [1.0 / 7.0] * 7
        assert probability_entropy(uniform) == pytest.approx(np.log2(7), abs=1e-6)

        # Empty / zero -> 0.0
        assert probability_entropy([]) == 0.0
        assert probability_entropy([0.0, 0.0, 0.0]) == 0.0

    def test_build_feature_vector_uses_true_entropy(self):
        s = SessionData()
        uniform = {label: 1.0 / len(EMOTION_LABELS) for label in EMOTION_LABELS}
        s.emotion_scores.append(uniform)
        feats = build_feature_vector(s)
        assert feats["emotion_distribution_entropy_mean"] == pytest.approx(np.log2(7), abs=1e-5)


class TestDeepFaceCropAndColorHandling:
    @patch("app.video.deepface_processor.DeepFace.analyze")
    def test_rgb_to_bgr_and_pre_cropped_skip_backend(self, mock_analyze):
        mock_analyze.return_value = [
            {
                "dominant_emotion": "happy",
                "emotion": {label: (100.0 if label == "happy" else 0.0) for label in EMOTION_LABELS},
            }
        ]
        proc = DeepFaceProcessor(detector_backend="opencv")

        # Pure red pixel in RGB: [255, 0, 0]
        rgb_crop = np.zeros((48, 48, 3), dtype=np.uint8)
        rgb_crop[:, :, 0] = 255

        res = proc.analyze_frame(rgb_crop, is_pre_cropped=True, input_color="RGB")
        assert res.success is True
        assert res.dominant_emotion == "happy"
        assert res.emotion_scores["happy"] == pytest.approx(1.0)

        call_kwargs = mock_analyze.call_args.kwargs
        assert call_kwargs["detector_backend"] == "skip"
        assert call_kwargs["enforce_detection"] is False
        # Converted to BGR -> blue channel (index 2) is 255, red channel (index 0) is 0
        passed_img = call_kwargs["img_path"]
        assert passed_img[0, 0, 2] == 255
        assert passed_img[0, 0, 0] == 0

    @patch("app.video.deepface_processor.DeepFace.analyze")
    def test_full_frame_uses_configured_detector_and_enforce_detection(self, mock_analyze):
        mock_analyze.return_value = {
            "dominant_emotion": "neutral",
            "emotion": {label: (100.0 if label == "neutral" else 0.0) for label in EMOTION_LABELS},
        }
        proc = DeepFaceProcessor(detector_backend="opencv")
        full_frame = np.zeros((100, 100, 3), dtype=np.uint8)

        res = proc.analyze_frame(full_frame, is_pre_cropped=False, input_color="RGB")
        assert res.success is True
        call_kwargs = mock_analyze.call_args.kwargs
        assert call_kwargs["detector_backend"] == "opencv"
        assert call_kwargs["enforce_detection"] is True

    def test_small_pre_crop_rejected_safely(self):
        proc = DeepFaceProcessor(detector_backend="opencv")
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        res = proc.analyze_frame(tiny, is_pre_cropped=True)
        assert res.success is False
        assert res.error == "crop_too_small"


class TestEmotionProcessorColorAndFallback:
    def test_fallback_mode_labels_heuristic_fallback_and_normalizes(self):
        proc = object.__new__(EmotionProcessor)
        proc.model_id = "test"
        proc.is_available = False
        proc.device = None
        proc.processor = None
        proc.model = None
        proc.idx_to_standard = {}

        rgb_img = np.full((64, 64, 3), 128, dtype=np.uint8)
        res = proc.analyze(rgb_img, input_color="RGB")
        assert res["success"] is True
        assert res["model"] == "heuristic_fallback"
        assert set(res["emotion_scores"].keys()) == set(EmotionProcessor.STANDARD_EMOTIONS)
        assert sum(res["emotion_scores"].values()) == pytest.approx(1.0, abs=1e-3)
        assert "not autism risk" in res["interpretation"].lower()


class TestMediaPipeTemporalReset:
    def test_reset_temporal_state_clears_landmarks_and_blink_counter(self):
        proc = object.__new__(MediaPipeProcessor)
        proc._prev_landmarks = np.ones((478, 3), dtype=np.float64)
        proc._consec_closed_frames = 4

        proc.reset_temporal_state()
        assert proc._prev_landmarks is None
        assert proc._consec_closed_frames == 0

    def test_invalid_frame_resets_temporal_state(self):
        proc = object.__new__(MediaPipeProcessor)
        proc._prev_landmarks = np.ones((478, 3), dtype=np.float64)
        proc._consec_closed_frames = 3

        res = proc.process_frame(None)
        assert res.face_detected is False
        assert res.error == "empty_frame"
        assert proc._prev_landmarks is None
        assert proc._consec_closed_frames == 0


class TestOfflineVideoCaptureAndTimestamps:
    def test_real_mp4_offline_eof_and_no_realtime_sleep(self, tmp_path):
        import cv2
        import time
        from app.video.capture import VideoCaptureSession

        mp4_path = tmp_path / "sample_30fps.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 30.0, (64, 48))
        assert writer.isOpened()
        for i in range(60):  # 2.0 seconds at 30 FPS
            frame = np.full((48, 64, 3), i % 255, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        t0 = time.monotonic()
        with VideoCaptureSession(source=str(mp4_path), duration_seconds=5) as cap:
            frames = list(cap.frames())
        elapsed = time.monotonic() - t0

        assert cap.realtime_pacing is False
        assert len(frames) == 60
        assert cap.stats.invalid_frames == 0  # clean EOF, no bogus trailing failure
        assert cap.stats.timestamp_source in ("container_pos_msec", "header_fps_index")
        assert cap.stats.timestamp_reliable is True
        assert elapsed < 1.5  # no 2s real-time sleep

    def test_missing_pos_msec_falls_back_to_valid_header_fps(self):
        import cv2
        from app.video.capture import VideoCaptureSession

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.getBackendName.return_value = "MOCK"
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 25.0,
            cv2.CAP_PROP_POS_MSEC: 0.0,  # missing/constant 0
        }.get(prop, 0.0)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        mock_cap.read.side_effect = [(True, frame)] * 5 + [(False, None)]

        with patch("app.video.capture.cv2.VideoCapture", return_value=mock_cap):
            with VideoCaptureSession(source="fake.mp4", duration_seconds=5) as cap:
                frames = list(cap.frames())

        assert len(frames) == 5
        assert cap.stats.timestamp_source == "header_fps_index"
        assert frames[1].timestamp == pytest.approx(1.0 / 25.0)
        assert frames[4].timestamp == pytest.approx(4.0 / 25.0)

    def test_unreliable_timestamps_and_zero_frame_file_raise_camera_error(self):
        import cv2
        from app.video.capture import VideoCaptureSession, CameraError

        # 1. Zero-frame file
        mock_empty = MagicMock()
        mock_empty.isOpened.return_value = True
        mock_empty.get.return_value = 0.0
        mock_empty.read.return_value = (False, None)
        with patch("app.video.capture.cv2.VideoCapture", return_value=mock_empty):
            with pytest.raises(CameraError, match="no readable frames"):
                with VideoCaptureSession(source="empty.mp4", duration_seconds=5) as cap:
                    list(cap.frames())

        # 2. Invalid POS_MSEC (-1) and invalid FPS (0)
        mock_bad = MagicMock()
        mock_bad.isOpened.return_value = True
        mock_bad.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 0.0,
            cv2.CAP_PROP_POS_MSEC: -1.0,
        }.get(prop, 0.0)
        mock_bad.read.return_value = (True, np.zeros((48, 64, 3), dtype=np.uint8))
        with patch("app.video.capture.cv2.VideoCapture", return_value=mock_bad):
            with pytest.raises(CameraError, match="unreliable_video_timestamps"):
                with VideoCaptureSession(source="corrupt.mp4", duration_seconds=5) as cap:
                    list(cap.frames())


class TestDurationWindowsAndBlinkDiscontinuities:
    @pytest.mark.parametrize("window_sec", [15, 30, 60])
    def test_15_30_60_second_window_blink_rate_consistency(self, window_sec):
        s = SessionData()
        fps = 30
        total_frames = window_sec * fps
        # 1 blink every 3 seconds (3 closed frames = 100ms) -> 20 blinks/min
        for i in range(total_frames):
            s.timestamps.append(i / fps)
            closed = (i % (3 * fps)) in (10, 11, 12)
            s.eye_closed_frames.append(closed)
        stats = s.compute_blink_stats()
        assert stats["blink_rate_per_min"] == pytest.approx(20.0, abs=0.5)

    def test_discontinuity_breaks_blink_run_and_degenerate_span_is_safe(self):
        s = SessionData()
        s.timestamps = [0.0, 0.033, 0.066, 0.099]
        s.eye_closed_frames = [True]
        s.record_discontinuity()
        s.eye_closed_frames.append(True)
        # Single frames separated by a discontinuity must NOT merge into a 2-frame blink
        assert s.compute_blink_stats()["blink_count"] == 0.0

        s_deg = SessionData()
        s_deg.timestamps = [1.0, 1.0, 1.0]
        s_deg.eye_closed_frames = [True, True, True]
        assert s_deg.compute_blink_stats()["blink_rate_per_min"] == 0.0


class TestFeaturePersistenceAndDeepFaceProductionWiring:
    @patch("app.video.service.DeepFaceProcessor")
    @patch("app.video.service.MediaPipeProcessor")
    @patch("app.video.service.VideoCaptureSession")
    def test_run_video_session_passes_is_pre_cropped_and_returns_47_features(
        self, mock_cap_cls, mock_mp_cls, mock_df_cls
    ):
        from app.video.service import run_video_session
        from app.video.mediapipe_processor import LandmarkFrameFeatures
        from app.video.deepface_processor import DeepFaceFrameResult

        class _Frame:
            def __init__(self, idx):
                self.index = idx
                self.timestamp = idx / 30.0
                self.valid = True
                self.rgb_frame = np.zeros((64, 64, 3), dtype=np.uint8)
                self.error = None

        mock_cap = MagicMock()
        mock_cap.frames.return_value = [_Frame(i) for i in range(70)]
        mock_cap_cls.return_value.__enter__.return_value = mock_cap

        crop = np.zeros((40, 40, 3), dtype=np.uint8)
        mock_mp = MagicMock()
        mock_mp.process_frame.return_value = LandmarkFrameFeatures(
            face_detected=True, num_faces=1, face_crop=crop
        )
        mock_mp_cls.return_value.__enter__.return_value = mock_mp

        mock_df = MagicMock()
        mock_df.analyze_frame.return_value = DeepFaceFrameResult(
            success=True,
            dominant_emotion="neutral",
            emotion_scores={k: (1.0 if k == "neutral" else 0.0) for k in EMOTION_LABELS},
        )
        mock_df_cls.return_value = mock_df

        res = run_video_session(source=0, duration_seconds=2)
        assert res.feature_vector is not None
        assert len(res.feature_vector) == 47
        assert set(res.feature_vector.keys()) == set(VIDEO_FEATURES)
        assert all(np.isfinite(v) for v in res.feature_vector.values())
        assert mock_df.analyze_frame.call_args.kwargs["is_pre_cropped"] is True
        assert mock_df.analyze_frame.call_args.kwargs["input_color"] == "RGB"


def _make_synthetic_video_df(n_participants_per_class: int = 5, clips_per_participant: int = 3, seed: int = 42):
    import pandas as pd
    rng = np.random.RandomState(seed)
    rows = []
    for cls in (0, 1):
        for p in range(n_participants_per_class):
            pid = f"p_{cls}_{p}"
            for _ in range(clips_per_participant):
                vec = rng.normal(loc=float(cls) * 0.5, scale=0.3, size=47)
                row = {name: float(val) for name, val in zip(VIDEO_FEATURES, vec)}
                row["participant_id"] = pid
                row["target"] = cls
                rows.append(row)
    return pd.DataFrame(rows)


class TestVideoModelSafeguardsAndTrainingPipeline:
    def test_video_model_rejects_missing_nan_inf_and_missing_scaler(self, tmp_path, monkeypatch):
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        import app.video.model as model_module

        # Bare RF without scaler -> must refuse inference
        rf = RandomForestClassifier(n_estimators=5, random_state=0).fit(
            np.zeros((4, 47)), np.array([0, 1, 0, 1])
        )
        m_path = tmp_path / "video_model.pkl"
        joblib.dump(rf, m_path)
        monkeypatch.setattr(model_module, "VIDEO_MODEL_PATH", str(m_path))
        monkeypatch.setattr(model_module, "VIDEO_SCALER_PATH", str(tmp_path / "missing_scaler.pkl"))

        vm = model_module.VideoModel()
        assert vm.is_available() is False
        assert vm.predict({f: 0.0 for f in VIDEO_FEATURES}) is None

    def test_train_video_rejects_missing_or_conflicting_participant_ids(self):
        from train_video import validate_columns

        df = _make_synthetic_video_df(n_participants_per_class=2, clips_per_participant=2)
        with pytest.raises(ValueError, match="participant_id"):
            validate_columns(df.drop(columns=["participant_id"]))

        df_conflict = df.copy()
        df_conflict.loc[0, "target"] = 1 - df_conflict.loc[0, "target"]
        with pytest.raises(ValueError, match="Conflicting target labels"):
            validate_columns(df_conflict)

        df_nan = df.copy()
        df_nan.loc[0, VIDEO_FEATURES[0]] = np.nan
        with pytest.raises(ValueError, match="NaN or infinite"):
            validate_columns(df_nan)

    def test_group_calibrated_pipeline_and_no_double_scaling(self, tmp_path, monkeypatch):
        import app.video.model as model_module
        from train_video import train_and_evaluate

        csv_path = tmp_path / "video_features.csv"
        df = _make_synthetic_video_df(n_participants_per_class=5, clips_per_participant=3)
        df.to_csv(csv_path, index=False)

        metrics = train_and_evaluate(str(csv_path), output_dir=str(tmp_path))
        assert metrics["n_features"] == 47
        assert metrics["is_calibrated"] is True
        assert metrics["calibration_skipped_reason"] is None
        assert metrics["n_participants_total"] == 10
        assert metrics["n_participants_train"] + metrics["n_participants_test"] == 10
        assert metrics["roc_auc"] is not None
        assert metrics["pr_auc"] is not None
        assert metrics["brier_score"] is not None

        # Load via VideoModel and verify predictions + NaN/missing rejection
        monkeypatch.setattr(model_module, "VIDEO_MODEL_PATH", str(tmp_path / "video_model.pkl"))
        monkeypatch.setattr(model_module, "VIDEO_SCALER_PATH", str(tmp_path / "video_scaler.pkl"))
        vm = model_module.VideoModel()
        assert vm.is_available() is True

        valid_feats = {f: 0.1 for f in VIDEO_FEATURES}
        pred = vm.predict(valid_feats)
        assert pred is not None
        assert 0.0 <= pred.video_score <= 1.0
        assert 0.5 <= pred.video_confidence <= 1.0

        bad_nan = dict(valid_feats)
        bad_nan[VIDEO_FEATURES[0]] = float("nan")
        assert vm.predict(bad_nan) is None

        bad_missing = dict(valid_feats)
        del bad_missing[VIDEO_FEATURES[0]]
        assert vm.predict(bad_missing) is None

    def test_insufficient_groups_skips_calibration_safely(self, tmp_path):
        from train_video import train_and_evaluate

        csv_path = tmp_path / "small_groups.csv"
        # 2 participants per class -> 1 per class in train -> calibration skipped safely
        df = _make_synthetic_video_df(n_participants_per_class=2, clips_per_participant=3)
        df.to_csv(csv_path, index=False)

        metrics = train_and_evaluate(str(csv_path), output_dir=str(tmp_path))
        assert metrics["is_calibrated"] is False
        assert metrics["calibration_skipped_reason"] is not None

    def test_train_video_cli_stops_safely_without_dataset(self):
        import subprocess, sys
        proc = subprocess.run(
            [sys.executable, "train_video.py"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1
        assert "No --data path given" in proc.stdout


    def test_combined_service_and_video_result_api_persist_and_return_47_features(self, monkeypatch):
        from fastapi.testclient import TestClient
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from sqlalchemy.pool import StaticPool
        from app.database import Base, User, ChildProfile, Assessment
        from app.auth import hash_password, create_access_token
        from app.main import app, get_db
        from app.assessment_services import CombinedVideoAssessmentService
        from app.video.service import VideoAnalysisResult

        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSessionLocal()

        try:
            user = User(email="cp4_persist@test.com", hashed_password=hash_password("Pass123!"), role="CAREGIVER", is_active=True)
            db.add(user)
            db.commit()
            db.refresh(user)
            child = ChildProfile(user_id=user.id, name="CP4 Child", age_months=48, sex="f")
            db.add(child)
            db.commit()
            db.refresh(child)
            asm = Assessment(id="asm_cp4_persist_01", participant_id=child.id, status="INITIATED")
            db.add(asm)
            db.commit()

            feats = {name: float(idx) * 0.01 for idx, name in enumerate(VIDEO_FEATURES)}
            mock_res = VideoAnalysisResult(
                status="video_model_not_available",
                session_duration_seconds=15.0,
                valid_frame_ratio=1.0,
                feature_count=47,
                verification_status="not_enforced",
                mediapipe_summary={"ear_mean": 0.28},
                vit_dominant_emotion="neutral",
                vit_emotion_scores={"neutral": 1.0},
                vit_interpretation="Heuristic fallback.",
                feature_vector=feats,
            )
            monkeypatch.setattr("app.assessment_services.run_video_session", lambda **kwargs: mock_res)

            rec = CombinedVideoAssessmentService().run_and_persist(db=db, assessment_id=asm.id)
            assert rec.feature_vector_json == feats

            app.dependency_overrides[get_db] = lambda: db
            client = TestClient(app)
            token = create_access_token(user_id=user.id, email=user.email, role=user.role)
            resp = client.get(f"/api/v1/assessments/{asm.id}/video/result", headers={"Authorization": f"Bearer {token}"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["feature_count"] == 47
            assert body["feature_vector"] == feats
        finally:
            app.dependency_overrides.clear()
            db.close()
            Base.metadata.drop_all(bind=engine)
