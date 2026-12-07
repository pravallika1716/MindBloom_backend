"""
app/video/service.py
─────────────────────────────────────────────────────────────────────────────
Orchestrates the full pipeline with participant identity verification and
multimodal feature extraction:

    Webcam / Video File
        ↓
    Participant Pre-Verification (Multi-frame consensus against reference template)
        ↓
    Single-Person Camera Enforcement:
      - 0 people -> PAUSE collection
      - >1 people -> PAUSE collection ("Multiple people detected")
      - 1 person -> Verify identity -> IF MATCH -> Collect features
        ↓
    [MediaPipe] -> 47-dim geometric behavioral vector
    [ViT Model] -> Affective expression analysis & documented interpretation
    [DeepFace]  -> Sampled emotion probabilities
    [Unverified intervals] -> Discarded & excluded from aggregation
        ↓
    Video Random Forest Classifier -> Rv + confidence
        ↓
    VideoAnalysisResult with behavioral + ViT summaries
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import cv2
import numpy as np

from app.video.capture import VideoCaptureSession, CameraError, CameraPermissionError
from app.video.mediapipe_processor import MediaPipeProcessor
from app.video.deepface_processor import DeepFaceProcessor
from app.video.emotion_processor import get_emotion_processor
from app.video.session import SessionData
from app.video.features import build_feature_vector, VIDEO_FEATURES
from app.video.model import get_video_model
from app.video.config import SESSION_DURATION_SECONDS, DEEPFACE_EVERY_N_FRAMES
from app.video.verification import (
    ParticipantVerifier,
    VerificationState,
    VERIFICATION_CHECK_INTERVAL,
)

logger = logging.getLogger(__name__)


@dataclass
class VideoAnalysisResult:
    status: str  # "success" | "insufficient_video_data" | "video_model_not_available" | "participant_mismatch" | "identity_uncertain" | "no_face_detected" | "multiple_faces_detected" | "missing_reference_template" | "error"
    video_score: Optional[float] = None
    video_confidence: Optional[float] = None
    predicted_class: Optional[int] = None
    session_duration_seconds: Optional[float] = None
    valid_frame_ratio: Optional[float] = None
    feature_count: Optional[int] = None
    verification_status: Optional[str] = None
    unverified_frames_excluded: Optional[int] = None
    mediapipe_summary: Optional[Dict[str, Any]] = None
    vit_dominant_emotion: Optional[str] = None
    vit_emotion_scores: Optional[Dict[str, float]] = None
    vit_interpretation: Optional[str] = None
    detail: Optional[str] = None
    recovery_guidance: Optional[str] = None
    liveness_status: Optional[str] = None
    feature_vector: Optional[Dict[str, float]] = None
    timestamp_metadata: Optional[Dict[str, Any]] = None
    experimental_video_prediction: Optional[Dict[str, Any]] = None
    experimental_synthetic_47_prediction: Optional[Dict[str, Any]] = None


def resolve_terminal_verification_status(
    verifier: Any,
    enforce_verification: bool,
    is_sufficient_data: bool = True,
) -> str:
    """
    Resolves the terminal verification status of a video session, ensuring that
    a transient PAUSED streaming gate at session termination does not overwrite
    a successfully established biometric identity verification result, while
    preserving genuine mismatch, uncertain, and unverified states.
    """
    if not enforce_verification or verifier is None:
        return "not_enforced"

    if hasattr(verifier, "determine_terminal_status"):
        try:
            status = verifier.determine_terminal_status(is_sufficient_data=is_sufficient_data)
            if isinstance(status, str):
                return status
        except Exception:
            pass

    # Safe inspection for mocks or custom objects
    has_ref = getattr(verifier, "has_reference_template", lambda: True)()
    if not has_ref:
        return "not_enrolled"

    last_id = getattr(verifier, "last_identity_state", None)
    curr_state = getattr(verifier, "current_state", None)
    curr_state_val = getattr(curr_state, "value", str(curr_state)) if curr_state else "unknown"
    stats = getattr(verifier, "stats", None)
    raw_mismatch = getattr(stats, "mismatch_events", 0)
    mismatch_events = raw_mismatch if isinstance(raw_mismatch, (int, float)) else 0
    raw_verified = getattr(stats, "verified_checks", 0)
    verified_checks = raw_verified if isinstance(raw_verified, (int, float)) else 0

    if last_id == VerificationState.MISMATCH or curr_state == VerificationState.MISMATCH:
        return "mismatch"
    if mismatch_events > 0 and verified_checks == 0:
        return "mismatch"

    if last_id == VerificationState.UNCERTAIN or curr_state == VerificationState.UNCERTAIN:
        return "uncertain"

    if not is_sufficient_data:
        return curr_state_val

    if (
        last_id == VerificationState.VERIFIED
        or curr_state == VerificationState.VERIFIED
        or (curr_state == VerificationState.PAUSED and mismatch_events == 0)
    ):
        return "verified"

    return curr_state_val


def run_video_session(
    source: int | str = 0,
    duration_seconds: int = SESSION_DURATION_SECONDS,
    deepface_every_n_frames: int = DEEPFACE_EVERY_N_FRAMES,
    reference_template: Optional[np.ndarray] = None,
    enforce_verification: bool = False,
    verification_check_every_n_frames: int = VERIFICATION_CHECK_INTERVAL,
    challenge_action: Optional[str] = None,
) -> VideoAnalysisResult:
    """
    Runs one capture+analysis session with continuous participant identity verification,
    single-person camera enforcement, and ViT visual-model integration.
    """
    session = SessionData()
    start = time.monotonic()
    verifier = ParticipantVerifier(reference_template=reference_template)
    vit_processor = get_emotion_processor()
    latest_vit_result: Optional[Dict[str, Any]] = None

    # 1. Enforce enrollment if verification is requested
    if enforce_verification and not verifier.has_reference_template():
        logger.warning("Verification requested but child has no enrolled biometric template.")
        return VideoAnalysisResult(
            status="missing_reference_template",
            verification_status="not_enrolled",
            detail="Participant has not enrolled a reference template with consent.",
            recovery_guidance="Please enroll a reference photo for the child profile before conducting video analysis, or proceed with questionnaire-only screening."
        )

    try:
        with VideoCaptureSession(source=source, duration_seconds=duration_seconds) as cap:
            with MediaPipeProcessor() as mp_proc:
                try:
                    df_proc = DeepFaceProcessor()
                    deepface_enabled = True
                except Exception as exc:
                    logger.warning("DeepFace unavailable, continuing without emotion features: %s", exc)
                    df_proc = None
                    deepface_enabled = False

                # --------------------------------------------------------
                # Pre-Assessment Verification: Multi-Frame Consensus Check
                # --------------------------------------------------------
                frame_generator = cap.frames()

                if enforce_verification:
                    pre_check_frames: List[np.ndarray] = []
                    pre_check_observations = []
                    collected = 0
                    for frame in frame_generator:
                        if not frame.valid or frame.rgb_frame is None:
                            session.record_capture_failure()
                            continue

                        lm_pre = mp_proc.process_frame(frame.rgb_frame)
                        pre_check_frames.append(frame.rgb_frame)
                        pre_check_observations.append(lm_pre)
                        if lm_pre.face_detected:
                            collected += 1

                        if collected >= 8 or len(pre_check_frames) >= 12:
                            break

                    consensus = verifier.verify_initial_consensus(pre_check_frames, observations=pre_check_observations, challenge_action=challenge_action)
                    if not consensus["verified"]:
                        logger.warning(
                            "Pre-assessment verification failed: status=%s verified_ratio=%s avg_similarity=%s detail=%s",
                            consensus["status"],
                            consensus.get("verified_ratio"),
                            consensus.get("average_similarity"),
                            consensus["detail"],
                        )
                        return VideoAnalysisResult(
                            status=consensus["status"],
                            verification_status=consensus["status"],
                            detail=consensus["detail"],
                            recovery_guidance=consensus.get("recovery"),
                            liveness_status=consensus.get("liveness_status"),
                            unverified_frames_excluded=len(pre_check_frames),
                        )
                    logger.info("Pre-assessment verification PASSED.")
                    mp_proc.reset_temporal_state()

                # --------------------------------------------------------
                # Assessment Session Loop: Single-Person & Identity Gating
                # --------------------------------------------------------
                current_allow_collection = True

                for frame in frame_generator:
                    if not frame.valid or frame.rgb_frame is None:
                        session.record_capture_failure()
                        continue

                    # MediaPipe Landmark Detection
                    landmark_result = mp_proc.process_frame(frame.rgb_frame)

                    # Periodic Single-Person and Identity Check
                    if enforce_verification and frame.index % max(1, verification_check_every_n_frames) == 0:
                        face_crop = landmark_result.face_crop
                        if face_crop is None and landmark_result.face_bbox is not None:
                            x1, y1, x2, y2 = landmark_result.face_bbox
                            if y2 > y1 and x2 > x1:
                                face_crop = np.ascontiguousarray(frame.rgb_frame[y1:y2, x1:x2])

                        verification_args = {
                            "face_detected": landmark_result.face_detected and (face_crop is not None),
                            "num_faces": landmark_result.num_faces,
                            "face_crop": face_crop,
                        }
                        if landmark_result.person_count is not None:
                            verification_args["person_count"] = landmark_result.person_count
                        allow, state = verifier.evaluate_session_frame(**verification_args)
                        current_allow_collection = allow
                        if not allow:
                            logger.debug("Participant monitoring paused: state=%s", state.value)

                    # Gating: If unverified or multiple people, exclude frame
                    if enforce_verification and not current_allow_collection:
                        verifier.stats.unverified_frames_excluded += 1
                        mp_proc.reset_temporal_state()
                        session.record_discontinuity()
                        continue

                    # Verified single-participant interval: record measurements
                    session.record_landmark_result(frame.timestamp, landmark_result)

                    # Sample ViT visual-model affective analysis
                    if frame.index % max(1, deepface_every_n_frames * 2) == 0 and landmark_result.face_detected:
                        try:
                            vit_input = landmark_result.face_crop if landmark_result.face_crop is not None else frame.rgb_frame
                            latest_vit_result = vit_processor.analyze(vit_input, input_color="RGB")
                        except Exception as vit_err:
                            logger.debug("ViT analysis blip: %s", vit_err)

                    if deepface_enabled and frame.index % max(1, deepface_every_n_frames) == 0:
                        df_input = landmark_result.face_crop if landmark_result.face_crop is not None else frame.rgb_frame
                        df_result = df_proc.analyze_frame(
                            df_input,
                            is_pre_cropped=(landmark_result.face_crop is not None),
                            input_color="RGB",
                        )
                        session.record_deepface_result(df_result)

    except CameraPermissionError as exc:
        logger.error("Camera permission error: %s", exc)
        return VideoAnalysisResult(
            status="error",
            detail=str(exc),
            recovery_guidance=(
                "macOS camera permission is required to conduct live video screening. "
                "Please enable Camera access in macOS System Settings > Privacy & Security > Camera and retry."
            ),
        )
    except CameraError as exc:
        logger.error("Camera error: %s", exc)
        return VideoAnalysisResult(
            status="error",
            detail=str(exc),
            recovery_guidance=(
                "Please verify that the camera is connected, not in use by another application, "
                "and camera permissions are granted."
            ),
        )
    except ImportError as exc:
        logger.error("Missing dependency for video pipeline: %s", exc)
        return VideoAnalysisResult(status="error", detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error during video session")
        return VideoAnalysisResult(status="error", detail=str(exc))

    elapsed = time.monotonic() - start
    if len(session.timestamps) >= 2 and session.timestamps[-1] > session.timestamps[0]:
        span = session.timestamps[-1] - session.timestamps[0]
        avg_dt = span / max(1, len(session.timestamps) - 1)
        media_duration = round(span + avg_dt, 2)
    else:
        media_duration = round(elapsed, 2)
    quality = session.quality_metrics()

    # Data sufficiency check
    if not session.has_sufficient_data(target_duration_seconds=duration_seconds):
        logger.warning(
            "Insufficient video data: valid_frame_ratio=%.3f valid_face_frames=%s unverified_excluded=%s",
            quality["valid_frame_ratio"], quality["valid_face_frames"],
            verifier.stats.unverified_frames_excluded
        )
        return VideoAnalysisResult(
            status="insufficient_video_data",
            session_duration_seconds=round(elapsed, 2),
            valid_frame_ratio=quality["valid_frame_ratio"],
            verification_status=resolve_terminal_verification_status(
                verifier, enforce_verification, is_sufficient_data=False
            ),
            unverified_frames_excluded=verifier.stats.unverified_frames_excluded,
            detail="Insufficient verified video data collected during assessment.",
            recovery_guidance=(
                "Ensure only the participant's face is visible, centered, and clearly lit. "
                "Avoid moving out of the camera frame during the assessment, and retry after "
                "adjusting the camera position and lighting."
            ),
        )

    feats = build_feature_vector(session)
    persisted_feats = {k: round(float(v), 6) for k, v in feats.items()}

    # Build concise MediaPipe behavioral summary
    mediapipe_summary = {
        "gaze_horizontal_mean": round(float(feats.get("gaze_horizontal_mean", 0.5)), 3),
        "gaze_looking_away_proportion": round(float(feats.get("gaze_looking_away_proportion", 0.0)), 3),
        "blink_rate_per_min": round(float(feats.get("blink_rate_per_min", 0.0)), 1),
        "ear_mean": round(float(feats.get("ear_mean", 0.0)), 3),
        "head_movement_magnitude_mean": round(float(feats.get("head_movement_magnitude_mean", 0.0)), 2),
        "facial_movement_frequency": round(float(feats.get("facial_movement_frequency", 0.0)), 3),
    }

    # Extract ViT output summary
    vit_dom = latest_vit_result.get("dominant_emotion", "neutral") if latest_vit_result else "neutral"
    vit_scores = latest_vit_result.get("emotion_scores", {}) if latest_vit_result else {}
    vit_interp = latest_vit_result.get("interpretation", "Affective expressivity recorded.") if latest_vit_result else "Affective expressivity recorded."

    # Run isolated experimental AutismBD 4-feature model (never affects production scores)
    try:
        from app.video.experimental_autismbd import ExperimentalAutismBDModel
        experimental_pred = ExperimentalAutismBDModel().predict(persisted_feats)
    except Exception as exp_err:
        logger.debug("Experimental AutismBD model skipped: %s", exp_err)
        experimental_pred = {"available": False, "reason": "experimental_error"}

    # Run isolated experimental synthetic 47-feature model (never affects production scores)
    try:
        from app.video.experimental_synthetic_47feat import ExperimentalSynthetic47Model
        experimental_synth_47 = ExperimentalSynthetic47Model().predict(persisted_feats)
    except Exception as synth_err:
        logger.debug("Experimental synthetic 47-feature model skipped: %s", synth_err)
        experimental_synth_47 = {"available": False, "reason": "experimental_error"}

    video_model = get_video_model()
    if not video_model.is_available():
        logger.warning("Video model not available; returning video_model_not_available.")
        return VideoAnalysisResult(
            status="video_model_not_available",
            session_duration_seconds=media_duration,
            valid_frame_ratio=quality["valid_frame_ratio"],
            feature_count=len(VIDEO_FEATURES),
            verification_status=resolve_terminal_verification_status(
                verifier, enforce_verification, is_sufficient_data=True
            ),
            unverified_frames_excluded=verifier.stats.unverified_frames_excluded,
            mediapipe_summary=mediapipe_summary,
            vit_dominant_emotion=vit_dom,
            vit_emotion_scores=vit_scores,
            vit_interpretation=vit_interp,
            detail="Video behavioral features extracted successfully. Note: video_model.pkl is unavailable as documented.",
            feature_vector=persisted_feats,
            experimental_video_prediction=experimental_pred,
            experimental_synthetic_47_prediction=experimental_synth_47,
        )

    prediction = video_model.predict(feats)
    if prediction is None:
        return VideoAnalysisResult(
            status="video_model_not_available",
            session_duration_seconds=media_duration,
            valid_frame_ratio=quality["valid_frame_ratio"],
            feature_count=len(VIDEO_FEATURES),
            verification_status=resolve_terminal_verification_status(
                verifier, enforce_verification, is_sufficient_data=True
            ),
            unverified_frames_excluded=verifier.stats.unverified_frames_excluded,
            mediapipe_summary=mediapipe_summary,
            vit_dominant_emotion=vit_dom,
            vit_emotion_scores=vit_scores,
            vit_interpretation=vit_interp,
            feature_vector=persisted_feats,
        )

    return VideoAnalysisResult(
        status="success",
        video_score=round(prediction.video_score, 4),
        video_confidence=round(prediction.video_confidence, 4),
        predicted_class=prediction.predicted_class,
        session_duration_seconds=media_duration,
        valid_frame_ratio=quality["valid_frame_ratio"],
        feature_count=len(VIDEO_FEATURES),
        verification_status=resolve_terminal_verification_status(
            verifier, enforce_verification, is_sufficient_data=True
        ),
        unverified_frames_excluded=verifier.stats.unverified_frames_excluded,
        mediapipe_summary=mediapipe_summary,
        vit_dominant_emotion=vit_dom,
        vit_emotion_scores=vit_scores,
        vit_interpretation=vit_interp,
        feature_vector=persisted_feats,
    )
