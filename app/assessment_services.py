"""
app/assessment_services.py
─────────────────────────────────────────────────────────────────────────────
Reusable assessment workflow services for MindBloom P6 video assessments.

Preserves the exact architecture:
    POST /api/v1/assessments/{assessment_id}/video/start
    → CombinedVideoAssessmentService.run_and_persist()
    → app.video.service.run_video_session()

Adheres strictly to MINDBLOOM_PROMPT.pdf Section 11:
- Reuses run_video_session() without duplicate webcam loops.
- Maps actual outputs from run_video_session() into VideoAssessment fields.
- Preserves retry history with incrementing attempt_number.
- Preserves video_model_not_available status and video_score=None when
  video_model.pkl is absent (no invented scores or clinical claims).
- Transitions parent Assessment lifecycle:
  INITIATED → VIDEO_PROCESSING → VIDEO_COMPLETED | FAILED
- Independent of P7 questionnaire workflow.
"""

from __future__ import annotations

import datetime
import json
import logging
import uuid
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import desc, or_
from sqlalchemy.orm import Session

from app.database import (
    Assessment,
    VideoAssessment,
    ScreeningTransaction,
    GameSession,
    ChildProfile,
    CognitiveGameLog,
)
from app.video.service import VideoAnalysisResult, run_video_session
from app.video.fusion import hybrid_fusion
from app.utils import risk_level

logger = logging.getLogger(__name__)


class CombinedVideoAssessmentService:
    """
    Service that orchestrates video capture, MediaPipe landmark extraction,
    ViT affective emotion analysis, and biometrics verification for an Assessment,
    persisting the results and maintaining attempt history.
    """

    def run_and_persist(
        self,
        db: Session,
        assessment_id: str,
        source: int | str = 0,
        duration_seconds: int = 15,
        reference_template: Optional[np.ndarray] = None,
        enforce_verification: bool = False,
        challenge_action: Optional[str] = None,
        deepface_every_n_frames: Optional[int] = None,
        verification_check_every_n_frames: Optional[int] = None,
        **kwargs: Any,
    ) -> VideoAssessment:
        """
        Executes a video assessment session for the given assessment_id and persists
        the outcome to the database.

        Parameters:
            db: Active SQLAlchemy database session.
            assessment_id: Identifier of the parent Assessment anchor.
            source: Video capture source (camera index or file path).
            duration_seconds: Duration of the video capture session.
            reference_template: Enrolled biometric reference face template.
            enforce_verification: Whether continuous participant identity verification is required.
            challenge_action: Expected challenge action for liveness verification.
            deepface_every_n_frames: Interval for DeepFace sampling.
            verification_check_every_n_frames: Interval for identity gating checks.
            **kwargs: Extra parameters (e.g., use_vit, feature_vector_json) for backward compatibility.

        Returns:
            The newly created and persisted VideoAssessment record.
        """
        assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
        if assessment is None:
            raise ValueError(f"Assessment '{assessment_id}' not found.")

        # If biometric verification is requested and template not provided,
        # attempt to resolve it from the enrolled child participant profile
        if enforce_verification and reference_template is None:
            if assessment.child and assessment.child.biometrics and assessment.child.biometrics.consent_obtained:
                try:
                    from app.video.verification import deserialize_embedding
                    reference_template = deserialize_embedding(assessment.child.biometrics.face_template)
                    logger.info("Resolved enrolled biometric template for child_id=%s", assessment.participant_id)
                except Exception as exc:
                    logger.warning("Failed to deserialize biometric template for child_id=%s: %s", assessment.participant_id, exc)

        # Transition parent assessment to VIDEO_PROCESSING
        assessment.status = "VIDEO_PROCESSING"
        db.commit()

        # Compute next attempt_number for this assessment
        existing_count = (
            db.query(VideoAssessment)
            .filter(VideoAssessment.assessment_id == assessment_id)
            .count()
        )
        attempt_number = existing_count + 1
        session_id = f"vsession_{uuid.uuid4().hex[:16]}"

        # Prepare parameters for run_video_session
        run_kwargs: dict[str, Any] = {
            "source": source,
            "duration_seconds": duration_seconds,
            "reference_template": reference_template,
            "enforce_verification": enforce_verification,
            "challenge_action": challenge_action,
        }
        if deepface_every_n_frames is not None:
            run_kwargs["deepface_every_n_frames"] = deepface_every_n_frames
        if verification_check_every_n_frames is not None:
            run_kwargs["verification_check_every_n_frames"] = verification_check_every_n_frames

        # Execute video processing session
        try:
            result: VideoAnalysisResult = run_video_session(**run_kwargs)
        except Exception as exc:
            logger.exception("Unexpected error running video session for assessment %s", assessment_id)
            result = VideoAnalysisResult(
                status="error",
                detail=f"Unhandled exception during video session: {exc}",
            )

        # Structure diagnostic and clinical video report
        video_report = {
            "status": result.status,
            "session_id": session_id,
            "attempt_number": attempt_number,
            "duration_seconds": result.session_duration_seconds,
            "valid_frame_ratio": result.valid_frame_ratio,
            "feature_count": result.feature_count,
            "mediapipe_summary": result.mediapipe_summary or {},
            "vit": {
                "dominant_emotion": result.vit_dominant_emotion,
                "emotion_scores": result.vit_emotion_scores or {},
                "interpretation": result.vit_interpretation,
            },
            "verification": {
                "verification_status": result.verification_status,
                "liveness_status": result.liveness_status,
                "unverified_frames_excluded": result.unverified_frames_excluded or 0,
            },
            "prediction": {
                "video_score": result.video_score,
                "video_confidence": result.video_confidence,
                "predicted_class": result.predicted_class,
            },
            "detail": result.detail,
            "recovery_guidance": result.recovery_guidance,
            "experimental_video_prediction": result.experimental_video_prediction,
            "experimental_synthetic_47_prediction": result.experimental_synthetic_47_prediction,
        }

        # Create VideoAssessment record
        record = VideoAssessment(
            assessment_id=assessment_id,
            session_id=session_id,
            attempt_number=attempt_number,
            status=result.status,
            duration_seconds=result.session_duration_seconds,
            valid_frame_ratio=result.valid_frame_ratio,
            feature_count=result.feature_count,
            mediapipe_summary_json=result.mediapipe_summary or {},
            vit_dominant_emotion=result.vit_dominant_emotion,
            vit_emotion_scores=result.vit_emotion_scores or {},
            vit_interpretation=result.vit_interpretation,
            feature_vector_json=(
                result.feature_vector
                if result.feature_vector is not None
                else kwargs.get("feature_vector_json")
            ),
            verification_status=result.verification_status,
            liveness_status=result.liveness_status,
            unverified_frames_excluded=result.unverified_frames_excluded or 0,
            video_score=result.video_score,
            video_confidence=result.video_confidence,
            predicted_class=result.predicted_class,
            detail=result.detail,
            recovery_guidance=result.recovery_guidance,
            video_report_json=video_report,
        )
        db.add(record)

        # Transition parent assessment status
        if result.status in {"success", "video_model_not_available"}:
            assessment.status = "VIDEO_COMPLETED"
            assessment.completed_at = datetime.datetime.utcnow()
        else:
            assessment.status = "FAILED"
            assessment.completed_at = None

        db.commit()
        db.refresh(record)
        return record


# ============================================================================
# INTEGRATED ASSESSMENT SERVICE (P7)
# ============================================================================

class IntegratedAssessmentService:
    """
    Coordinates multimodal clinical assessment synthesis across:
    1. Behavioral Questionnaire (AQ-10 Child Screening)
    2. Video Assessment (MediaPipe computer vision, ViT affective emotion, Biometric identity verification)
    3. Cognitive Therapy Games (Engagement and telemetry metrics)

    Enforces:
    - Pure mathematical reuse of app.video.fusion.hybrid_fusion() and app.utils.risk_level().
    - Transparent handling of missing modalities (no invented scores or synthetic classifiers).
    - Descriptive presentation of game telemetry (strictly not converted to clinical risk scores).
    - Honest preservation of offline video classifier (video_score=None remains None).
    - Idempotent integration and report generation.
    - Assessment ownership and clinician assignment verified at API route boundaries.
    """

    @staticmethod
    def get_associated_game_sessions(db: Session, assessment: Assessment) -> List[GameSession]:
        """
        Retrieve cognitive game sessions specifically associated with this assessment.
        Guarantees that unrelated historical sessions are NOT silently linked.

        A session belongs to this assessment if:
        1. Explicit ID association: session_id or idempotency_key contains the assessment ID.
        2. Lifecycle association: session started within the assessment window
           (started_at >= assessment.created_at - 10s grace period).
        """
        grace_window = datetime.timedelta(seconds=10)
        start_bound = (assessment.created_at - grace_window) if assessment.created_at else datetime.datetime.utcnow()

        explicit_pattern = f"%{assessment.id}%"
        query = (
            db.query(GameSession)
            .filter(
                GameSession.child_id == assessment.participant_id,
                or_(
                    GameSession.session_id.like(explicit_pattern),
                    GameSession.idempotency_key.like(explicit_pattern),
                    GameSession.started_at >= start_bound,
                ),
            )
            .order_by(GameSession.started_at.asc(), GameSession.id.asc())
        )

        # If assessment already completed, filter sessions up to completed_at + 5min window
        if assessment.completed_at:
            end_bound = assessment.completed_at + datetime.timedelta(minutes=5)
            query = query.filter(
                or_(
                    GameSession.session_id.like(explicit_pattern),
                    GameSession.idempotency_key.like(explicit_pattern),
                    GameSession.started_at <= end_bound,
                )
            )

        return query.all()

    @staticmethod
    def _extract_game_telemetry(game_sessions: List[GameSession]) -> Dict[str, Any]:
        """
        Extract descriptive cognitive engagement metrics from persisted sessions.
        Strictly preserves these as engagement metrics and does NOT convert them into clinical risk scores.
        """
        if not game_sessions:
            return {
                "status": "NO_SESSIONS",
                "total_sessions": 0,
                "completed_sessions": 0,
                "games_played": [],
                "average_accuracy": None,
                "average_reaction_time_ms": None,
                "average_completion_time_sec": None,
                "sessions": [],
                "message": "No cognitive therapy game sessions were conducted during this assessment window.",
            }

        completed = [s for s in game_sessions if s.status == "COMPLETED"]
        accuracies = [s.accuracy for s in completed if s.accuracy is not None]
        reaction_times = [s.reaction_time_ms for s in completed if s.reaction_time_ms is not None]
        completion_times = [s.completion_time_sec for s in completed if s.completion_time_sec is not None]

        serialized_sessions = [
            {
                "session_id": s.session_id,
                "game_id": s.game_id,
                "game_name": s.game_name,
                "status": s.status,
                "accuracy": s.accuracy,
                "completion_time_sec": s.completion_time_sec,
                "reaction_time_ms": s.reaction_time_ms,
                "completion_rate": s.completion_rate,
                "total_attempts": s.total_attempts,
                "correct_matches": s.correct_matches,
                "wrong_attempts": s.wrong_attempts,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "completed_at": s.completed_at.isoformat() if s.completed_at else None,
            }
            for s in game_sessions
        ]

        return {
            "status": "COMPLETED" if completed else "IN_PROGRESS",
            "total_sessions": len(game_sessions),
            "completed_sessions": len(completed),
            "games_played": sorted(list({s.game_name for s in game_sessions})),
            "average_accuracy": round(float(np.mean(accuracies)), 2) if accuracies else None,
            "average_reaction_time_ms": round(float(np.mean(reaction_times)), 2) if reaction_times else None,
            "average_completion_time_sec": round(float(np.mean(completion_times)), 2) if completion_times else None,
            "sessions": serialized_sessions,
        }

    @staticmethod
    def _generate_clinical_recommendation(
        risk_tier: str,
        is_multimodal: bool,
        video_available: bool,
    ) -> str:
        """
        Produce neutral, evidence-grounded clinical guidance based on actual findings.
        Does not invent clinical diagnoses or domain-specific interventions.
        """
        if risk_tier == "High":
            base = (
                "Comprehensive developmental and clinical evaluation recommended by a qualified "
                "pediatric specialist or developmental psychologist. Ongoing structured monitoring "
                "of social engagement and communicative development is advised."
            )
        elif risk_tier == "Medium":
            base = (
                "Secondary follow-up and targeted developmental screening recommended within 3–6 months. "
                "Encourage structured interactive communication activities and routine developmental checkups."
            )
        elif risk_tier == "Low":
            base = (
                "Developmental indicators currently within standard monitoring thresholds. Continue "
                "routine pediatric developmental surveillance and age-appropriate interactive activities."
            )
        else:
            base = "Screening in progress. Complete pending assessment modalities to enable full risk synthesis."

        if not video_available:
            note = (
                " Note: Video assessment was not performed or video classifier was offline for this session. "
                "This assessment reflects caregiver behavioral questionnaire responses; "
                "multimodal automated classification is pending."
            )
            return base + note

        return base

    def try_integrate_if_ready(self, db: Session, assessment_id: str) -> Optional[Dict[str, Any]]:
        """
        Trigger multimodal integration automatically if both questionnaire and
        successful video assessment records exist for the given assessment_id.
        Returns the integration result dict, or None if not yet ready.
        """
        assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
        if assessment is None:
            return None

        has_questionnaire = (
            db.query(ScreeningTransaction)
            .filter(
                ScreeningTransaction.child_id == assessment.participant_id,
                ScreeningTransaction.models_evaluated.in_([
                    f"questionnaire_only:{assessment.id}",
                    f"integrated:{assessment.id}",
                    f"integrated_questionnaire_only:{assessment.id}",
                ]),
            )
            .first()
            is not None
        )
        latest_video = assessment.latest_video_assessment
        has_successful_video = latest_video is not None and latest_video.status == "success"

        if has_questionnaire and has_successful_video:
            return self.integrate(db=db, assessment_id=assessment_id)
        return None

    def integrate(self, db: Session, assessment_id: str) -> Dict[str, Any]:
        """
        Generate or refresh an integrated multimodal assessment result.
        Idempotent: Re-running updates the existing screening record in place and returns
        the exact same synthesized clinical result without duplicate records.
        """
        assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
        if assessment is None:
            raise ValueError(f"Assessment '{assessment_id}' not found.")

        # 1. Retrieve questionnaire screening linked to this assessment
        screening = (
            db.query(ScreeningTransaction)
            .filter(
                ScreeningTransaction.child_id == assessment.participant_id,
                ScreeningTransaction.models_evaluated.in_([
                    f"questionnaire_only:{assessment.id}",
                    f"integrated:{assessment.id}",
                    f"integrated_questionnaire_only:{assessment.id}",
                ]),
            )
            .first()
        )
        if screening is None:
            raise ValueError(
                f"Cannot integrate assessment: Questionnaire responses have not been submitted "
                f"for assessment '{assessment_id}'. Complete the questionnaire first."
            )

        # 2. Retrieve latest VideoAssessment attempt
        latest_video: Optional[VideoAssessment] = assessment.latest_video_assessment

        # 3. Retrieve associated cognitive game sessions
        game_sessions = self.get_associated_game_sessions(db, assessment)
        game_telemetry = self._extract_game_telemetry(game_sessions)

        # 4. Perform multimodal fusion using existing hybrid_fusion() and risk_level()
        q_score = float(screening.questionnaire_score)
        video_score = latest_video.video_score if (latest_video and latest_video.video_score is not None) else None
        video_conf = latest_video.video_confidence if (latest_video and latest_video.video_confidence is not None) else None

        if video_score is not None:
            fusion = hybrid_fusion(
                questionnaire_score=q_score,
                video_score=video_score,
                video_confidence=video_conf,
            )
            is_multimodal = True
            models_evaluated = f"integrated:{assessment.id}"
            explanation = (
                f"Integrated multimodal risk score is {fusion['hybrid_risk_score']:.2f} "
                f"({risk_level(fusion['hybrid_risk_score'])} risk), combining behavioral questionnaire "
                f"({q_score:.2f}, weight {fusion['alpha']:.2f}) and video computer vision analysis "
                f"({video_score:.2f}, weight {1.0 - fusion['alpha']:.2f})."
            )
        else:
            fusion = hybrid_fusion(
                questionnaire_score=q_score,
                video_score=None,
                video_confidence=None,
            )
            is_multimodal = False
            models_evaluated = f"integrated_questionnaire_only:{assessment.id}"
            explanation = (
                f"Integrated assessment risk score is {fusion['hybrid_risk_score']:.2f} "
                f"({risk_level(fusion['hybrid_risk_score'])} risk) based on behavioral questionnaire screening. "
                f"Video classifier prediction was unavailable (alpha=1.00)."
            )

        final_score = fusion["hybrid_risk_score"]
        final_risk = risk_level(final_score)
        rec_text = self._generate_clinical_recommendation(
            risk_tier=final_risk,
            is_multimodal=is_multimodal,
            video_available=(latest_video is not None and latest_video.video_score is not None),
        )

        # 5. Persist update in ScreeningTransaction (in-place idempotency)
        screening.video_score = round(video_score, 4) if video_score is not None else None
        screening.video_confidence = round(video_conf, 4) if video_conf is not None else None
        screening.hybrid_risk_score = round(final_score, 4)
        screening.risk_tier = final_risk
        screening.verification_status = latest_video.verification_status if latest_video else "not_applicable"
        screening.models_evaluated = models_evaluated
        if latest_video:
            screening.mediapipe_summary = json.dumps(latest_video.mediapipe_summary_json or {})
            screening.vit_summary = json.dumps({
                "dominant_emotion": latest_video.vit_dominant_emotion,
                "emotion_scores": latest_video.vit_emotion_scores or {},
                "interpretation": latest_video.vit_interpretation,
            })
        screening.explanation = explanation

        # 6. Update assessment lifecycle status
        assessment.status = "COMPLETED"
        if not assessment.completed_at:
            assessment.completed_at = datetime.datetime.utcnow()

        db.commit()
        db.refresh(screening)
        db.refresh(assessment)

        # 7. Structure integrated response
        video_payload = None
        if latest_video:
            video_payload = {
                "session_id": latest_video.session_id,
                "attempt_number": latest_video.attempt_number,
                "status": latest_video.status,
                "duration_seconds": latest_video.duration_seconds,
                "valid_frame_ratio": latest_video.valid_frame_ratio,
                "feature_count": latest_video.feature_count,
                "video_score": latest_video.video_score,
                "video_confidence": latest_video.video_confidence,
                "predicted_class": latest_video.predicted_class,
                "verification_status": latest_video.verification_status,
                "liveness_status": latest_video.liveness_status,
                "unverified_frames_excluded": latest_video.unverified_frames_excluded,
                "mediapipe": latest_video.mediapipe_summary_json or {},
                "vit": {
                    "dominant_emotion": latest_video.vit_dominant_emotion,
                    "emotion_scores": latest_video.vit_emotion_scores or {},
                    "interpretation": latest_video.vit_interpretation,
                },
                "detail": latest_video.detail,
            }

        return {
            "status": "Success",
            "assessment_id": assessment.id,
            "participant_id": assessment.participant_id,
            "assessment_status": assessment.status,
            "is_multimodal": is_multimodal,
            "models_evaluated": models_evaluated,
            "questionnaire": {
                "status": "COMPLETED",
                "score": round(q_score, 4),
                "risk_tier": risk_level(q_score),
            },
            "video": video_payload,
            "games": game_telemetry,
            "fusion": {
                "alpha": round(fusion["alpha"], 4),
                "questionnaire_weight": round(fusion["alpha"], 4),
                "video_weight": round(1.0 - fusion["alpha"], 4),
                "hybrid_risk_score": round(final_score, 4),
                "risk_tier": final_risk,
            },
            "explanation": explanation,
            "clinical_recommendation": rec_text,
            "disclaimer": "MindBloom is an experimental screening aid and not a diagnostic tool.",
        }

    def get_integrated_result(self, db: Session, assessment_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve existing integrated assessment result for assessment_id.
        Returns None if integration has not been generated yet.
        """
        assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
        if assessment is None:
            return None

        screening = (
            db.query(ScreeningTransaction)
            .filter(
                ScreeningTransaction.child_id == assessment.participant_id,
                ScreeningTransaction.models_evaluated.in_([
                    f"integrated:{assessment.id}",
                    f"integrated_questionnaire_only:{assessment.id}",
                ]),
            )
            .first()
        )
        if screening is None:
            return None

        latest_video = assessment.latest_video_assessment
        game_sessions = self.get_associated_game_sessions(db, assessment)
        game_telemetry = self._extract_game_telemetry(game_sessions)

        q_score = float(screening.questionnaire_score)
        v_score = screening.video_score
        v_conf = screening.video_confidence
        is_multimodal = v_score is not None

        fusion = hybrid_fusion(
            questionnaire_score=q_score,
            video_score=v_score,
            video_confidence=v_conf,
        )

        video_payload = None
        if latest_video:
            video_payload = {
                "session_id": latest_video.session_id,
                "attempt_number": latest_video.attempt_number,
                "status": latest_video.status,
                "duration_seconds": latest_video.duration_seconds,
                "valid_frame_ratio": latest_video.valid_frame_ratio,
                "feature_count": latest_video.feature_count,
                "video_score": latest_video.video_score,
                "video_confidence": latest_video.video_confidence,
                "predicted_class": latest_video.predicted_class,
                "verification_status": latest_video.verification_status,
                "liveness_status": latest_video.liveness_status,
                "unverified_frames_excluded": latest_video.unverified_frames_excluded,
                "mediapipe": latest_video.mediapipe_summary_json or {},
                "vit": {
                    "dominant_emotion": latest_video.vit_dominant_emotion,
                    "emotion_scores": latest_video.vit_emotion_scores or {},
                    "interpretation": latest_video.vit_interpretation,
                },
                "detail": latest_video.detail,
            }

        rec_text = self._generate_clinical_recommendation(
            risk_tier=screening.risk_tier,
            is_multimodal=is_multimodal,
            video_available=(latest_video is not None and latest_video.video_score is not None),
        )

        return {
            "status": "Success",
            "assessment_id": assessment.id,
            "participant_id": assessment.participant_id,
            "assessment_status": assessment.status,
            "is_multimodal": is_multimodal,
            "models_evaluated": screening.models_evaluated,
            "questionnaire": {
                "status": "COMPLETED",
                "score": round(q_score, 4),
                "risk_tier": risk_level(q_score),
            },
            "video": video_payload,
            "games": game_telemetry,
            "fusion": {
                "alpha": round(fusion["alpha"], 4),
                "questionnaire_weight": round(fusion["alpha"], 4),
                "video_weight": round(1.0 - fusion["alpha"], 4),
                "hybrid_risk_score": round(screening.hybrid_risk_score, 4),
                "risk_tier": screening.risk_tier,
            },
            "explanation": screening.explanation,
            "clinical_recommendation": rec_text,
            "disclaimer": "MindBloom is an experimental screening aid and not a diagnostic tool.",
        }

    def get_clinical_report(self, db: Session, assessment_id: str) -> Dict[str, Any]:
        """
        Generate complete, evidence-grounded clinical report for the assessment anchor.
        Transparently handles partial, missing, or pending assessment modalities without crashing.
        """
        assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
        if assessment is None:
            raise ValueError(f"Assessment '{assessment_id}' not found.")

        child = assessment.child
        if child is None:
            child = db.query(ChildProfile).filter(ChildProfile.id == assessment.participant_id).first()

        participant_info = {
            "id": assessment.participant_id,
            "name": child.name if child else "Unknown Participant",
            "age_months": child.age_months if child else None,
            "sex": child.sex if child else None,
            "family_history_asd": child.family_history_asd if child else False,
            "jaundice_history": child.jaundice_history if child else False,
        }

        # Questionnaire modality
        screening = (
            db.query(ScreeningTransaction)
            .filter(
                ScreeningTransaction.child_id == assessment.participant_id,
                ScreeningTransaction.models_evaluated.in_([
                    f"questionnaire_only:{assessment.id}",
                    f"integrated:{assessment.id}",
                    f"integrated_questionnaire_only:{assessment.id}",
                ]),
            )
            .first()
        )
        questionnaire_payload = None
        if screening:
            questionnaire_payload = {
                "status": "COMPLETED",
                "score": round(screening.questionnaire_score, 4),
                "risk_tier": risk_level(screening.questionnaire_score),
            }
        else:
            questionnaire_payload = {
                "status": "PENDING",
                "score": None,
                "risk_tier": None,
                "message": "Questionnaire has not been submitted for this assessment.",
            }

        # Video modality
        latest_video = assessment.latest_video_assessment
        video_payload = None
        if latest_video:
            video_payload = {
                "status": latest_video.status,
                "session_id": latest_video.session_id,
                "attempt_number": latest_video.attempt_number,
                "duration_seconds": latest_video.duration_seconds,
                "valid_frame_ratio": latest_video.valid_frame_ratio,
                "feature_count": latest_video.feature_count,
                "video_score": latest_video.video_score,
                "video_confidence": latest_video.video_confidence,
                "predicted_class": latest_video.predicted_class,
                "verification_status": latest_video.verification_status,
                "liveness_status": latest_video.liveness_status,
                "unverified_frames_excluded": latest_video.unverified_frames_excluded,
                "mediapipe": latest_video.mediapipe_summary_json or {},
                "vit": {
                    "dominant_emotion": latest_video.vit_dominant_emotion,
                    "emotion_scores": latest_video.vit_emotion_scores or {},
                    "interpretation": latest_video.vit_interpretation,
                },
                "detail": latest_video.detail,
            }
        else:
            video_payload = {
                "status": "PENDING",
                "video_score": None,
                "video_confidence": None,
                "verification_status": "not_conducted",
                "mediapipe": {},
                "vit": None,
                "message": "Video assessment has not been conducted for this assessment.",
            }

        # Cognitive games modality
        game_sessions = self.get_associated_game_sessions(db, assessment)
        game_telemetry = self._extract_game_telemetry(game_sessions)

        # Integration & Fusion synthesis
        is_integrated = screening is not None and (
            screening.models_evaluated.startswith("integrated:")
            or screening.models_evaluated.startswith("integrated_questionnaire_only:")
        )
        is_multimodal = screening is not None and screening.video_score is not None

        fusion_payload = None
        composite_score = None
        overall_risk_tier = None
        if is_integrated and screening:
            composite_score = screening.hybrid_risk_score
            overall_risk_tier = screening.risk_tier
            fusion_payload = {
                "hybrid_risk_score": round(screening.hybrid_risk_score, 4),
                "risk_tier": screening.risk_tier,
                "questionnaire_score": round(screening.questionnaire_score, 4),
                "video_score": round(screening.video_score, 4) if screening.video_score is not None else None,
                "video_confidence": round(screening.video_confidence, 4) if screening.video_confidence is not None else None,
                "alpha": 1.0 if screening.video_score is None else hybrid_fusion(screening.questionnaire_score, screening.video_score, screening.video_confidence)["alpha"],
            }
        elif screening:
            composite_score = screening.questionnaire_score
            overall_risk_tier = screening.risk_tier

        rec_text = self._generate_clinical_recommendation(
            risk_tier=overall_risk_tier or "PENDING",
            is_multimodal=is_multimodal,
            video_available=(latest_video is not None and latest_video.video_score is not None),
        )

        return {
            "status": "Success",
            "assessment_id": assessment.id,
            "participant": participant_info,
            "assessment_status": assessment.status,
            "created_at": assessment.created_at.isoformat() if assessment.created_at else None,
            "completed_at": assessment.completed_at.isoformat() if assessment.completed_at else None,
            "is_integrated": is_integrated,
            "is_multimodal": is_multimodal,
            "composite_score": round(composite_score, 4) if composite_score is not None else None,
            "risk_tier": overall_risk_tier,
            "modalities": {
                "questionnaire": questionnaire_payload,
                "video": video_payload,
                "games": game_telemetry,
            },
            "fusion": fusion_payload,
            "clinical_recommendation": rec_text,
            "disclaimer": "MindBloom is an experimental screening aid and not a diagnostic tool.",
        }
