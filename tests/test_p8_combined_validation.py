"""
test_p8_combined_validation.py
─────────────────────────────────────────────────────────────────────────────
MindBloom P8 — Combined Model Validation Engineering Harness.

Validates the multimodal integration, mathematical fusion bounds, schema contracts,
missing model handling, game telemetry isolation, and differences between fixed
and dynamic fusion implementations.

All tests operate using isolated in-memory fixtures and synthetic inputs only.
No live database records are modified, and no real-world clinical claims are made.
"""

import math
import os
import pytest
import numpy as np
from datetime import datetime, timezone
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, User, ChildProfile, Assessment, VideoAssessment, GameSession, ScreeningTransaction
from app.auth import hash_password
from app.questionnaire import FEATURE_ORDER, QUESTIONS
from app.preprocess import MODELS_DIR
from app.video.config import VIDEO_MODEL_PATH
from app.video.features import VIDEO_FEATURES, VIDEO_FEATURE_SCHEMA
from app.video.model import VideoModel
from app.video.fusion import hybrid_fusion, get_alpha, ALPHA_FLOOR, ALPHA_CEILING
from app.fusion import fixed_fusion, combine_scores as fixed_combine_scores
from app.assessment_services import IntegratedAssessmentService
from app.utils import risk_level


# =========================================================================
# FIXTURES
# =========================================================================

@pytest.fixture
def in_memory_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture
def mock_assessment_fixture(in_memory_db):
    """
    Creates an isolated in-memory assessment for child 101 with caregiver 201.
    """
    db = in_memory_db
    caregiver = User(
        id=201,
        email="caregiver.p8@mindbloom.test",
        hashed_password=hash_password("Password123!"),
        role="CAREGIVER",
        is_active=True,
    )
    child = ChildProfile(
        id=101,
        user_id=201,
        name="Validation Test Child",
        age_months=48,
        sex="Female",
        family_history_asd=False,
        jaundice_history=False,
    )
    asm = Assessment(
        id="asm_p8_val_001",
        participant_id=101,
        status="QUESTIONNAIRE_COMPLETED",
        created_at=datetime.now(timezone.utc),
    )
    db.add_all([caregiver, child, asm])
    db.commit()
    return db, asm


# =========================================================================
# TEST SUITE 1: QUESTIONNAIRE-ONLY FUSION COLLAPSE
# =========================================================================

class TestQuestionnaireOnlyFusion:
    """
    When video_score or confidence is unavailable, alpha must be 1.0 and
    the hybrid risk score must remain identical to the questionnaire score.
    """

    @pytest.mark.parametrize("q_score", [0.0, 0.15, 0.42, 0.778, 1.0])
    def test_fusion_collapses_to_questionnaire_when_video_score_is_none(self, q_score):
        res = hybrid_fusion(
            questionnaire_score=q_score,
            video_score=None,
            video_confidence=0.85,
        )
        assert res["alpha"] == 1.0
        assert res["hybrid_risk_score"] == pytest.approx(q_score, abs=1e-5)
        assert res["video_score"] is None

    @pytest.mark.parametrize("video_score", [0.2, 0.5, 0.8])
    def test_fusion_when_confidence_is_none_gives_full_weight_to_questionnaire(self, video_score):
        q_score = 0.65
        alpha = get_alpha(None)
        assert alpha == 1.0

        res = hybrid_fusion(
            questionnaire_score=q_score,
            video_score=video_score,
            video_confidence=None,
        )
        assert res["alpha"] == 1.0
        assert res["hybrid_risk_score"] == pytest.approx(q_score, abs=1e-5)


# =========================================================================
# TEST SUITE 2: FUSION MATHEMATICS & BOUNDS (SYNTHETIC INPUTS)
# =========================================================================

class TestFusionMathematicsAndBounds:
    """
    Evaluates boundary conditions, monotonic scaling, and confidence weighting
    using synthetic in-memory unit-test inputs.
    """

    def test_boundary_zero_and_one(self):
        # Both modalities minimum
        res_zero = hybrid_fusion(0.0, 0.0, 0.5)
        assert res_zero["hybrid_risk_score"] == pytest.approx(0.0, abs=1e-5)

        # Both modalities maximum
        res_one = hybrid_fusion(1.0, 1.0, 0.5)
        assert res_one["hybrid_risk_score"] == pytest.approx(1.0, abs=1e-5)

    def test_alpha_bounds_strictly_within_configured_floor_and_ceiling(self):
        for c in np.linspace(0.0, 1.0, 21):
            alpha = get_alpha(float(c))
            assert ALPHA_FLOOR <= alpha <= ALPHA_CEILING
            assert 0.4 <= alpha <= 0.9

    def test_alpha_monotonicity_with_confidence(self):
        # As video confidence increases, alpha (questionnaire weight) must monotonically decrease
        confidences = np.linspace(0.0, 1.0, 20)
        alphas = [get_alpha(float(c)) for c in confidences]
        for i in range(len(alphas) - 1):
            assert alphas[i] >= alphas[i + 1], "Alpha must decrease as video confidence increases"

    def test_monotonicity_with_questionnaire_score(self):
        # For fixed video score and confidence, increasing questionnaire score must increase hybrid score
        q_scores = np.linspace(0.0, 1.0, 20)
        v_score = 0.5
        conf = 0.7
        hybrid_scores = [
            hybrid_fusion(float(q), v_score, conf)["hybrid_risk_score"]
            for q in q_scores
        ]
        for i in range(len(hybrid_scores) - 1):
            assert hybrid_scores[i] <= hybrid_scores[i + 1]

    def test_extreme_inputs_are_clipped_without_nan_or_inf(self):
        # Negative scores and >1.0 scores must be clipped to [0, 1] safely
        res = hybrid_fusion(-0.5, 1.5, 2.0)
        assert not math.isnan(res["hybrid_risk_score"])
        assert not math.isinf(res["hybrid_risk_score"])
        assert 0.0 <= res["hybrid_risk_score"] <= 1.0


# =========================================================================
# TEST SUITE 3: FEATURE SCHEMAS AGAINST RUNTIME DEFINITIONS
# =========================================================================

class TestFeatureSchemasAgainstRuntime:
    """
    Verifies that the questionnaire has 32 features and video has 47 features
    matching their exact runtime definitions, and that the sets are disjoint.
    """

    def test_questionnaire_feature_schema_count_and_types(self):
        assert len(FEATURE_ORDER) == 32
        assert len(set(FEATURE_ORDER)) == 32, "Questionnaire feature names must be unique"
        assert len(QUESTIONS) == 10
        # Check presence of key clinical domains
        assert "A1_Score" in FEATURE_ORDER
        assert "A10_Score" in FEATURE_ORDER
        assert "social_communication_delay" in FEATURE_ORDER
        assert "repetitive_behaviors_score" in FEATURE_ORDER
        assert "first_words_months" in FEATURE_ORDER

    def test_video_feature_schema_count_and_types(self):
        assert len(VIDEO_FEATURES) == 47
        assert len(set(VIDEO_FEATURES)) == 47, "Video feature names must be unique"
        assert len(VIDEO_FEATURE_SCHEMA) == 47

        schema_names = [f["name"] for f in VIDEO_FEATURE_SCHEMA]
        assert schema_names == VIDEO_FEATURES

        # Verify representation across all 6 behavioral domains
        gaze_features = [f for f in VIDEO_FEATURES if f.startswith("gaze_")]
        blink_features = [f for f in VIDEO_FEATURES if f.startswith("blink_") or f.startswith("ear_")]
        head_features = [f for f in VIDEO_FEATURES if any(k in f for k in ("yaw", "pitch", "roll", "head_movement"))]
        facial_movement = [f for f in VIDEO_FEATURES if any(k in f for k in ("facial_movement", "mouth_movement", "eyebrow_movement"))]
        emotion_features = [f for f in VIDEO_FEATURES if f.startswith("emotion_") or f in ("dominant_emotion_switch_rate", "deepface_success_ratio")]

        assert len(gaze_features) == 8
        assert len(blink_features) == 6
        assert len(head_features) == 8
        assert len(facial_movement) == 7
        assert len(emotion_features) == 17
        assert "valid_frame_ratio" in VIDEO_FEATURES

    def test_questionnaire_and_video_features_are_disjoint(self):
        overlap = set(FEATURE_ORDER).intersection(set(VIDEO_FEATURES))
        assert len(overlap) == 0, f"Expected disjoint feature spaces, but found overlap: {overlap}"


# =========================================================================
# TEST SUITE 4: GAME TELEMETRY ISOLATION
# =========================================================================

class TestGameTelemetryIsolation:
    """
    Verifies that cognitive game performance metrics (e.g. 100% or 0% accuracy)
    are strictly isolated from clinical diagnostic risk score calculations.
    """

    def test_game_sessions_do_not_alter_integrated_risk_score(self, mock_assessment_fixture):
        db, asm = mock_assessment_fixture
        service = IntegratedAssessmentService()

        # Add initial questionnaire screening
        q_score = 0.778
        screening = ScreeningTransaction(
            child_id=asm.participant_id,
            questionnaire_score=q_score,
            video_score=None,
            video_confidence=None,
            hybrid_risk_score=q_score,
            risk_tier=risk_level(q_score),
            models_evaluated=f"questionnaire_only:{asm.id}",
            explanation="Initial questionnaire screening",
        )
        db.add(screening)
        db.commit()

        # 1. Run integration with 0 game sessions
        res_no_games = service.integrate(db, asm.id)
        assert res_no_games["fusion"]["hybrid_risk_score"] == pytest.approx(q_score, abs=1e-4)
        assert res_no_games["games"]["total_sessions"] == 0

        # 2. Add 4 perfect game sessions (100% accuracy)
        for i in range(4):
            session = GameSession(
                session_id=f"asm_{asm.id}_gs_high_{i}",
                child_id=asm.participant_id,
                game_id=f"game-{i}",
                game_name=f"Game {i}",
                status="COMPLETED",
                accuracy=100.0,
                reaction_time_ms=1200.0,
                started_at=datetime.now(timezone.utc),
            )
            db.add(session)
        db.commit()

        res_perfect_games = service.integrate(db, asm.id)
        assert res_perfect_games["games"]["total_sessions"] == 4
        assert res_perfect_games["games"]["average_accuracy"] == 100.0
        # Risk score must remain strictly unchanged
        assert res_perfect_games["fusion"]["hybrid_risk_score"] == pytest.approx(q_score, abs=1e-4)

        # 3. Add 4 failing game sessions (0% accuracy)
        for i in range(4):
            session = GameSession(
                session_id=f"asm_{asm.id}_gs_low_{i}",
                child_id=asm.participant_id,
                game_id=f"game-fail-{i}",
                game_name=f"Failing Game {i}",
                status="COMPLETED",
                accuracy=0.0,
                reaction_time_ms=5000.0,
                started_at=datetime.now(timezone.utc),
            )
            db.add(session)
        db.commit()

        res_mixed_games = service.integrate(db, asm.id)
        assert res_mixed_games["games"]["total_sessions"] == 8
        assert res_mixed_games["games"]["average_accuracy"] == 50.0
        # Risk score still remains completely invariant
        assert res_mixed_games["fusion"]["hybrid_risk_score"] == pytest.approx(q_score, abs=1e-4)


# =========================================================================
# TEST SUITE 5: MISSING VIDEO MODEL HANDLING
# =========================================================================

class TestMissingVideoModelHandling:
    """
    Verifies that when video_model.pkl is absent, the system transparently reports
    video_model_not_available and sets video_score to None.
    """

    def test_video_model_availability_check(self):
        model = VideoModel()
        # Verify that if models/video_model.pkl does not exist, is_available returns False
        if not os.path.exists(VIDEO_MODEL_PATH):
            assert model.is_available() is False
            prediction = model.predict([0.5] * 47)
            assert prediction is None

    def test_video_assessment_status_with_offline_model(self, mock_assessment_fixture):
        db, asm = mock_assessment_fixture
        service = IntegratedAssessmentService()

        # Add questionnaire
        screening = ScreeningTransaction(
            child_id=asm.participant_id,
            questionnaire_score=0.778,
            video_score=None,
            hybrid_risk_score=0.778,
            risk_tier="High",
            models_evaluated=f"questionnaire_only:{asm.id}",
        )
        # Add video assessment with status video_model_not_available
        video_asm = VideoAssessment(
            assessment_id=asm.id,
            session_id=f"vsession_{asm.id}_test",
            attempt_number=1,
            status="video_model_not_available",
            duration_seconds=16.0,
            valid_frame_ratio=1.0,
            feature_count=47,
            mediapipe_summary_json={"gaze_mean": 0.5},
            vit_dominant_emotion="neutral",
            vit_emotion_scores={"neutral": 0.95},
            video_score=None,
            video_confidence=None,
            verification_status="verified",
            video_report_json={"status": "video_model_not_available"},
            created_at=datetime.now(timezone.utc),
        )
        db.add_all([screening, video_asm])
        db.commit()

        result = service.integrate(db, asm.id)
        assert result["video"]["status"] == "video_model_not_available"
        assert result["video"]["video_score"] is None
        assert result["video"]["video_confidence"] is None


# =========================================================================
# TEST SUITE 6: INTEGRATED ASSESSMENT MULTIMODAL CLAIM PREVENTION
# =========================================================================

class TestMultimodalClaimPrevention:
    """
    Verifies that questionnaire-only assessments never claim validated
    multimodal classification in the integrated response or clinical report.
    """

    def test_questionnaire_only_results_never_claim_multimodal(self, mock_assessment_fixture):
        db, asm = mock_assessment_fixture
        service = IntegratedAssessmentService()

        screening = ScreeningTransaction(
            child_id=asm.participant_id,
            questionnaire_score=0.778,
            video_score=None,
            hybrid_risk_score=0.778,
            risk_tier="High",
            models_evaluated=f"questionnaire_only:{asm.id}",
        )
        db.add(screening)
        db.commit()

        integrated = service.integrate(db, asm.id)
        assert integrated["is_multimodal"] is False
        assert integrated["models_evaluated"] == f"integrated_questionnaire_only:{asm.id}"
        assert "Video classifier prediction was unavailable" in integrated["explanation"]
        assert "multimodal automated classification is pending" in integrated["clinical_recommendation"]

        report = service.get_clinical_report(db, asm.id)
        assert report["is_multimodal"] is False
        assert report["composite_score"] == 0.778
        assert "multimodal automated classification is pending" in report["clinical_recommendation"]


# =========================================================================
# TEST SUITE 7: COMPARISON OF FUSION IMPLEMENTATIONS
# =========================================================================

class TestFusionImplementationsComparison:
    """
    Tests both backend/app/fusion.py and backend/app/video/fusion.py,
    verifying their mathematical differences and edge cases.
    """

    def test_fixed_fusion_vs_dynamic_hybrid_fusion_differences(self):
        rq = 0.8
        rv = 0.4

        # 1. Fixed weight fusion: always uses 60% questionnaire / 40% video regardless of confidence
        fixed_res = fixed_fusion(rq, rv, q_weight=0.6, v_weight=0.4)
        expected_fixed = 0.6 * rq + 0.4 * rv  # 0.48 + 0.16 = 0.64
        assert fixed_res["hybrid_risk_score"] == pytest.approx(expected_fixed, abs=1e-4)
        assert fixed_res["q_weight"] == 0.6
        assert fixed_res["v_weight"] == 0.4

        # Scalar helper
        assert fixed_combine_scores(rq, rv) == pytest.approx(expected_fixed, abs=1e-4)

        # 2. Dynamic hybrid fusion with high confidence (c = 1.0):
        # Alpha reaches ALPHA_FLOOR (0.4), so questionnaire weight is 40% and video is 60%
        high_conf_res = hybrid_fusion(rq, rv, video_confidence=1.0)
        assert high_conf_res["alpha"] == 0.4
        expected_dynamic_high = 0.4 * rq + 0.6 * rv  # 0.32 + 0.24 = 0.56
        assert high_conf_res["hybrid_risk_score"] == pytest.approx(expected_dynamic_high, abs=1e-4)

        # 3. Dynamic hybrid fusion with low confidence (c = 0.0):
        # Alpha reaches ALPHA_CEILING (0.9), so questionnaire weight is 90% and video is 10%
        low_conf_res = hybrid_fusion(rq, rv, video_confidence=0.0)
        assert low_conf_res["alpha"] == 0.9
        expected_dynamic_low = 0.9 * rq + 0.1 * rv  # 0.72 + 0.04 = 0.76
        assert low_conf_res["hybrid_risk_score"] == pytest.approx(expected_dynamic_low, abs=1e-4)

        # Difference demonstration:
        # At high confidence, dynamic gives video more weight than fixed (60% vs 40%)
        # At low confidence, dynamic gives video much less weight than fixed (10% vs 40%)
        assert high_conf_res["hybrid_risk_score"] < fixed_res["hybrid_risk_score"]
        assert low_conf_res["hybrid_risk_score"] > fixed_res["hybrid_risk_score"]

    def test_both_implementations_collapse_identically_when_video_is_absent(self):
        rq = 0.75
        fixed_res = fixed_fusion(rq, None)
        dynamic_res = hybrid_fusion(rq, None)

        assert fixed_res["hybrid_risk_score"] == rq
        assert dynamic_res["hybrid_risk_score"] == rq
        assert fixed_res["v_weight"] == 0.0
        assert dynamic_res["alpha"] == 1.0
