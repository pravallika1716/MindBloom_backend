import uuid
from app.database import SessionLocal, Base, engine, User, ChildProfile, Assessment, VideoAssessment, ScreeningTransaction
from app.assessment_services import IntegratedAssessmentService
from app.auth import ROLE_CAREGIVER


def _setup_child_and_assessment(db):
    Base.metadata.create_all(bind=engine)
    user = User(
        email=f"autoint_{uuid.uuid4().hex[:8]}@example.com",
        hashed_password="dummy",
        role=ROLE_CAREGIVER,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    child = ChildProfile(name="AutoInt Child", age_months=48, sex="M", user_id=user.id)
    db.add(child)
    db.commit()
    db.refresh(child)
    asm = Assessment(id=f"asm_{uuid.uuid4().hex[:16]}", participant_id=child.id, status="INITIATED")
    db.add(asm)
    db.commit()
    return child, asm


def test_auto_integration_video_then_questionnaire_and_idempotency():
    db = SessionLocal()
    try:
        child, asm = _setup_child_and_assessment(db)
        svc = IntegratedAssessmentService()

        # 1. Video only -> not ready
        va = VideoAssessment(
            assessment_id=asm.id,
            session_id=f"vid_{uuid.uuid4().hex[:12]}",
            attempt_number=1,
            status="success",
            video_score=1.0,
            video_confidence=1.0,
            predicted_class=1,
        )
        db.add(va)
        db.commit()
        assert svc.try_integrate_if_ready(db, asm.id) is None

        # 2. Questionnaire added -> auto-integrates with actual scores
        tx = ScreeningTransaction(
            child_id=child.id,
            questionnaire_score=0.773,
            video_score=None,
            video_confidence=None,
            hybrid_risk_score=0.773,
            risk_tier="High",
            models_evaluated=f"questionnaire_only:{asm.id}",
        )
        db.add(tx)
        db.commit()

        res1 = svc.try_integrate_if_ready(db, asm.id)
        assert res1 is not None
        assert res1["fusion"]["hybrid_risk_score"] == 0.9092

        # 3. Repeated calls -> idempotent, no duplicate integrated transactions
        res2 = svc.try_integrate_if_ready(db, asm.id)
        assert res2["fusion"]["hybrid_risk_score"] == 0.9092
        count = db.query(ScreeningTransaction).filter(
            ScreeningTransaction.models_evaluated == f"integrated:{asm.id}"
        ).count()
        assert count == 1

        # 4. Report API returns integrated result
        report = svc.get_clinical_report(db, asm.id)
        assert report["fusion"]["hybrid_risk_score"] == 0.9092
        assert report["fusion"]["video_score"] == 1.0
    finally:
        db.close()


def test_auto_integration_questionnaire_then_video_and_single_modality():
    db = SessionLocal()
    try:
        child, asm = _setup_child_and_assessment(db)
        svc = IntegratedAssessmentService()

        # 1. Questionnaire only -> not ready
        tx = ScreeningTransaction(
            child_id=child.id,
            questionnaire_score=0.5,
            video_score=None,
            video_confidence=None,
            hybrid_risk_score=0.5,
            risk_tier="Moderate",
            models_evaluated=f"questionnaire_only:{asm.id}",
        )
        db.add(tx)
        db.commit()
        assert svc.try_integrate_if_ready(db, asm.id) is None

        # 2. Video added -> auto-integrates
        va = VideoAssessment(
            assessment_id=asm.id,
            session_id=f"vid_{uuid.uuid4().hex[:12]}",
            attempt_number=1,
            status="success",
            video_score=0.8,
            video_confidence=1.0,
            predicted_class=1,
        )
        db.add(va)
        db.commit()

        res = svc.try_integrate_if_ready(db, asm.id)
        assert res is not None
        # 0.4 * 0.5 + 0.6 * 0.8 = 0.68
        assert res["fusion"]["hybrid_risk_score"] == 0.68
    finally:
        db.close()
