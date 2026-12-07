from unittest.mock import MagicMock
import numpy as np

from app.video.experimental_autismbd import (
    EXPERIMENTAL_4_FEATURES,
    ExperimentalAutismBDModel,
)


def _valid_feats():
    return {
        "ear_mean": 0.27,
        "ear_variance": 0.004,
        "blink_rate_per_min": 12.0,
        "blink_duration_mean": 0.25,
    }


def test_real_model_loads_and_predicts():
    model = ExperimentalAutismBDModel()
    assert model.is_available() is True
    res = model.predict(_valid_feats())
    assert res["available"] is True
    assert 0.0 <= res["experimental_score"] <= 1.0
    assert res["predicted_class"] in (0, 1)
    assert "not a clinical diagnosis" in res["disclaimer"].lower()


def test_exact_feature_ordering():
    mock_est = MagicMock()
    mock_est.predict_proba.return_value = np.array([[0.3, 0.7]])
    model = ExperimentalAutismBDModel(model_path="/nonexistent/path.pkl")
    model._estimator = mock_est

    feats = {
        "blink_duration_mean": 0.4,
        "blink_rate_per_min": 15.0,
        "ear_variance": 0.002,
        "ear_mean": 0.25,
        "extra_ignored": 999.0,
    }
    res = model.predict(feats)
    assert res["available"] is True
    passed_X = mock_est.predict_proba.call_args[0][0]
    assert passed_X.shape == (1, 4)
    assert list(passed_X[0]) == [feats[k] for k in EXPERIMENTAL_4_FEATURES]


def test_missing_feature_rejected():
    model = ExperimentalAutismBDModel()
    feats = _valid_feats()
    del feats["ear_variance"]
    res = model.predict(feats)
    assert res["available"] is False
    assert "missing_feature:ear_variance" in res["reason"]


def test_nan_and_inf_rejected():
    model = ExperimentalAutismBDModel()
    for bad in (float("nan"), float("inf"), float("-inf")):
        feats = _valid_feats()
        feats["blink_rate_per_min"] = bad
        res = model.predict(feats)
        assert res["available"] is False
        assert "non_finite_feature" in res["reason"]


def test_missing_model_file_fallback():
    model = ExperimentalAutismBDModel(model_path="/nonexistent/experimental.pkl")
    assert model.is_available() is False
    res = model.predict(_valid_feats())
    assert res["available"] is False
    assert res["reason"] == "model_not_available"


def test_inference_failure_handled_safely():
    mock_est = MagicMock()
    mock_est.predict_proba.side_effect = RuntimeError("boom")
    model = ExperimentalAutismBDModel(model_path="/nonexistent/path.pkl")
    model._estimator = mock_est
    res = model.predict(_valid_feats())
    assert res["available"] is False
    assert res["reason"] == "inference_error"


def test_run_video_session_attaches_experimental_prediction_without_affecting_prod():
    from unittest.mock import patch
    from app.video.service import run_video_session
    from tests.video.test_service import _FakeFrame, _fake_landmark_result

    mock_cap = MagicMock()
    mock_cap.frames.return_value = [_FakeFrame(i) for i in range(60)]
    mock_mp = MagicMock()
    mock_mp.process_frame.return_value = _fake_landmark_result(face_detected=True)
    mock_model = MagicMock()
    mock_model.is_available.return_value = False

    with patch("app.video.service.VideoCaptureSession") as mc, \
         patch("app.video.service.MediaPipeProcessor") as mm, \
         patch("app.video.service.get_video_model", return_value=mock_model):
        mc.return_value.__enter__.return_value = mock_cap
        mm.return_value.__enter__.return_value = mock_mp

        res = run_video_session(source=0, duration_seconds=1, enforce_verification=False)
        assert res.status == "video_model_not_available"
        assert res.video_score is None
        assert res.predicted_class is None
        assert res.experimental_video_prediction is not None
        assert res.experimental_video_prediction["available"] is True
