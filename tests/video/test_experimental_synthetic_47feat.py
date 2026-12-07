from app.video.experimental_synthetic_47feat import ExperimentalSynthetic47Model
from app.video.features import VIDEO_FEATURES


def _valid_47():
    return {k: 0.25 for k in VIDEO_FEATURES}


def test_synthetic_47_model_loads_and_predicts():
    m = ExperimentalSynthetic47Model()
    assert m.is_available() is True
    res = m.predict(_valid_47())
    assert res["available"] is True
    assert res["predicted_class"] in (0, 1)
    assert 0.0 <= res["experimental_score"] <= 1.0
    assert "synthetic" in res["disclaimer"].lower()


def test_synthetic_47_rejects_missing_and_non_finite():
    m = ExperimentalSynthetic47Model()
    feats = _valid_47()
    del feats[VIDEO_FEATURES[0]]
    res = m.predict(feats)
    assert res["available"] is False
    assert "missing_feature" in res["reason"]

    feats2 = _valid_47()
    feats2[VIDEO_FEATURES[5]] = float("nan")
    res2 = m.predict(feats2)
    assert res2["available"] is False
    assert "non_finite_feature" in res2["reason"]


def test_synthetic_47_missing_model_file():
    m = ExperimentalSynthetic47Model(model_path="/nonexistent/synth47.pkl")
    assert m.is_available() is False
    res = m.predict(_valid_47())
    assert res["available"] is False
    assert res["reason"] == "model_not_available"
