"""
Isolated loader and inference adapter for the experimental 47-feature synthetic model.
Completely separate from MindBloom's production video_model.pkl, AutismBD 4-feat, and hybrid_fusion().
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, Optional

import joblib
import numpy as np

from app.video.features import VIDEO_FEATURES

logger = logging.getLogger(__name__)

DEFAULT_SYNTHETIC_47_MODEL_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "video_research",
        "synthetic_47feat",
        "mindbloom_synthetic_47feat_model.pkl",
    )
)

DISCLAIMER = "Experimental synthetic-data model prediction — for demonstration only, not a clinical diagnosis."


class ExperimentalSynthetic47Model:
    """Isolated wrapper around mindbloom_synthetic_47feat_model.pkl."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path or DEFAULT_SYNTHETIC_47_MODEL_PATH
        self._estimator = None
        self._try_load()

    def _try_load(self) -> None:
        if not os.path.exists(self.model_path):
            self._estimator = None
            return
        try:
            self._estimator = joblib.load(self.model_path)
        except Exception as exc:
            logger.warning("Failed to load experimental synthetic 47-feature model: %s", exc)
            self._estimator = None

    def is_available(self) -> bool:
        return self._estimator is not None

    def _unavailable(self, reason: str) -> Dict[str, Any]:
        return {
            "available": False,
            "experimental_score": None,
            "predicted_class": None,
            "model_name": "experimental_synthetic_47feat",
            "disclaimer": DISCLAIMER,
            "reason": reason,
        }

    def predict(self, feats: Dict[str, Any]) -> Dict[str, Any]:
        if self._estimator is None:
            return self._unavailable("model_not_available")
        if not isinstance(feats, dict):
            return self._unavailable("invalid_input_type")

        vec = []
        for key in VIDEO_FEATURES:
            if key not in feats or feats[key] is None:
                return self._unavailable(f"missing_feature:{key}")
            try:
                val = float(feats[key])
            except (TypeError, ValueError):
                return self._unavailable(f"invalid_feature_value:{key}")
            if not math.isfinite(val):
                return self._unavailable(f"non_finite_feature:{key}")
            vec.append(val)

        X = np.array([vec], dtype=np.float64)
        try:
            pred_cls = int(self._estimator.predict(X)[0])
            score: Optional[float] = None
            if hasattr(self._estimator, "predict_proba"):
                probs = self._estimator.predict_proba(X)
                if probs is not None and np.asarray(probs).shape == (1, 2):
                    s = float(probs[0][1])
                    if math.isfinite(s) and 0.0 <= s <= 1.0:
                        score = round(s, 4)
        except Exception as exc:
            logger.warning("Experimental synthetic 47-feature inference failed: %s", exc)
            return self._unavailable("inference_error")

        return {
            "available": True,
            "experimental_score": score,
            "predicted_class": pred_cls,
            "model_name": "experimental_synthetic_47feat",
            "disclaimer": DISCLAIMER,
        }
