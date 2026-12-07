"""
Isolated loader and inference adapter for the experimental AutismBD 4-feature SVM model.
Completely separate from MindBloom's production 47-feature VideoModel and hybrid_fusion().
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)

EXPERIMENTAL_4_FEATURES: Tuple[str, ...] = (
    "ear_mean",
    "ear_variance",
    "blink_rate_per_min",
    "blink_duration_mean",
)

DEFAULT_EXPERIMENTAL_MODEL_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "video_research",
        "autismbd_4feat",
        "experimental_autismbd_4feat.pkl",
    )
)

DISCLAIMER = "Experimental research estimate only (AutismBD 4-feature SVM) — not a clinical diagnosis."


class ExperimentalAutismBDModel:
    """Isolated wrapper around experimental_autismbd_4feat.pkl."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path or DEFAULT_EXPERIMENTAL_MODEL_PATH
        self._estimator = None
        self._try_load()

    def _try_load(self) -> None:
        if not os.path.exists(self.model_path):
            self._estimator = None
            return
        try:
            self._estimator = joblib.load(self.model_path)
        except Exception as exc:
            logger.warning("Failed to load experimental AutismBD model: %s", exc)
            self._estimator = None

    def is_available(self) -> bool:
        return self._estimator is not None

    def _unavailable(self, reason: str) -> Dict[str, Any]:
        return {
            "available": False,
            "experimental_score": None,
            "predicted_class": None,
            "model_name": "experimental_autismbd_4feat_svm",
            "disclaimer": DISCLAIMER,
            "reason": reason,
        }

    def predict(self, feats: Dict[str, Any]) -> Dict[str, Any]:
        if self._estimator is None:
            return self._unavailable("model_not_available")
        if not isinstance(feats, dict):
            return self._unavailable("invalid_input_type")

        vec = []
        for key in EXPERIMENTAL_4_FEATURES:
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
            probs = self._estimator.predict_proba(X)
            if probs is None or np.asarray(probs).shape != (1, 2):
                return self._unavailable("invalid_prediction_shape")
            score = float(probs[0][1])
            if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                return self._unavailable("invalid_probability")
            pred_cls = int(score >= 0.5)
        except Exception as exc:
            logger.warning("Experimental AutismBD inference failed: %s", exc)
            return self._unavailable("inference_error")

        return {
            "available": True,
            "experimental_score": round(score, 4),
            "predicted_class": pred_cls,
            "model_name": "experimental_autismbd_4feat_svm",
            "disclaimer": DISCLAIMER,
        }
