"""
app/video/model.py
─────────────────────────────────────────────────────────────────────────────
Loads and runs the VIDEO Random Forest classifier — a separate model
artifact from the existing questionnaire model (models/best_model.pkl).

This is the ONLY place in the video module where a classification decision
is made. MediaPipe/DeepFace/OpenCV never classify anything themselves (see
package docstring in app/video/__init__.py).

IMPORTANT per §15/§17 of spec: if models/video_model.pkl does not exist
(because no labeled video-derived training dataset exists yet — see
train_video.py), this module does NOT fabricate a score. Callers must check
`is_available()` and surface `video_model_not_available` rather than a fake
prediction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np

from app.video.config import VIDEO_MODEL_PATH, VIDEO_SCALER_PATH
from app.video.features import load_feature_schema, feature_dict_to_vector

logger = logging.getLogger(__name__)


@dataclass
class VideoPrediction:
    video_score: float          # Rv = P(ASD-class), per §17
    video_confidence: float     # see §18 — max class probability, NOT a calibrated confidence
    predicted_class: int        # 0 = non-ASD, 1 = ASD


def _has_internal_scaler(estimator) -> bool:
    """Return True if estimator is a Pipeline with a scaler or wraps one (e.g. CalibratedClassifierCV)."""
    if estimator is None:
        return False
    if hasattr(estimator, "named_steps") and "scaler" in getattr(estimator, "named_steps", {}):
        return True
    inner = getattr(estimator, "estimator", None)
    if inner is not None and _has_internal_scaler(inner):
        return True
    calibrated = getattr(estimator, "calibrated_classifiers_", None)
    if calibrated:
        for cal in calibrated:
            if _has_internal_scaler(getattr(cal, "estimator", None)):
                return True
    return False


class VideoModel:
    """Lazily loads model + scaler + feature schema once, reused across requests."""

    def __init__(self):
        self._model = None
        self._scaler = None
        self._feature_order = None
        self._load_attempted = False

    def reload(self) -> None:
        """Reset cached load state so updated artifacts can be loaded cleanly."""
        self._model = None
        self._scaler = None
        self._feature_order = None
        self._load_attempted = False

    def _try_load(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            self._model = joblib.load(VIDEO_MODEL_PATH)
            logger.info("Loaded video model from %s", VIDEO_MODEL_PATH)
        except FileNotFoundError:
            logger.warning(
                "Video model not found at %s. Video predictions will be "
                "unavailable until train_video.py is run with real labeled "
                "video-derived data.", VIDEO_MODEL_PATH,
            )
            self._model = None
        except Exception as exc:
            logger.error("Failed to load video model: %s", exc)
            self._model = None

        try:
            self._scaler = joblib.load(VIDEO_SCALER_PATH)
        except FileNotFoundError:
            self._scaler = None
        except Exception as exc:
            logger.error("Failed to load video scaler: %s", exc)
            self._scaler = None

        try:
            self._feature_order = load_feature_schema()
        except Exception as exc:
            logger.error("Failed to load video feature schema: %s", exc)
            self._feature_order = None

    def is_available(self) -> bool:
        self._try_load()
        if self._model is None or self._feature_order is None:
            return False
        expected_dim = len(self._feature_order)
        if expected_dim != 47:
            logger.error("Video feature schema length %s != 47.", expected_dim)
            return False
        model_dim = getattr(self._model, "n_features_in_", expected_dim)
        if model_dim != expected_dim:
            logger.error("Video model n_features_in_ (%s) != %s.", model_dim, expected_dim)
            return False
        if not _has_internal_scaler(self._model):
            if self._scaler is None:
                logger.warning("Video scaler missing for bare estimator; refusing unscaled inference.")
                return False
            scaler_dim = getattr(self._scaler, "n_features_in_", expected_dim)
            if scaler_dim != expected_dim:
                logger.error("Video scaler n_features_in_ (%s) != %s.", scaler_dim, expected_dim)
                return False
        return True

    def predict(self, feats) -> Optional[VideoPrediction]:
        """
        Run the video classifier on an aggregated 47-feature dict or sequence.
        Returns None if the model/scaler is unavailable or input is invalid/non-finite.
        """
        if not self.is_available():
            return None

        expected_dim = len(self._feature_order)
        if isinstance(feats, dict):
            missing = [k for k in self._feature_order if k not in feats]
            if missing:
                logger.warning("Video feature dict missing %d required keys (e.g. %s).", len(missing), missing[0])
                return None
            try:
                X = feature_dict_to_vector(feats, self._feature_order).reshape(1, -1)
            except (TypeError, ValueError) as exc:
                logger.warning("Invalid non-numeric video feature value: %s", exc)
                return None
        elif isinstance(feats, (list, tuple, np.ndarray)):
            try:
                arr = np.asarray(feats, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                logger.warning("Invalid video feature array: %s", exc)
                return None
            if arr.ndim != 1 or arr.size != expected_dim:
                logger.warning("Video feature vector shape %s != (%d,).", arr.shape, expected_dim)
                return None
            X = arr.reshape(1, -1)
        else:
            logger.warning("Unsupported video feature input type: %s", type(feats).__name__)
            return None

        if not np.all(np.isfinite(X)):
            logger.warning("Video feature vector contains NaN or Inf; refusing prediction.")
            return None

        if not _has_internal_scaler(self._model) and self._scaler is not None:
            X = self._scaler.transform(X)

        proba = self._model.predict_proba(X)[0]
        # Random Forest classes_ ordering isn't guaranteed to be [0, 1] by
        # position unless we check — read it explicitly to avoid a silent
        # class-index bug.
        classes = list(self._model.classes_)
        p_asd = float(proba[classes.index(1)]) if 1 in classes else float(proba[-1])
        p_non_asd = 1.0 - p_asd

        predicted_class = int(self._model.predict(X)[0])
        # §18: raw RF probabilities are not necessarily calibrated. We use
        # max-class-probability as a simple, documented confidence proxy;
        # see fusion.py for how this maps to the fusion weight, and the
        # module docstring below for the calibration caveat.
        confidence = float(max(p_asd, p_non_asd))

        return VideoPrediction(
            video_score=p_asd,
            video_confidence=confidence,
            predicted_class=predicted_class,
        )


# Module-level singleton, mirroring how app/main.py loads the questionnaire
# model once at startup via app_state.
_video_model_singleton: Optional[VideoModel] = None


def get_video_model() -> VideoModel:
    global _video_model_singleton
    if _video_model_singleton is None:
        _video_model_singleton = VideoModel()
    return _video_model_singleton


# =========================================================================
# CALIBRATION NOTE (documented per §18, not implemented here)
# =========================================================================
# RandomForestClassifier.predict_proba() outputs the fraction of trees
# voting for each class, which is a common but NOT inherently
# well-calibrated probability estimate (it tends to be overconfident near
# 0/1 and underconfident near 0.5 for many datasets). If calibration proves
# necessary once real labeled video data exists, the standard approach is
# sklearn.calibration.CalibratedClassifierCV wrapped around the trained
# RandomForest (Platt scaling or isotonic regression), fit on a held-out
# calibration split. This is intentionally NOT implemented here because
# calibrating against a dataset that doesn't exist yet would itself be
# fabricated confidence.
