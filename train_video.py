"""
train_video.py
─────────────────────────────────────────────────────────────────────────────
Trains the VIDEO classifier from labeled video-derived 47-feature data.
This is a SEPARATE script from train.py (which trains the existing
questionnaire model) and produces separate artifacts:

    models/video_model.pkl            (Pipeline or CalibratedClassifierCV(Pipeline))
    models/video_scaler.pkl           (StandardScaler fitted on outer X_train only)
    models/video_metrics.json
    models/video_feature_schema.json  (also written by app.video.features)

──────────────────────────────────────────────────────────────────────────
REQUIRED INPUT DATA — DOES NOT EXIST IN THIS PROJECT YET
──────────────────────────────────────────────────────────────────────────
Expects a CSV with:
  - `participant_id` column (required by default for leak-free group splitting)
  - all 47 columns named in `app.video.features.VIDEO_FEATURES`
  - `target` column (0=non-ASD, 1=ASD)

This script will NOT fabricate data or train on synthetic/questionnaire data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.video.config import (
    MODELS_DIR,
    VIDEO_FEATURE_SCHEMA_PATH,
    VIDEO_METRICS_PATH,
    VIDEO_MODEL_PATH,
    VIDEO_SCALER_PATH,
)
from app.video.features import VIDEO_FEATURES, save_feature_schema

TARGET_COL = "target"
GROUP_COL = "participant_id"


def validate_columns(df: pd.DataFrame, allow_row_split: bool = False) -> None:
    missing = [c for c in VIDEO_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(
            "Input CSV is missing required video feature columns: "
            f"{missing}. This script only trains on data shaped like "
            "app.video.features.VIDEO_FEATURES + 'target'."
        )
    if TARGET_COL not in df.columns:
        raise ValueError(f"Input CSV must contain a '{TARGET_COL}' column (0=non-ASD, 1=ASD).")

    unexpected_targets = set(df[TARGET_COL].unique()) - {0, 1}
    if unexpected_targets:
        raise ValueError(
            f"'{TARGET_COL}' column must be binary 0/1, found values: {unexpected_targets}"
        )

    X_vals = df[VIDEO_FEATURES].astype(float).values
    if not np.all(np.isfinite(X_vals)):
        raise ValueError("Input CSV contains NaN or infinite values in feature columns.")

    if not allow_row_split:
        if GROUP_COL not in df.columns:
            raise ValueError(
                f"Input CSV must contain a '{GROUP_COL}' column for participant-level "
                "group splitting (pass --allow-row-split only for non-production experiments)."
            )
        if df[GROUP_COL].isna().any() or (df[GROUP_COL].astype(str).str.strip() == "").any():
            raise ValueError(f"'{GROUP_COL}' contains missing or empty values.")

        label_counts = df.groupby(GROUP_COL)[TARGET_COL].nunique()
        conflicting = label_counts[label_counts > 1].index.tolist()
        if conflicting:
            raise ValueError(
                f"Conflicting target labels found for participant(s): {conflicting}"
            )


def _find_valid_group_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    max_splits: int = 5,
    min_splits: int = 2,
):
    for k in range(max_splits, min_splits - 1, -1):
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
        candidate_splits = list(sgkf.split(X, y, groups))
        valid = [
            (tr, val)
            for tr, val in candidate_splits
            if len(set(y[tr])) == 2
            and len(set(y[val])) == 2
            and set(groups[tr]).isdisjoint(set(groups[val]))
        ]
        if len(valid) == k:
            return valid, k
    return None, 0


def train_and_evaluate(
    csv_path: str,
    output_dir: Optional[str] = None,
    allow_row_split: bool = False,
) -> dict:
    print(f"[train_video] Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    validate_columns(df, allow_row_split=allow_row_split)

    X = df[VIDEO_FEATURES].astype(float).values
    y = df[TARGET_COL].astype(int).values
    has_groups = GROUP_COL in df.columns and not allow_row_split
    groups = df[GROUP_COL].astype(str).values if has_groups else None

    if has_groups:
        grp_labels = df.groupby(GROUP_COL)[TARGET_COL].first()
        g0 = int((grp_labels == 0).sum())
        g1 = int((grp_labels == 1).sum())
        min_groups = min(g0, g1)
        if min_groups < 2:
            raise ValueError(
                f"Insufficient participant groups per class (class 0: {g0}, class 1: {g1}); "
                "need at least 2 unique participants per class for group-aware train/test split."
            )
        outer_sgkf = StratifiedGroupKFold(n_splits=min(5, min_groups), shuffle=True, random_state=42)
        chosen = None
        for tr_idx, te_idx in outer_sgkf.split(X, y, groups):
            if (
                len(set(y[tr_idx])) == 2
                and len(set(y[te_idx])) == 2
                and set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))
            ):
                chosen = (tr_idx, te_idx)
                break
        if chosen is None:
            raise ValueError("Could not construct a valid two-class participant-disjoint outer split.")
        train_idx, test_idx = chosen
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train, groups_test = groups[train_idx], groups[test_idx]
        n_groups_total = int(len(np.unique(groups)))
        n_groups_train = int(len(np.unique(groups_train)))
        n_groups_test = int(len(np.unique(groups_test)))
    else:
        print("[train_video] WARNING: Running with --allow-row-split (non-production experiment).")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        groups_train = None
        n_groups_total = None
        n_groups_train = None
        n_groups_test = None

    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=3,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    # Inner CV & calibration (strictly on outer X_train)
    cv_splits = None
    if groups_train is not None:
        tr_df = pd.DataFrame({"g": groups_train, "y": y_train}).groupby("g")["y"].first()
        tr_min_groups = min(int((tr_df == 0).sum()), int((tr_df == 1).sum()))
        if tr_min_groups >= 2:
            cv_splits, k_cv = _find_valid_group_splits(
                X_train, y_train, groups_train, max_splits=min(5, tr_min_groups), min_splits=2
            )
        else:
            k_cv = 0
    else:
        min_cls = int(np.bincount(y_train).min())
        if min_cls >= 2:
            k_cv = min(5, min_cls)
            cv_splits = list(StratifiedKFold(n_splits=k_cv, shuffle=True, random_state=42).split(X_train, y_train))
        else:
            k_cv = 0

    if cv_splits:
        cv_scores = cross_val_score(clone(base_pipeline), X_train, y_train, cv=cv_splits, scoring="f1")
        cv_f1_mean = round(float(cv_scores.mean()), 4)
        cv_f1_std = round(float(cv_scores.std()), 4)
    else:
        cv_f1_mean = None
        cv_f1_std = None

    # Probability calibration only when enough participant groups exist (>= 3-fold)
    if cv_splits and k_cv >= 3:
        final_model = CalibratedClassifierCV(
            estimator=clone(base_pipeline),
            method="sigmoid",
            cv=cv_splits,
        )
        final_model.fit(X_train, y_train)
        is_calibrated = True
        calibration_skipped_reason = None
    else:
        final_model = clone(base_pipeline)
        final_model.fit(X_train, y_train)
        is_calibrated = False
        calibration_skipped_reason = (
            "Insufficient participant groups per class in outer training split for >=3-fold group calibration."
        )

    # Standalone outer-train-only scaler for artifact compatibility
    outer_scaler = StandardScaler().fit(X_train)

    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)
    classes = list(final_model.classes_)
    p_asd = y_proba[:, classes.index(1)] if 1 in classes else y_proba[:, -1]

    both_classes = len(set(y_test)) == 2
    metrics = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_participants_total": n_groups_total,
        "n_participants_train": n_groups_train,
        "n_participants_test": n_groups_test,
        "is_calibrated": is_calibrated,
        "calibration_skipped_reason": calibration_skipped_reason,
        "class_balance": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "cv_f1_mean": cv_f1_mean,
        "cv_f1_std": cv_f1_std,
        "roc_auc": round(float(roc_auc_score(y_test, p_asd)), 4) if both_classes else None,
        "pr_auc": round(float(average_precision_score(y_test, p_asd)), 4) if both_classes else None,
        "brier_score": round(float(brier_score_loss(y_test, p_asd)), 4) if both_classes else None,
    }

    target_dir = output_dir or MODELS_DIR
    os.makedirs(target_dir, exist_ok=True)
    model_path = os.path.join(target_dir, os.path.basename(VIDEO_MODEL_PATH))
    scaler_path = os.path.join(target_dir, os.path.basename(VIDEO_SCALER_PATH))
    schema_path = os.path.join(target_dir, os.path.basename(VIDEO_FEATURE_SCHEMA_PATH))
    metrics_path = os.path.join(target_dir, os.path.basename(VIDEO_METRICS_PATH))

    joblib.dump(final_model, model_path)
    joblib.dump(outer_scaler, scaler_path)
    save_feature_schema(schema_path)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MindBloom video classifier.")
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to labeled video-feature CSV (participant_id + 47 feature columns + 'target').",
    )
    parser.add_argument(
        "--allow-row-split", action="store_true",
        help="Disable participant_id requirement (non-production experiments only).",
    )
    args = parser.parse_args()

    if not args.data:
        print(
            "\nNo --data path given, and no labeled video-derived training "
            "dataset exists in this project yet.\n\n"
            "This script cannot proceed without one: models/video_model.pkl "
            "will NOT be created, and the API will keep returning "
            "'video_model_not_available' until real labeled data is provided.\n"
        )
        sys.exit(1)

    if not os.path.exists(args.data):
        print(f"[train_video] File not found: {args.data}")
        sys.exit(1)

    train_and_evaluate(args.data, allow_row_split=args.allow_row_split)
