"""
app/fusion.py
─────────────────────────────────────────────────────────────────────────────
Fixed-weight fusion reference implementation (q_weight=0.6, v_weight=0.4).

This module provides the static-weight baseline fusion implementation, in contrast
to app/video/fusion.py which provides dynamic confidence-weighted fusion.
"""

from typing import Optional, Dict, Any
import numpy as np


DEFAULT_Q_WEIGHT = 0.6
DEFAULT_V_WEIGHT = 0.4


def fixed_fusion(
    questionnaire_score: float,
    video_score: Optional[float],
    q_weight: float = DEFAULT_Q_WEIGHT,
    v_weight: float = DEFAULT_V_WEIGHT,
) -> Dict[str, Any]:
    """
    Fixed-weight linear combination of questionnaire and video scores:
        R_fixed = (q_weight * Rq + v_weight * Rv) / (q_weight + v_weight)
    
    If video_score is None, collapses to questionnaire_score (q_weight=1.0, v_weight=0.0).
    """
    rq = float(np.clip(questionnaire_score, 0.0, 1.0))
    if video_score is None:
        return {
            "questionnaire_score": rq,
            "video_score": None,
            "q_weight": 1.0,
            "v_weight": 0.0,
            "hybrid_risk_score": rq,
            "fusion_type": "fixed_weight_fallback",
        }
    
    rv = float(np.clip(video_score, 0.0, 1.0))
    total_w = q_weight + v_weight
    normalized_q = q_weight / total_w if total_w > 0 else 0.5
    normalized_v = v_weight / total_w if total_w > 0 else 0.5
    r_comb = float(np.clip(normalized_q * rq + normalized_v * rv, 0.0, 1.0))
    
    return {
        "questionnaire_score": rq,
        "video_score": rv,
        "q_weight": round(normalized_q, 4),
        "v_weight": round(normalized_v, 4),
        "hybrid_risk_score": round(r_comb, 4),
        "fusion_type": "fixed_weight",
    }


def combine_scores(
    questionnaire_score: float,
    video_score: Optional[float],
    q_weight: float = DEFAULT_Q_WEIGHT,
    v_weight: float = DEFAULT_V_WEIGHT,
) -> float:
    """
    Scalar convenience helper matching app.utils.combine_scores.
    """
    res = fixed_fusion(questionnaire_score, video_score, q_weight, v_weight)
    return res["hybrid_risk_score"]
