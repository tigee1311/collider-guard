"""
Anomaly explanation for ColliderGuard.

For each flagged event, identifies which physics features deviate most from
the population norm.  Uses z-score decomposition: the features with the
largest absolute z-scores are the primary drivers of the anomaly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_feature_zscores(raw_features: pd.DataFrame) -> pd.DataFrame:
    """Z-score every feature column relative to the population mean/std."""
    means = raw_features.mean()
    stds = raw_features.std().replace(0, 1)
    return (raw_features - means) / stds


def explain_event(
    event_id: int,
    raw_features: pd.DataFrame,
    zscores: pd.DataFrame | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the top-N most unusual features for a single event.

    Returns a DataFrame with columns: feature, value, z_score, abs_z.
    """
    if zscores is None:
        zscores = compute_feature_zscores(raw_features)

    row_z = zscores.loc[event_id]
    row_raw = raw_features.loc[event_id]

    explanation = pd.DataFrame({
        "feature": row_z.index,
        "value": row_raw.values,
        "z_score": row_z.values,
        "abs_z": np.abs(row_z.values),
    }).sort_values("abs_z", ascending=False).head(top_n).reset_index(drop=True)

    return explanation


def explain_all_anomalies(
    raw_features: pd.DataFrame,
    is_anomaly: np.ndarray,
    top_n: int = 5,
) -> pd.DataFrame:
    """Batch explanation: top features for every anomalous event.

    Returns a long-form DataFrame with columns:
    event_id, rank, feature, value, z_score, abs_z
    """
    zscores = compute_feature_zscores(raw_features)
    anomaly_ids = raw_features.index[is_anomaly]

    rows: list[dict] = []
    for eid in anomaly_ids:
        exp = explain_event(eid, raw_features, zscores, top_n=top_n)
        for rank, r in enumerate(exp.itertuples(), 1):
            rows.append({
                "event_id": eid,
                "rank": rank,
                "feature": r.feature,
                "value": r.value,
                "z_score": r.z_score,
                "abs_z": r.abs_z,
            })

    return pd.DataFrame(rows)


def feature_importance_summary(explanations: pd.DataFrame) -> pd.DataFrame:
    """Aggregate: how often each feature appears as a top anomaly driver."""
    if explanations.empty:
        return pd.DataFrame(columns=["feature", "appearances", "mean_abs_z"])
    summary = explanations.groupby("feature").agg(
        appearances=("feature", "count"),
        mean_abs_z=("abs_z", "mean"),
    ).sort_values("appearances", ascending=False).reset_index()
    return summary
