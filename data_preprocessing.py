"""
Data preprocessing pipeline for ColliderGuard.

Loads raw HIGGS data, drops the label column, normalizes physics features,
computes derived features, and caches the processed matrix for reproducibility.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_loader import FEATURE_COLUMNS, load_and_prepare

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"
PROCESSED_PATH = DATA_DIR / "higgs_processed.csv"
SCALER_PATH = DATA_DIR / "feature_scaler.joblib"

SEED = 42

# Heavy-tailed kinematic variables produce extreme standard scores; clipping
# keeps PCA/t-SNE from being dominated by a handful of events.
CLIP_SIGMA = 10.0


def _scale(raw: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Fit *scaler* on *raw* and return the clipped, standardised frame."""
    scaled_arr = np.clip(scaler.fit_transform(raw.values), -CLIP_SIGMA, CLIP_SIGMA)
    return pd.DataFrame(scaled_arr, columns=raw.columns, index=raw.index)


def preprocess(
    n_sample: int = 50_000,
    seed: int = SEED,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Full preprocessing pipeline.

    Returns
    -------
    raw_features : pd.DataFrame
        Cleaned (unscaled) features including derived physics columns.
    scaled_features : pd.DataFrame
        StandardScaler-normalized version of *raw_features*.
    scaler : StandardScaler
        Fitted scaler (needed for inverse transforms / explainability).
    """
    np.random.seed(seed)

    if PROCESSED_PATH.exists() and not force:
        raw = pd.read_csv(PROCESSED_PATH, index_col="event_id")
        scaler = StandardScaler()
        scaled = _scale(raw, scaler)
        print(f"Loaded cached processed features ({len(raw):,} events)")
        return raw, scaled, scaler

    raw = load_and_prepare(n_sample=n_sample, seed=seed)

    from features.physics_features import add_physics_features
    raw = add_physics_features(raw)

    raw = raw.replace([np.inf, -np.inf], np.nan).fillna(0)

    scaler = StandardScaler()
    scaled = _scale(raw, scaler)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(PROCESSED_PATH)
    print(f"Saved processed features ({len(raw):,} events, {raw.shape[1]} cols) → {PROCESSED_PATH}")

    return raw, scaled, scaler
