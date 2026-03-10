"""
Event-level feature engineering for particle collision data.

Takes raw per-particle rows and aggregates them into one feature vector per event.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_particle_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived per-particle columns."""
    out = df.copy()
    out["momentum_magnitude"] = np.sqrt(df["px"] ** 2 + df["py"] ** 2 + df["pz"] ** 2)
    out["transverse_momentum"] = np.sqrt(df["px"] ** 2 + df["py"] ** 2)
    return out


def aggregate_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate particle-level data into one row per event.

    Returns a DataFrame indexed by ``event_id`` with physics-inspired features.
    """
    df = compute_particle_features(df)

    agg = df.groupby("event_id").agg(
        total_energy=("energy", "sum"),
        average_energy=("energy", "mean"),
        max_energy=("energy", "max"),
        std_energy=("energy", "std"),
        particle_count=("energy", "count"),
        average_momentum=("momentum_magnitude", "mean"),
        max_momentum=("momentum_magnitude", "max"),
        std_momentum=("momentum_magnitude", "std"),
        avg_transverse_momentum=("transverse_momentum", "mean"),
        max_transverse_momentum=("transverse_momentum", "max"),
        px_sum=("px", "sum"),
        py_sum=("py", "sum"),
        pz_sum=("pz", "sum"),
    )

    # Missing-energy proxy: magnitude of vectorial momentum sum (should be ~0 for balanced events)
    agg["missing_momentum"] = np.sqrt(agg["px_sum"] ** 2 + agg["py_sum"] ** 2 + agg["pz_sum"] ** 2)

    agg = agg.drop(columns=["px_sum", "py_sum", "pz_sum"])
    agg["std_energy"] = agg["std_energy"].fillna(0)
    agg["std_momentum"] = agg["std_momentum"].fillna(0)

    return agg


FEATURE_COLUMNS: list[str] = [
    "total_energy",
    "average_energy",
    "max_energy",
    "std_energy",
    "particle_count",
    "average_momentum",
    "max_momentum",
    "std_momentum",
    "avg_transverse_momentum",
    "max_transverse_momentum",
    "missing_momentum",
]
