"""
Physics-inspired derived features for the HIGGS dataset.

The raw HIGGS columns are already high-level kinematic variables.  This module
computes cross-feature combinations that capture additional physical structure
useful for anomaly detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived physics features and append them to *df* (in place safe)."""
    out = df.copy()

    # Total transverse momentum across all jets
    jet_pt_cols = [c for c in df.columns if c.endswith("_pt")]
    if jet_pt_cols:
        out["total_jet_pt"] = df[jet_pt_cols].sum(axis=1)

    # Total b-tag score
    btag_cols = [c for c in df.columns if c.endswith("_b_tag")]
    if btag_cols:
        out["total_b_tag"] = df[btag_cols].sum(axis=1)

    # Leading-jet momentum fraction
    if "jet_1_pt" in df.columns and "jet_2_pt" in df.columns:
        denom = df["jet_1_pt"] + df["jet_2_pt"] + 1e-9
        out["jet_pt_asymmetry"] = (df["jet_1_pt"] - df["jet_2_pt"]).abs() / denom

    # Lepton-MET azimuthal separation (proxy)
    if "lepton_phi" in df.columns and "missing_energy_phi" in df.columns:
        dphi = df["lepton_phi"] - df["missing_energy_phi"]
        out["dphi_lepton_met"] = np.abs(np.arctan2(np.sin(dphi), np.cos(dphi)))

    # Total invariant-mass sum (high-level variable combination)
    mass_cols = [c for c in df.columns if c.startswith("m_")]
    if mass_cols:
        out["total_inv_mass"] = df[mass_cols].sum(axis=1)

    # Per-event feature spread: std across all original numeric features
    out["feature_spread"] = df.std(axis=1)

    # Normalised energy scale: missing_energy relative to lepton pT
    if "missing_energy_mag" in df.columns and "lepton_pT" in df.columns:
        out["met_over_lepton_pt"] = df["missing_energy_mag"] / (df["lepton_pT"] + 1e-9)

    return out


DERIVED_FEATURE_NAMES: list[str] = [
    "total_jet_pt",
    "total_b_tag",
    "jet_pt_asymmetry",
    "dphi_lepton_met",
    "total_inv_mass",
    "feature_spread",
    "met_over_lepton_pt",
]
