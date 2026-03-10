"""
Load and clean the HIGGS dataset for the ColliderGuard anomaly detection pipeline.

The HIGGS dataset contains collision events with 28 physics features each.
Column 0 is a binary label (signal vs background) which we drop because our
model is unsupervised.  The remaining 28 columns are kinematic properties and
high-level derived features from simulated particle collisions.

Reference: Baldi, Sadowski, Whiteson — "Searching for Exotic Particles in
High-Energy Physics with Deep Learning" (Nature Communications, 2014).
"""

from __future__ import annotations

import pathlib

import pandas as pd

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"
RAW_PATH = DATA_DIR / "higgs_raw.csv"
CLEAN_PATH = DATA_DIR / "higgs_clean.csv"

COLUMN_NAMES: list[str] = [
    "label",
    "lepton_pT",
    "lepton_eta",
    "lepton_phi",
    "missing_energy_mag",
    "missing_energy_phi",
    "jet_1_pt",
    "jet_1_eta",
    "jet_1_phi",
    "jet_1_b_tag",
    "jet_2_pt",
    "jet_2_eta",
    "jet_2_phi",
    "jet_2_b_tag",
    "jet_3_pt",
    "jet_3_eta",
    "jet_3_phi",
    "jet_3_b_tag",
    "jet_4_pt",
    "jet_4_eta",
    "jet_4_phi",
    "jet_4_b_tag",
    "m_jj",
    "m_jjj",
    "m_lv",
    "m_jlv",
    "m_bb",
    "m_wbb",
    "m_wwbb",
]

FEATURE_COLUMNS: list[str] = [c for c in COLUMN_NAMES if c != "label"]


def load_raw(path: pathlib.Path = RAW_PATH, nrows: int | None = None) -> pd.DataFrame:
    """Read the pre-streamed CSV with proper column names."""
    return pd.read_csv(path, nrows=nrows)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the label, coerce to numeric, drop rows with NaN."""
    out = df.drop(columns=["label"], errors="ignore")
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.dropna().reset_index(drop=True)
    out.index.name = "event_id"
    return out


def load_and_prepare(
    n_sample: int = 50_000,
    seed: int = 42,
    force_reload: bool = False,
) -> pd.DataFrame:
    """Full pipeline: load raw → clean → sample → cache to disk."""
    if CLEAN_PATH.exists() and not force_reload:
        cached = pd.read_csv(CLEAN_PATH, index_col="event_id")
        if len(cached) >= n_sample:
            print(f"Loaded cached clean dataset ({len(cached):,} events) from {CLEAN_PATH}")
            return cached.head(n_sample)

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_PATH}.\n"
            "Run `python dataset_downloader.py` first."
        )

    print(f"Loading events from {RAW_PATH} …")
    df = load_raw(RAW_PATH)
    df = clean(df)

    if len(df) > n_sample:
        df = df.sample(n=n_sample, random_state=seed).reset_index(drop=True)
        df.index.name = "event_id"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH)
    print(f"Saved {len(df):,} clean events → {CLEAN_PATH}")
    return df
