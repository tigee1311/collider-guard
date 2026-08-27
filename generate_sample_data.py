"""
Generate synthetic particle collision data mimicking CERN Open Data structure.

Two schemas are supported:

``particles`` (default)
    One row per particle: momentum vectors (px, py, pz) and energy.  Consumed by
    ``features/feature_engineering.py`` and the legacy ``CollisionAnomalyDetector``.

``higgs``
    One row per event in the 29-column HIGGS layout (label + 28 kinematic
    features).  Drop-in replacement for ``data/higgs_raw.csv`` so the full
    pipeline (``data_loader`` → ``train_model`` → ``app``) can run offline when
    the UCI download is unavailable.

Normal events follow typical QCD-like distributions while a small fraction of
injected anomalous events have altered kinematics.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

# Reuse the canonical schema so the synthetic file is a true drop-in for the
# streamed download.
from data_loader import COLUMN_NAMES as HIGGS_COLUMNS


def _generate_normal_event(event_id: int, rng: np.random.Generator) -> pd.DataFrame:
    n_particles = rng.integers(3, 15)
    pt = rng.exponential(scale=5.0, size=n_particles)  # transverse momentum (GeV)
    phi = rng.uniform(-np.pi, np.pi, size=n_particles)
    eta = rng.normal(0, 2.0, size=n_particles)  # pseudorapidity

    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    p_mag = np.sqrt(px**2 + py**2 + pz**2)
    mass = rng.exponential(scale=0.3, size=n_particles)
    energy = np.sqrt(p_mag**2 + mass**2)

    return pd.DataFrame({
        "event_id": event_id,
        "px": px,
        "py": py,
        "pz": pz,
        "energy": energy,
    })


def _generate_anomalous_event(event_id: int, rng: np.random.Generator) -> pd.DataFrame:
    """Anomalous events: unusually high multiplicity or extreme kinematics."""
    n_particles = rng.integers(15, 40)
    pt = rng.exponential(scale=25.0, size=n_particles)
    phi = rng.uniform(-np.pi, np.pi, size=n_particles)
    eta = rng.normal(0, 0.5, size=n_particles)  # narrow rapidity → jet-like

    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    p_mag = np.sqrt(px**2 + py**2 + pz**2)
    mass = rng.exponential(scale=2.0, size=n_particles)
    energy = np.sqrt(p_mag**2 + mass**2)

    return pd.DataFrame({
        "event_id": event_id,
        "px": px,
        "py": py,
        "pz": pz,
        "energy": energy,
    })


def generate_dataset(
    n_events: int = 5000,
    anomaly_fraction: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_anomalous = int(n_events * anomaly_fraction)
    n_normal = n_events - n_anomalous

    frames: list[pd.DataFrame] = []
    event_id = 0

    for _ in range(n_normal):
        frames.append(_generate_normal_event(event_id, rng))
        event_id += 1

    for _ in range(n_anomalous):
        frames.append(_generate_anomalous_event(event_id, rng))
        event_id += 1

    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ── HIGGS-schema generator (offline stand-in for the UCI download) ──────────

# The real HIGGS b-tag columns are discretised likelihood ratios.
_B_TAG_LEVELS = (0.0, 1.086, 2.173)


def _higgs_block(n: int, rng: np.random.Generator, anomalous: bool) -> dict[str, np.ndarray]:
    """Sample one block of HIGGS-style events.

    Column scales follow the published dataset: pT-like variables are unit-mean
    and heavy-tailed, eta is roughly standard normal, phi is uniform, and the
    invariant masses cluster near 1.  Anomalous events are boosted in pT and
    mass and narrowed in eta, mimicking an exotic high-energy topology.
    """
    pt_shape, pt_scale = (2.4, 0.9) if anomalous else (2.0, 0.5)
    eta_sigma = 0.6 if anomalous else 1.0
    mass_shape, mass_scale = (6.0, 0.32) if anomalous else (4.0, 0.25)

    out: dict[str, np.ndarray] = {"label": rng.integers(0, 2, n).astype(float)}
    for col in HIGGS_COLUMNS[1:]:
        if col.endswith("_b_tag"):
            out[col] = rng.choice(_B_TAG_LEVELS, size=n)
        elif col.endswith("_eta"):
            out[col] = rng.normal(0.0, eta_sigma, size=n)
        elif col.endswith("_phi"):
            out[col] = rng.uniform(-np.pi / 1.8, np.pi / 1.8, size=n)
        elif col.endswith("_pt") or col in ("lepton_pT", "missing_energy_mag"):
            out[col] = rng.gamma(pt_shape, pt_scale, size=n)
        else:  # invariant masses m_jj … m_wwbb
            out[col] = rng.gamma(mass_shape, mass_scale, size=n)
    return out


def generate_higgs_like_dataset(
    n_events: int = 10_000,
    anomaly_fraction: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a HIGGS-schema event table (one row per collision event)."""
    rng = np.random.default_rng(seed)
    n_anomalous = int(n_events * anomaly_fraction)
    n_normal = n_events - n_anomalous

    normal = pd.DataFrame(_higgs_block(n_normal, rng, anomalous=False))
    anomalous = pd.DataFrame(_higgs_block(n_anomalous, rng, anomalous=True))

    df = pd.concat([normal, anomalous], ignore_index=True)[HIGGS_COLUMNS]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic collision data")
    parser.add_argument("--n-events", type=int, default=5000)
    parser.add_argument("--anomaly-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--schema",
        choices=["particles", "higgs"],
        default="particles",
        help="'particles' = per-particle rows (legacy); 'higgs' = HIGGS event table",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV (defaults to data/sample_collision_data.csv or data/higgs_raw.csv)",
    )
    args = parser.parse_args()

    data_dir = pathlib.Path(__file__).resolve().parent / "data"
    default_name = "higgs_raw.csv" if args.schema == "higgs" else "sample_collision_data.csv"
    out_path = pathlib.Path(args.output) if args.output else data_dir / default_name

    print(f"Generating {args.n_events} {args.schema} events "
          f"(anomaly fraction={args.anomaly_fraction}) …")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.schema == "higgs":
        df = generate_higgs_like_dataset(args.n_events, args.anomaly_fraction, args.seed)
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} synthetic HIGGS events → {out_path}")
    else:
        df = generate_dataset(args.n_events, args.anomaly_fraction, args.seed)
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} particle rows across {df['event_id'].nunique()} events → {out_path}")


if __name__ == "__main__":
    main()
