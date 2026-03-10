"""
Generate synthetic particle collision data mimicking CERN Open Data structure.

Each collision event contains multiple particles with momentum vectors (px, py, pz)
and energy values. Normal events follow typical QCD-like distributions while a small
fraction of injected anomalous events have altered kinematics.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic collision data")
    parser.add_argument("--n-events", type=int, default=5000)
    parser.add_argument("--anomaly-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=str(pathlib.Path(__file__).resolve().parent / "data" / "sample_collision_data.csv"),
    )
    args = parser.parse_args()

    print(f"Generating {args.n_events} events (anomaly fraction={args.anomaly_fraction}) …")
    df = generate_dataset(args.n_events, args.anomaly_fraction, args.seed)

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} particle rows across {df['event_id'].nunique()} events → {out_path}")


if __name__ == "__main__":
    main()
