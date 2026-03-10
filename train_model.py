"""
Train ColliderGuard multi-model anomaly detection pipeline on CERN HIGGS data.

Trains IsolationForest, LocalOutlierFactor, and OneClassSVM.  Computes PCA and
t-SNE embeddings, generates per-event explainability data, and writes all
artefacts to disk.

Usage:
    python train_model.py [--n-sample 50000] [--contamination 0.02]
"""

from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import pandas as pd

PROJECT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
RESULTS_PATH = DATA_DIR / "anomaly_results.csv"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.csv"
EXPLANATIONS_PATH = DATA_DIR / "explanations.csv"
IMPORTANCE_PATH = DATA_DIR / "feature_importance.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ColliderGuard multi-model pipeline")
    parser.add_argument("--n-sample", type=int, default=50_000)
    parser.add_argument("--contamination", type=float, default=0.02)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--svm-subsample", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-tsne", action="store_true", help="Skip t-SNE (slow on large data)")
    args = parser.parse_args()

    np.random.seed(args.seed)

    # ── Preprocess ───────────────────────────────────────────────────────
    from data_preprocessing import preprocess

    print("=" * 60)
    print("COLLIDERGUARD — Multi-Model Training Pipeline")
    print("=" * 60)

    raw, scaled, scaler = preprocess(n_sample=args.n_sample, seed=args.seed)
    print(f"\nFeature matrix: {raw.shape[0]:,} events × {raw.shape[1]} features")
    all_feature_cols = list(raw.columns)

    # ── Multi-model training ─────────────────────────────────────────────
    from models.anomaly_model import MultiModelDetector

    detector = MultiModelDetector(
        contamination=args.contamination,
        n_estimators=args.n_estimators,
        svm_subsample=args.svm_subsample,
        random_state=args.seed,
    )

    print("\n— Training 3 models —")
    t0 = time.perf_counter()
    result = detector.fit(raw)
    elapsed = time.perf_counter() - t0
    print(f"Training complete in {elapsed:.1f}s")

    for name in detector.MODEL_NAMES:
        n_anom = (result.predictions[name] == -1).sum()
        smin = result.scores[name].min()
        smax = result.scores[name].max()
        print(f"  {name:8s}: {n_anom:,} anomalies  score=[{smin:.4f}, {smax:.4f}]")

    consensus = result.consensus_anomaly(min_votes=2)
    print(f"\n  Consensus (≥2 models): {consensus.sum():,} anomalous events")

    # ── Save results ─────────────────────────────────────────────────────
    results_df = result.to_dataframe()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH)
    print(f"\nSaved results       → {RESULTS_PATH}")

    detector.save(MODELS_DIR)
    print(f"Saved models        → {MODELS_DIR}/")

    # ── Dimensionality reduction ─────────────────────────────────────────
    from visualization.pca_visualization import compute_pca, compute_tsne

    X_scaled = scaled.values

    print("\nComputing PCA …")
    pca_coords, pca_model = compute_pca(X_scaled, n_components=min(10, X_scaled.shape[1]))
    embed_df = pd.DataFrame({"pca_1": pca_coords[:, 0], "pca_2": pca_coords[:, 1]}, index=raw.index)
    embed_df.index.name = "event_id"

    var_explained = pca_model.explained_variance_ratio_
    print(f"  PC1: {var_explained[0]:.1%}  PC2: {var_explained[1]:.1%}  "
          f"Total (2D): {var_explained[:2].sum():.1%}")

    if not args.skip_tsne:
        print("Computing t-SNE (this may take a minute) …")
        t0 = time.perf_counter()
        tsne_input = pca_coords[:, :10] if pca_coords.shape[1] >= 10 else X_scaled
        tsne_coords = compute_tsne(tsne_input, perplexity=30)
        embed_df["tsne_1"] = tsne_coords[:, 0]
        embed_df["tsne_2"] = tsne_coords[:, 1]
        print(f"  t-SNE complete in {time.perf_counter() - t0:.1f}s")
    else:
        print("Skipping t-SNE (--skip-tsne)")

    embed_df.to_csv(EMBEDDINGS_PATH)
    print(f"Saved embeddings    → {EMBEDDINGS_PATH}")

    # ── Explainability ───────────────────────────────────────────────────
    from explainability import explain_all_anomalies, feature_importance_summary

    print("\nComputing feature explanations for anomalous events …")
    is_anom = consensus
    explanations = explain_all_anomalies(raw, is_anom, top_n=5)
    explanations.to_csv(EXPLANATIONS_PATH, index=False)
    print(f"Saved explanations  → {EXPLANATIONS_PATH}  ({len(explanations):,} rows)")

    importance = feature_importance_summary(explanations)
    importance.to_csv(IMPORTANCE_PATH, index=False)
    print(f"Saved importance    → {IMPORTANCE_PATH}")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DONE — run `streamlit run app.py` to launch the dashboard")
    print("=" * 60)


if __name__ == "__main__":
    main()
