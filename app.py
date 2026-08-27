"""
ColliderGuard — Multi-Page Streamlit Dashboard

Research-quality exploratory tool for CERN particle collision anomaly analysis.
Fully self-contained: auto-downloads real HIGGS data and trains models on first
load if no pre-computed artefacts exist.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from dataset_downloader import DatasetUnavailable  # noqa: E402

PROJECT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_PATH = DATA_DIR / "anomaly_results.csv"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.csv"
EXPLANATIONS_PATH = DATA_DIR / "explanations.csv"
IMPORTANCE_PATH = DATA_DIR / "feature_importance.csv"

CLOUD_N_SAMPLE = 10_000
CLOUD_SVM_SUBSAMPLE = 3_000

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="ColliderGuard", page_icon="⚛️", layout="wide")

# ── Auto-bootstrap: download + train if artefacts are missing ────────────────


@st.cache_resource(show_spinner=False)
def bootstrap_pipeline() -> bool:
    """Run the full pipeline if results don't exist. Returns True when ready.

    Raises ``DatasetUnavailable`` if the HIGGS data cannot be fetched.  Streamlit
    does not cache failed calls, so the download is retried on the next rerun.
    """
    if RESULTS_PATH.exists() and EMBEDDINGS_PATH.exists():
        return True

    from dataset_downloader import stream_download, DEST_PATH
    from data_preprocessing import preprocess, PROCESSED_PATH
    from models.anomaly_model import MultiModelDetector
    from visualization.pca_visualization import compute_pca, compute_tsne
    from explainability import explain_all_anomalies, feature_importance_summary

    holder = st.empty()
    progress = holder.container()
    progress.title("⚛️ ColliderGuard — First-Run Setup")
    progress.caption("Downloading real CERN collision data and training anomaly detectors …")
    pbar = progress.progress(0, text="Starting …")

    # Step 1: Download
    pbar.progress(5, text="Downloading HIGGS data from CERN/UCI …")
    if not DEST_PATH.exists():
        try:
            stream_download(n_rows=CLOUD_N_SAMPLE)
        except Exception:
            holder.empty()
            raise
    pbar.progress(25, text="Download complete.")

    # Step 2: Preprocess
    pbar.progress(30, text="Preprocessing features …")
    if PROCESSED_PATH.exists():
        PROCESSED_PATH.unlink()
    raw, scaled, scaler = preprocess(n_sample=CLOUD_N_SAMPLE, seed=42, force=True)
    pbar.progress(40, text=f"Processed {len(raw):,} events × {raw.shape[1]} features.")

    # Step 3: Train models
    pbar.progress(45, text="Training Isolation Forest + LOF + OneClassSVM …")
    detector = MultiModelDetector(
        contamination=0.02, n_estimators=200,
        svm_subsample=CLOUD_SVM_SUBSAMPLE, random_state=42,
    )
    result = detector.fit(raw)
    results_df = result.to_dataframe()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH)
    detector.save(DATA_DIR / "models")
    pbar.progress(65, text="Models trained and saved.")

    # Step 4: PCA + t-SNE
    pbar.progress(70, text="Computing PCA projection …")
    X_scaled = scaled.values
    pca_coords, pca_model = compute_pca(X_scaled, n_components=min(10, X_scaled.shape[1]))
    embed_df = pd.DataFrame(
        {"pca_1": pca_coords[:, 0], "pca_2": pca_coords[:, 1]},
        index=raw.index,
    )
    embed_df.index.name = "event_id"

    pbar.progress(75, text="Computing t-SNE projection …")
    tsne_input = pca_coords[:, :10] if pca_coords.shape[1] >= 10 else X_scaled
    tsne_coords = compute_tsne(tsne_input, perplexity=30)
    embed_df["tsne_1"] = tsne_coords[:, 0]
    embed_df["tsne_2"] = tsne_coords[:, 1]
    embed_df.to_csv(EMBEDDINGS_PATH)
    pbar.progress(90, text="Embeddings saved.")

    # Step 5: Explainability
    pbar.progress(92, text="Computing feature explanations …")
    is_anom = result.consensus_anomaly(min_votes=2)
    explanations = explain_all_anomalies(raw, is_anom, top_n=5)
    explanations.to_csv(EXPLANATIONS_PATH, index=False)
    importance = feature_importance_summary(explanations)
    importance.to_csv(IMPORTANCE_PATH, index=False)

    pbar.progress(100, text="Setup complete!")
    time.sleep(1)
    holder.empty()
    return True


try:
    bootstrap_pipeline()
except DatasetUnavailable as exc:
    st.title("⚛️ ColliderGuard")
    st.error(str(exc))
    st.info(
        "After `data/higgs_raw.csv` exists, run `python train_model.py` and "
        "reload this page."
    )
    st.stop()

# ── Imports (after bootstrap ensures artefacts exist) ────────────────────────

from explainability import explain_event  # noqa: E402
from visualization.event_plots import (  # noqa: E402
    anomaly_score_gauge,
    anomaly_score_histogram,
    correlation_heatmap,
    event_radar,
    feature_distribution,
    feature_importance_bar,
    feature_scatter,
    model_agreement_bar,
    model_score_comparison,
)
from visualization.pca_visualization import pca_scatter, tsne_scatter  # noqa: E402

# ── Cached data loading ─────────────────────────────────────────────────────


def _mtime(path: pathlib.Path) -> float:
    return path.stat().st_mtime if path.exists() else 0


@st.cache_data(show_spinner="Loading scored events …")
def load_results(_mtime_key: float) -> pd.DataFrame:
    return pd.read_csv(RESULTS_PATH, index_col="event_id")


@st.cache_data(show_spinner="Loading embeddings …")
def load_embeddings(_mtime_key: float) -> pd.DataFrame | None:
    if EMBEDDINGS_PATH.exists():
        return pd.read_csv(EMBEDDINGS_PATH, index_col="event_id")
    return None


@st.cache_data(show_spinner="Loading explanations …")
def load_explanations(_mtime_key: float) -> pd.DataFrame | None:
    if EXPLANATIONS_PATH.exists():
        return pd.read_csv(EXPLANATIONS_PATH)
    return None


@st.cache_data(show_spinner="Loading feature importance …")
def load_importance(_mtime_key: float) -> pd.DataFrame | None:
    if IMPORTANCE_PATH.exists():
        return pd.read_csv(IMPORTANCE_PATH)
    return None


# ── Load all data ────────────────────────────────────────────────────────────

results = load_results(_mtime(RESULTS_PATH))
embeddings = load_embeddings(_mtime(EMBEDDINGS_PATH))
explanations = load_explanations(_mtime(EXPLANATIONS_PATH))
importance = load_importance(_mtime(IMPORTANCE_PATH))

MODEL_NAMES = ["iforest", "lof", "ocsvm"]
MODEL_LABELS = {"iforest": "Isolation Forest", "lof": "Local Outlier Factor", "ocsvm": "One-Class SVM"}

feature_cols = [
    c for c in results.columns
    if not c.startswith("score_") and not c.startswith("anomaly_")
    and c not in ("is_anomaly", "consensus_votes")
]

scores_dict: dict[str, np.ndarray] = {}
for name in MODEL_NAMES:
    col = f"score_{name}"
    if col in results.columns:
        scores_dict[name] = results[col].values

if_scores = scores_dict.get("iforest", np.zeros(len(results)))
is_anomaly = results["is_anomaly"].values.astype(bool)
consensus_votes = results["consensus_votes"].values if "consensus_votes" in results.columns else np.zeros(len(results))

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/en/thumb/a/ae/CERN_logo.svg/220px-CERN_logo.svg.png",
        width=100,
    )
    st.title("ColliderGuard")
    st.caption("CERN HIGGS — Multi-Model Anomaly Detection")
    st.divider()

    st.metric("Total Events", f"{len(results):,}")
    st.metric("Consensus Anomalies", f"{is_anomaly.sum():,}")
    st.metric("Anomaly Rate", f"{is_anomaly.sum() / len(results) * 100:.2f}%")

    st.divider()
    st.markdown("**Models trained:**")
    for name in MODEL_NAMES:
        acol = f"anomaly_{name}"
        if acol in results.columns:
            n = results[acol].sum()
            st.markdown(f"- {MODEL_LABELS[name]}: **{n:,}** flagged")

    st.divider()
    st.caption("Real CERN HIGGS data · 3 anomaly detectors · Consensus scoring")

# ── Page tabs ────────────────────────────────────────────────────────────────

page_overview, page_features, page_map, page_inspector, page_compare = st.tabs([
    "📊 Dataset Overview",
    "📈 Feature Explorer",
    "🗺️ Event Map",
    "🔍 Event Inspector",
    "⚖️ Model Comparison",
])

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DATASET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

with page_overview:
    st.header("Dataset Overview")

    ov_m1, ov_m2, ov_m3, ov_m4 = st.columns(4)
    ov_m1.metric("Events", f"{len(results):,}")
    ov_m2.metric("Features", f"{len(feature_cols)}")
    ov_m3.metric("Anomalies (consensus)", f"{is_anomaly.sum():,}")
    ov_m4.metric("Anomaly Rate", f"{is_anomaly.sum() / len(results) * 100:.2f}%")

    st.divider()

    st.subheader("Anomaly Score Distribution (Isolation Forest)")
    st.plotly_chart(
        anomaly_score_histogram(if_scores, model_name="Isolation Forest"),
        width="stretch",
    )

    st.subheader("Feature Scatter — All Events")
    ov_c1, ov_c2 = st.columns(2)
    with ov_c1:
        default_x = feature_cols.index("lepton_pT") if "lepton_pT" in feature_cols else 0
        ov_x = st.selectbox("X axis", feature_cols, index=default_x, key="ov_x")
    with ov_c2:
        default_y = feature_cols.index("missing_energy_mag") if "missing_energy_mag" in feature_cols else 1
        ov_y = st.selectbox("Y axis", feature_cols, index=default_y, key="ov_y")

    st.plotly_chart(
        feature_scatter(results, ov_x, ov_y, is_anomaly, if_scores),
        width="stretch",
    )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — FEATURE EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════

with page_features:
    st.header("Feature Explorer")

    st.subheader("Feature Distributions")
    fe_c1, fe_c2 = st.columns([2, 1])
    with fe_c1:
        sel_feat = st.selectbox("Feature", feature_cols, index=0, key="fe_feat")
    with fe_c2:
        split_class = st.checkbox("Split by anomaly class", value=True, key="fe_split")

    st.plotly_chart(
        feature_distribution(results, sel_feat, is_anomaly=is_anomaly if split_class else None),
        width="stretch",
    )

    st.divider()

    st.subheader("Correlation Heatmap")
    n_heatmap = st.slider("Number of features to show", 5, len(feature_cols), min(15, len(feature_cols)), key="hm_n")
    st.plotly_chart(
        correlation_heatmap(results, columns=feature_cols[:n_heatmap]),
        width="stretch",
    )

    st.divider()

    st.subheader("Pairwise Feature Scatter")
    fe_sc1, fe_sc2 = st.columns(2)
    with fe_sc1:
        fe_sx = st.selectbox("X feature", feature_cols, index=0, key="fe_sx")
    with fe_sc2:
        fe_sy = st.selectbox("Y feature", feature_cols, index=min(5, len(feature_cols) - 1), key="fe_sy")

    st.plotly_chart(
        feature_scatter(results, fe_sx, fe_sy, is_anomaly, if_scores),
        width="stretch",
    )

    if importance is not None and not importance.empty:
        st.divider()
        st.subheader("Global Feature Importance (Anomaly Drivers)")
        st.caption("How often each feature appears as a top z-score contributor across all anomalous events.")
        st.dataframe(importance.head(20), width="stretch", hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — EVENT MAP (PCA / t-SNE)
# ═══════════════════════════════════════════════════════════════════════════════

with page_map:
    st.header("Event Map — Dimensionality Reduction")

    if embeddings is None:
        st.warning("Embeddings not found. Re-run the app to generate PCA / t-SNE projections.")
    else:
        map_method = st.radio("Projection", ["PCA", "t-SNE"], horizontal=True, key="map_method")

        if map_method == "PCA" and "pca_1" in embeddings.columns:
            coords = embeddings[["pca_1", "pca_2"]].values
            st.plotly_chart(pca_scatter(coords, is_anomaly, if_scores), width="stretch")
        elif map_method == "t-SNE" and "tsne_1" in embeddings.columns:
            coords = embeddings[["tsne_1", "tsne_2"]].values
            st.plotly_chart(tsne_scatter(coords, is_anomaly, if_scores), width="stretch")
        elif map_method == "t-SNE":
            st.info("t-SNE embeddings not available.")

        st.caption(
            "Each dot is one collision event projected into 2D. "
            "Red dots are anomalous events (flagged by ≥2 models). "
            "Clusters of red suggest systematic anomaly patterns."
        )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — EVENT INSPECTOR
# ═══════════════════════════════════════════════════════════════════════════════

with page_inspector:
    st.header("Event Inspector")

    insp_c1, insp_c2 = st.columns([1, 1])
    with insp_c1:
        show_anom_only = st.checkbox("Show only anomalous events", value=False, key="insp_anom")
    with insp_c2:
        sort_by_score = st.checkbox("Sort by anomaly score (most anomalous first)", value=False, key="insp_sort")

    id_pool = results.index[is_anomaly].tolist() if show_anom_only else results.index.tolist()
    if sort_by_score and "score_iforest" in results.columns:
        id_pool = results.loc[id_pool].sort_values("score_iforest").index.tolist()

    if not id_pool:
        # An empty options list would break st.selectbox; fall back to all events.
        st.info("No anomalous events were flagged — showing all events instead.")
        id_pool = results.index.tolist()

    selected_event = st.selectbox("Select Event ID", options=id_pool, index=0, key="insp_sel")
    row = results.loc[selected_event]

    st.divider()

    col_info, col_gauge = st.columns([2, 1])

    with col_info:
        st.subheader(f"Event ID: {selected_event}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lepton pT", f"{row.get('lepton_pT', 0):.3f}")
        m2.metric("Missing E", f"{row.get('missing_energy_mag', 0):.3f}")
        m3.metric("Jet 1 pT", f"{row.get('jet_1_pt', 0):.3f}")
        m4.metric("Consensus Votes", f"{int(row.get('consensus_votes', 0))} / 3")

        is_flagged = bool(row.get("is_anomaly", False))
        if is_flagged:
            st.warning("⚠️ **Anomalous event** — flagged by ≥ 2 models.")
        else:
            st.success("✅ Event appears normal.")

        st.markdown("**Per-model scores:**")
        score_md = "  |  ".join(
            f"**{MODEL_LABELS.get(n, n)}**: `{row.get(f'score_{n}', 0):.4f}`"
            for n in MODEL_NAMES if f"score_{n}" in row.index
        )
        st.markdown(score_md)

    with col_gauge:
        if_score = row.get("score_iforest", 0)
        st.plotly_chart(anomaly_score_gauge(float(if_score)), width="stretch")

    st.divider()

    st.subheader("Anomaly Explanation — Top Feature Deviations")
    raw_features = results[feature_cols]
    event_exp = explain_event(selected_event, raw_features, top_n=10)
    st.plotly_chart(feature_importance_bar(event_exp), width="stretch")

    st.divider()

    st.subheader("Feature Profile (Normalised)")
    radar_cols = feature_cols[:12]
    scaler = MinMaxScaler()
    normed = pd.DataFrame(
        scaler.fit_transform(results[radar_cols]),
        columns=radar_cols, index=results.index,
    )
    st.plotly_chart(event_radar(normed.loc[selected_event], radar_cols), width="stretch")

    with st.expander("All feature values"):
        st.dataframe(row[feature_cols].to_frame().T, width="stretch")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

with page_compare:
    st.header("Model Comparison")

    st.subheader("Score Distributions")
    st.plotly_chart(model_score_comparison(scores_dict), width="stretch")

    st.divider()

    st.subheader("Model Agreement")
    st.plotly_chart(model_agreement_bar(consensus_votes), width="stretch")

    st.divider()

    st.subheader("Cross-Model Flagging")
    for n_votes in [3, 2, 1]:
        mask = consensus_votes >= n_votes
        count = mask.sum()
        label = f"Flagged by **{n_votes}** model{'s' if n_votes > 1 else ''}"
        st.markdown(f"{label}: **{count:,}** events")

    st.divider()

    st.subheader("Top Anomalous Events (Consensus)")
    top_n = st.slider("Number of events", 5, 50, 20, key="cmp_topn")
    top_df = results[is_anomaly].copy()
    if "score_iforest" in top_df.columns:
        top_df = top_df.sort_values("score_iforest")

    display_cols = [f"score_{n}" for n in MODEL_NAMES if f"score_{n}" in top_df.columns]
    if "consensus_votes" in top_df.columns:
        display_cols += ["consensus_votes"]
    st.dataframe(top_df[display_cols].head(top_n), width="stretch")

    st.divider()

    st.subheader("Score Correlation Between Models")
    cmp_c1, cmp_c2 = st.columns(2)
    model_options = [n for n in MODEL_NAMES if f"score_{n}" in results.columns]
    with cmp_c1:
        cmp_x = st.selectbox("Model X", model_options, index=0, key="cmp_x")
    with cmp_c2:
        cmp_y = st.selectbox("Model Y", model_options, index=min(1, len(model_options) - 1), key="cmp_y")

    if cmp_x != cmp_y:
        st.plotly_chart(
            feature_scatter(results, f"score_{cmp_x}", f"score_{cmp_y}", is_anomaly, if_scores),
            width="stretch",
        )
