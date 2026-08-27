"""
Dimensionality reduction visualizations for ColliderGuard.

Projects the high-dimensional event feature space into 2D using PCA and t-SNE,
then renders interactive Plotly scatter plots with anomaly colouring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ── Embedding computation ────────────────────────────────────────────────────

def compute_pca(X_scaled: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, PCA]:
    pca = PCA(n_components=n_components, random_state=42)
    coords = pca.fit_transform(X_scaled)
    return coords, pca


def compute_tsne(
    X_scaled: np.ndarray,
    n_components: int = 2,
    perplexity: float = 30.0,
    max_iter: int = 1000,
) -> np.ndarray:
    # scikit-learn requires perplexity < n_samples; clamp so small runs
    # (e.g. `train_model.py --n-sample 500`) still produce an embedding.
    effective_perplexity = max(2.0, min(perplexity, (len(X_scaled) - 1) / 3.0))
    tsne = TSNE(
        n_components=n_components,
        perplexity=effective_perplexity,
        max_iter=max_iter,
        random_state=42,
        init="pca",
    )
    return tsne.fit_transform(X_scaled)


# ── Plotly figures ───────────────────────────────────────────────────────────

def _embedding_scatter(
    coords: np.ndarray,
    is_anomaly: np.ndarray,
    scores: np.ndarray | None,
    title: str,
    x_label: str,
    y_label: str,
) -> go.Figure:
    plot_df = pd.DataFrame({
        x_label: coords[:, 0],
        y_label: coords[:, 1],
        "class": np.where(is_anomaly, "Anomalous", "Normal"),
    })
    if scores is not None:
        plot_df["anomaly_score"] = scores

    color_map = {"Normal": "rgba(99,110,250,0.30)", "Anomalous": "#EF553B"}
    fig = px.scatter(
        plot_df,
        x=x_label,
        y=y_label,
        color="class",
        color_discrete_map=color_map,
        hover_data=["anomaly_score"] if scores is not None else None,
        title=title,
        category_orders={"class": ["Normal", "Anomalous"]},
    )
    fig.update_traces(marker_size=3, selector=dict(name="Normal"))
    fig.update_traces(marker_size=5, selector=dict(name="Anomalous"))
    fig.update_layout(template="plotly_dark", height=560)
    return fig


def pca_scatter(
    coords: np.ndarray,
    is_anomaly: np.ndarray,
    scores: np.ndarray | None = None,
    explained_var: tuple[float, float] | None = None,
) -> go.Figure:
    x_lab = f"PC 1 ({explained_var[0]:.1%})" if explained_var else "PC 1"
    y_lab = f"PC 2 ({explained_var[1]:.1%})" if explained_var else "PC 2"
    return _embedding_scatter(
        coords, is_anomaly, scores,
        title="PCA Projection — Collision Events",
        x_label=x_lab, y_label=y_lab,
    )


def tsne_scatter(
    coords: np.ndarray,
    is_anomaly: np.ndarray,
    scores: np.ndarray | None = None,
) -> go.Figure:
    return _embedding_scatter(
        coords, is_anomaly, scores,
        title="t-SNE Projection — Collision Events",
        x_label="t-SNE 1", y_label="t-SNE 2",
    )


def pca_explained_variance_bar(pca: PCA) -> go.Figure:
    """Bar chart of PCA explained variance ratios."""
    ratios = pca.explained_variance_ratio_
    cum = np.cumsum(ratios)
    n = len(ratios)
    fig = go.Figure()
    fig.add_bar(x=list(range(1, n + 1)), y=ratios, name="Individual", marker_color="#636EFA")
    fig.add_scatter(x=list(range(1, n + 1)), y=cum, name="Cumulative", line=dict(color="#EF553B", width=2))
    fig.update_layout(
        template="plotly_dark",
        title="PCA Explained Variance",
        xaxis_title="Principal Component",
        yaxis_title="Explained Variance Ratio",
        height=360,
    )
    return fig
