"""
Visualization helpers for ColliderGuard.

Interactive Plotly charts for anomaly scores, feature distributions,
correlation analysis, and event-level profiles.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


# ── Anomaly score visualizations ─────────────────────────────────────────────

def anomaly_score_histogram(
    scores: np.ndarray,
    threshold: float = -0.05,
    model_name: str = "",
) -> go.Figure:
    title = "Distribution of Anomaly Scores"
    if model_name:
        title += f" — {model_name}"
    fig = px.histogram(
        x=scores, nbins=80,
        color_discrete_sequence=["#636EFA"],
        labels={"x": "Anomaly Score", "y": "Count"},
        title=title,
    )
    fig.add_vline(
        x=threshold, line_dash="dash", line_color="#EF553B",
        annotation_text=f"Threshold ({threshold:.3f})",
        annotation_position="top right",
        annotation_font_color="#EF553B",
    )
    fig.update_layout(template="plotly_dark", height=400)
    return fig


def anomaly_score_gauge(score: float, threshold: float = -0.05) -> go.Figure:
    color = "#EF553B" if score < threshold else "#00CC96"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"valueformat": ".4f"},
        title={"text": "Anomaly Score (IF)"},
        gauge={
            "axis": {"range": [-0.35, 0.25]},
            "bar": {"color": color},
            "steps": [
                {"range": [-0.35, threshold], "color": "rgba(239,85,59,0.2)"},
                {"range": [threshold, 0.25], "color": "rgba(0,204,150,0.15)"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 2},
                "thickness": 0.8,
                "value": threshold,
            },
        },
    ))
    fig.update_layout(template="plotly_dark", height=280, width=400)
    return fig


# ── Feature distribution ─────────────────────────────────────────────────────

def feature_distribution(
    df: pd.DataFrame,
    column: str,
    is_anomaly: np.ndarray | pd.Series | None = None,
) -> go.Figure:
    plot_df = df[[column]].copy()
    if is_anomaly is not None:
        plot_df["class"] = np.where(is_anomaly, "Anomalous", "Normal")
        color_map = {"Normal": "#636EFA", "Anomalous": "#EF553B"}
        fig = px.histogram(
            plot_df, x=column, color="class",
            color_discrete_map=color_map, barmode="overlay",
            nbins=60, opacity=0.7,
            labels={column: column.replace("_", " ").title()},
            title=f"Feature Distribution — {column}",
        )
    else:
        fig = px.histogram(
            plot_df, x=column, nbins=60,
            color_discrete_sequence=["#636EFA"],
            labels={column: column.replace("_", " ").title()},
            title=f"Feature Distribution — {column}",
        )
    fig.update_layout(template="plotly_dark", height=400)
    return fig


# ── Two-feature scatter ──────────────────────────────────────────────────────

def feature_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    is_anomaly: np.ndarray | pd.Series,
    scores: np.ndarray | None = None,
) -> go.Figure:
    plot_df = df[[x_col, y_col]].copy()
    plot_df["class"] = np.where(is_anomaly, "Anomalous", "Normal")
    if scores is not None:
        plot_df["anomaly_score"] = scores

    color_map = {"Normal": "rgba(99,110,250,0.35)", "Anomalous": "#EF553B"}
    fig = px.scatter(
        plot_df, x=x_col, y=y_col, color="class",
        color_discrete_map=color_map,
        hover_data=["anomaly_score"] if scores is not None else None,
        labels={
            x_col: x_col.replace("_", " ").title(),
            y_col: y_col.replace("_", " ").title(),
        },
        title=f"{x_col} vs {y_col} — Anomalies Highlighted",
        category_orders={"class": ["Normal", "Anomalous"]},
    )
    fig.update_traces(marker_size=4, selector=dict(name="Normal"))
    fig.update_traces(marker_size=6, selector=dict(name="Anomalous"))
    fig.update_layout(template="plotly_dark", height=520)
    return fig


# ── Correlation heatmap ──────────────────────────────────────────────────────

def correlation_heatmap(df: pd.DataFrame, columns: list[str] | None = None) -> go.Figure:
    if columns:
        df = df[columns]
    corr = df.corr()
    labels = [c.replace("_", " ").title() for c in corr.columns]

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=labels, y=labels,
        colorscale="RdBu_r", zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont={"size": 8},
    ))
    fig.update_layout(
        template="plotly_dark",
        title="Feature Correlation Matrix",
        height=700, width=800,
        xaxis_tickangle=-45,
    )
    return fig


# ── Event-level radar ────────────────────────────────────────────────────────

def event_radar(event_row: pd.Series, feature_cols: list[str]) -> go.Figure:
    vals = event_row[feature_cols].values.astype(float)
    labels = [c.replace("_", " ").title() for c in feature_cols]
    vals_closed = np.append(vals, vals[0])
    labels_closed = labels + [labels[0]]

    fig = go.Figure(go.Scatterpolar(
        r=vals_closed, theta=labels_closed,
        fill="toself", line_color="#636EFA",
        fillcolor="rgba(99,110,250,0.25)",
    ))
    fig.update_layout(
        template="plotly_dark",
        polar=dict(radialaxis=dict(visible=True)),
        showlegend=False, height=420,
        title="Event Feature Profile (Normalised)",
    )
    return fig


# ── Model comparison charts ──────────────────────────────────────────────────

def model_score_comparison(scores_dict: dict[str, np.ndarray]) -> go.Figure:
    """Overlaid histograms of anomaly scores from each model."""
    fig = go.Figure()
    colors = {"iforest": "#636EFA", "lof": "#EF553B", "ocsvm": "#00CC96"}
    for name, sc in scores_dict.items():
        fig.add_trace(go.Histogram(
            x=sc, nbinsx=80, opacity=0.55,
            name=name.upper(),
            marker_color=colors.get(name, "#AB63FA"),
        ))
    fig.update_layout(
        template="plotly_dark", barmode="overlay",
        title="Anomaly Score Distributions — All Models",
        xaxis_title="Anomaly Score", yaxis_title="Count",
        height=420,
    )
    return fig


def model_agreement_bar(consensus_votes: np.ndarray) -> go.Figure:
    """Bar chart showing how many events are flagged by 0, 1, 2, or 3 models."""
    n_models = int(consensus_votes.max()) if len(consensus_votes) else 3
    vote_levels = range(n_models + 1)
    counts = [int((consensus_votes == v).sum()) for v in vote_levels]
    labels = [f"{v} model{'s' if v != 1 else ''}" for v in vote_levels]
    palette = ["#00CC96", "#636EFA", "#FFA15A", "#EF553B"]
    colors = [palette[v % len(palette)] for v in vote_levels]

    fig = go.Figure(go.Bar(
        x=labels, y=counts,
        marker_color=colors,
        text=counts, textposition="auto",
    ))
    fig.update_layout(
        template="plotly_dark",
        title="Model Agreement — How Many Models Flag Each Event",
        xaxis_title="Number of Models Flagging Event",
        yaxis_title="Event Count",
        height=380,
    )
    return fig


def feature_importance_bar(explanation_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar of feature z-scores for a single event explanation."""
    df = explanation_df.sort_values("abs_z", ascending=True)
    colors = ["#EF553B" if z > 0 else "#636EFA" for z in df["z_score"]]
    fig = go.Figure(go.Bar(
        x=df["z_score"].values,
        y=[f.replace("_", " ").title() for f in df["feature"]],
        orientation="h",
        marker_color=colors,
        text=[f"{z:.2f}" for z in df["z_score"]],
        textposition="auto",
    ))
    fig.update_layout(
        template="plotly_dark",
        title="Feature Deviation (Z-Score) — Top Anomaly Drivers",
        xaxis_title="Z-Score (distance from population mean)",
        height=max(300, len(df) * 35),
    )
    return fig


# ── Legacy helpers (backward compatibility) ──────────────────────────────────

def momentum_scatter(event_particles: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        event_particles, x="px", y="py", color="energy",
        size=np.abs(event_particles["pz"]).clip(lower=0.5).values,
        color_continuous_scale="Turbo",
        labels={"px": "p_x (GeV)", "py": "p_y (GeV)", "energy": "Energy (GeV)"},
        title="Particle Momentum (px vs py)",
    )
    fig.update_layout(template="plotly_dark", width=600, height=500)
    return fig


def energy_histogram(event_particles: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        event_particles, x="energy", nbins=20,
        color_discrete_sequence=["#636EFA"],
        labels={"energy": "Energy (GeV)"},
        title="Particle Energy Distribution",
    )
    fig.update_layout(template="plotly_dark", width=600, height=400)
    return fig
