"""
Anomaly detection models for ColliderGuard.

Provides:
  - CollisionAnomalyDetector  (single Isolation Forest — backward compatible)
  - MultiModelDetector         (IF + LOF + OneClassSVM with consensus scoring)
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


# ── Result containers ────────────────────────────────────────────────────────

@dataclass
class AnomalyResult:
    """Per-event results from a single model."""
    event_features: pd.DataFrame
    anomaly_scores: np.ndarray
    predictions: np.ndarray  # 1 = normal, -1 = anomalous

    @property
    def labels(self) -> pd.Series:
        return pd.Series(
            np.where(self.predictions == -1, "anomalous", "normal"),
            index=self.event_features.index,
            name="label",
        )

    def to_dataframe(self) -> pd.DataFrame:
        out = self.event_features.copy()
        out["anomaly_score"] = self.anomaly_scores
        out["is_anomaly"] = self.predictions == -1
        out.index.name = "event_id"
        return out


@dataclass
class MultiModelResult:
    """Results from all three detectors plus consensus."""
    features: pd.DataFrame
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    predictions: dict[str, np.ndarray] = field(default_factory=dict)

    def consensus_anomaly(self, min_votes: int = 2) -> np.ndarray:
        """Boolean array — True if >= *min_votes* models flag the event."""
        votes = np.stack([p == -1 for p in self.predictions.values()], axis=0)
        return votes.sum(axis=0) >= min_votes

    def to_dataframe(self) -> pd.DataFrame:
        out = self.features.copy()
        for name in self.scores:
            out[f"score_{name}"] = self.scores[name]
            out[f"anomaly_{name}"] = self.predictions[name] == -1
        out["consensus_votes"] = np.stack(
            [p == -1 for p in self.predictions.values()], axis=0
        ).sum(axis=0)
        out["is_anomaly"] = self.consensus_anomaly()
        out.index.name = "event_id"
        return out


# ── Multi-model detector ─────────────────────────────────────────────────────

class MultiModelDetector:
    """Trains IsolationForest, LocalOutlierFactor, and OneClassSVM together."""

    MODEL_NAMES = ("iforest", "lof", "ocsvm")

    def __init__(
        self,
        contamination: float = 0.02,
        n_estimators: int = 200,
        svm_subsample: int = 5_000,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.random_state = random_state
        self.svm_subsample = svm_subsample

        self.iforest = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        self.lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=False,
        )
        self.ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=contamination)
        self.scaler = StandardScaler()
        self._feature_columns: list[str] = []

    def fit(self, features: pd.DataFrame) -> MultiModelResult:
        self._feature_columns = list(features.columns)
        X = features.values.astype(np.float64)
        X_scaled = self.scaler.fit_transform(X)

        result = MultiModelResult(features=features)

        # Isolation Forest — full dataset
        self.iforest.fit(X_scaled)
        result.scores["iforest"] = self.iforest.decision_function(X_scaled)
        result.predictions["iforest"] = self.iforest.predict(X_scaled)

        # LOF — full dataset (novelty=False: scores available via attribute)
        lof_preds = self.lof.fit_predict(X_scaled)
        result.scores["lof"] = self.lof.negative_outlier_factor_
        result.predictions["lof"] = lof_preds

        # OneClassSVM — train on subsample, score full dataset
        rng = np.random.RandomState(self.random_state)
        n = min(self.svm_subsample, len(X_scaled))
        idx = rng.choice(len(X_scaled), size=n, replace=False)
        self.ocsvm.fit(X_scaled[idx])
        result.scores["ocsvm"] = self.ocsvm.decision_function(X_scaled)
        result.predictions["ocsvm"] = self.ocsvm.predict(X_scaled)

        return result

    def save(self, directory: str | pathlib.Path) -> None:
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, d / "scaler.joblib")
        joblib.dump(self.iforest, d / "iforest.joblib")
        joblib.dump(self.lof, d / "lof.joblib")
        joblib.dump(self.ocsvm, d / "ocsvm.joblib")
        joblib.dump(self._feature_columns, d / "feature_columns.joblib")

    def load(self, directory: str | pathlib.Path) -> None:
        d = pathlib.Path(directory)
        self.scaler = joblib.load(d / "scaler.joblib")
        self.iforest = joblib.load(d / "iforest.joblib")
        self.lof = joblib.load(d / "lof.joblib")
        self.ocsvm = joblib.load(d / "ocsvm.joblib")
        self._feature_columns = joblib.load(d / "feature_columns.joblib")


# ── Legacy single-model detector (backward compatible) ───────────────────────

class CollisionAnomalyDetector:
    """Wraps Isolation Forest with feature scaling for collision event data."""

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        random_state: int = 42,
    ):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        self._is_fitted = False
        self._feature_columns: list[str] | None = None

    def fit_features(self, features: pd.DataFrame) -> AnomalyResult:
        self._feature_columns = list(features.columns)
        X = features.values.astype(np.float64)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self._is_fitted = True
        scores = self.model.decision_function(X_scaled)
        preds = self.model.predict(X_scaled)
        return AnomalyResult(event_features=features, anomaly_scores=scores, predictions=preds)

    def predict_features(self, features: pd.DataFrame) -> AnomalyResult:
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted yet.")
        X = features.values.astype(np.float64)
        X_scaled = self.scaler.transform(X)
        scores = self.model.decision_function(X_scaled)
        preds = self.model.predict(X_scaled)
        return AnomalyResult(event_features=features, anomaly_scores=scores, predictions=preds)

    def fit(self, raw_df: pd.DataFrame) -> AnomalyResult:
        from features.feature_engineering import FEATURE_COLUMNS, aggregate_event_features
        event_features = aggregate_event_features(raw_df)
        return self.fit_features(event_features[FEATURE_COLUMNS])

    def predict(self, raw_df: pd.DataFrame) -> AnomalyResult:
        from features.feature_engineering import FEATURE_COLUMNS, aggregate_event_features
        event_features = aggregate_event_features(raw_df)
        return self.predict_features(event_features[FEATURE_COLUMNS])

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "model": self.model, "feature_columns": self._feature_columns}, path)

    def load(self, path: str | pathlib.Path) -> None:
        data = joblib.load(path)
        self.scaler = data["scaler"]
        self.model = data["model"]
        self._feature_columns = data.get("feature_columns")
        self._is_fitted = True
