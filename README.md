# ColliderGuard

Research-quality exploratory tool for **CERN particle collision anomaly analysis**. Trains three independent anomaly detection models on real HIGGS collision data, provides interpretable explanations for flagged events, and renders everything in a polished five-page interactive dashboard.

## Architecture

```
collider_guard/
│
├── app.py                          Streamlit dashboard (5 pages)
├── dataset_downloader.py           Stream-downloads HIGGS data from UCI (~13 MB, `--offline` fallback)
├── data_loader.py                  Raw CSV loading and cleaning
├── data_preprocessing.py           Normalization, derived features, caching
├── train_model.py                  Multi-model training pipeline
├── explainability.py               Z-score feature attribution per event
├── generate_sample_data.py         Synthetic data generator (HIGGS + legacy schemas)
├── requirements.txt
│
├── data/
│   ├── higgs_raw.csv               Streamed CERN HIGGS subset
│   ├── higgs_clean.csv             Cleaned sample
│   ├── higgs_processed.csv         With derived physics features
│   ├── anomaly_results.csv         All model scores + consensus flags
│   ├── embeddings.csv              PCA + t-SNE 2D coordinates
│   ├── explanations.csv            Per-anomaly feature attributions
│   ├── feature_importance.csv      Global feature importance ranking
│   └── models/                     Serialised model artefacts (joblib)
│
├── features/
│   ├── feature_engineering.py      Legacy per-particle aggregation
│   └── physics_features.py         Derived kinematic features
│
├── models/
│   └── anomaly_model.py            MultiModelDetector + legacy detector
│
└── visualization/
    ├── event_plots.py              Charts: histograms, scatter, heatmap, radar, bars
    └── pca_visualization.py        PCA + t-SNE projection charts
```

## Pipeline

```
dataset_downloader.py          Stream 50K real HIGGS events (~13 MB, ~25s)
        │
        ▼
data_preprocessing.py          Clean → derive physics features → normalize
        │
        ▼
train_model.py                 Train 3 models → PCA/t-SNE → explainability
        │
        ▼
app.py                         Interactive 5-page Streamlit dashboard
```

### Models

| Model | Approach | Speed | Notes |
|---|---|---|---|
| **Isolation Forest** | Random partitioning of feature space | Fast | Primary detector; trained on full dataset |
| **Local Outlier Factor** | k-NN density estimation | Medium | Captures local density anomalies |
| **One-Class SVM** | RBF kernel boundary | Slower | Trained on 5K subsample, scored on full 50K |

Consensus: an event is flagged anomalous if **≥ 2 of 3** models agree.

### Explainability

For each anomalous event, z-scores are computed across all features relative to the population mean/std. The features with the largest absolute z-scores are reported as the primary anomaly drivers — making the detection interpretable.

### Dataset

The **HIGGS dataset** contains 11 million simulated collision events from CERN. Each event has 28 kinematic features (lepton pT, jet momenta, pseudorapidity, azimuthal angles, b-tags, and invariant masses). The stream-downloader extracts only the first 50,000 events (~13 MB transfer).

7 additional physics-inspired features are derived: total jet pT, total b-tag, jet pT asymmetry, lepton-MET delta-phi, total invariant mass, feature spread, and MET/lepton pT ratio.

Reference: Baldi, Sadowski, Whiteson — *Searching for Exotic Particles in High-Energy Physics with Deep Learning* (Nature Communications, 2014).

## Quick Start

Requires Python 3.11+.

```bash
cd collider-guard

# 1. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download 50,000 real CERN collision events
python dataset_downloader.py

# 3. Train all models + compute embeddings + explainability
python train_model.py

# 4. Launch the dashboard
streamlit run app.py
```

### Running offline

`dataset_downloader.py` needs outbound HTTPS to `archive.ics.uci.edu`.  If that
host is unreachable the download exits with a clear message rather than a
traceback, and you can substitute a synthetic dataset with the identical
29-column schema:

```bash
python dataset_downloader.py --offline --n-rows 10000
python train_model.py --n-sample 10000 --skip-tsne
streamlit run app.py
```

The synthetic events reproduce the *shape* of the HIGGS feature space (heavy-tailed
pT, standard-normal pseudorapidity, discretised b-tags, unit-scale invariant masses)
so every code path exercises realistically — but they are **not** real CERN
measurements, so no physics conclusion should be drawn from them.

The same generator is available directly:

```bash
python generate_sample_data.py --schema higgs --n-events 10000
python generate_sample_data.py --schema particles   # legacy per-particle rows
```

## Dashboard Pages

### 1. Dataset Overview
Event count, anomaly ratio, score histogram, feature scatter with anomalies highlighted.

### 2. Feature Explorer
Per-feature distributions split by anomaly class, correlation heatmap, pairwise scatter, global feature importance ranking.

### 3. Event Map
PCA and t-SNE 2D projections of the full feature space. Anomalous events (red) form visible clusters.

### 4. Event Inspector
Select any event. View per-model scores, anomaly gauge, z-score explanation bar chart showing which physics features make the event unusual, and a normalised radar profile.

### 5. Model Comparison
Overlaid score distributions, model agreement bar chart, score correlation scatter, and a table of top consensus anomalies.

## Configuration

| Parameter | Default | CLI flag | Description |
|---|---|---|---|
| n_sample | 50,000 | `--n-sample` | Events to sample |
| contamination | 0.02 | `--contamination` | Anomaly fraction for all models |
| n_estimators | 200 | `--n-estimators` | Isolation Forest trees |
| svm_subsample | 5,000 | `--svm-subsample` | OneClassSVM training subset size |
| seed | 42 | `--seed` | Random seed for reproducibility |
| skip_tsne | false | `--skip-tsne` | Skip t-SNE computation |

`dataset_downloader.py` takes `--n-rows` (default 50,000) and `--offline`.

## License

MIT
