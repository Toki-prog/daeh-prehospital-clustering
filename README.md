# DAEH Prehospital Emergency Zone Clustering

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL-FFF000?logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![Pandera](https://img.shields.io/badge/Pandera-Validation-5C2D91)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

End-to-end unsupervised learning pipeline that segments prehospital emergency response zones using the Dominican Republic's DAEH public assistance records (2024–2026). The project goes beyond a single cluster plot: it combines columnar SQL feature engineering in **DuckDB**, schema validation with **Pandera**, experiment tracking in **MLflow**, descriptive statistical testing in **SciPy**, and an interactive **Streamlit** explorer.

![Streamlit dashboard](docs/images/streamlit_dashboard.png)

## Table of Contents

- [Key Finding](#key-finding)
- [Pipeline Overview](#pipeline-overview)
- [Dataset and Engineered Features](#dataset-and-engineered-features)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Experiment Results (MLflow)](#experiment-results-mlflow)
- [Cluster Profiles](#cluster-profiles)
- [Statistical Validation](#statistical-validation-descriptive-diagnostics)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Data Availability](#data-availability)
- [License](#license)
- [Author](#author)

## Key Finding

A headline silhouette score of **0.739** for K-Means (`k = 2`) looks like a clean split into two operational regimes. Inspecting the cluster profiles shows what the model actually isolated: not two balanced segments, but a **small outlier group** separated from the rest of the network.

| | Cluster 0 (baseline) | Cluster 1 (outliers) |
|---|---:|---:|
| Zones | 119 (96.75%) | 4 (3.25%) |
| Events | 1,434,910 | 3,218 (0.22% of 1,438,128) |

All four outlier zones (`S-PED`, `S-CZA`, `S-JIA`, `S-OVI`) share the `S-` prefix and belong to `ZONA NORTE`. Compared with the baseline median, they show:

- **3.98x lower** event volume
- **2.71x higher** annual volatility (led by `S-CZA` at 1.6088)
- **22.2% faster** event creation latency
- A **higher fast-arrival rate** (54.56%–69.19% vs. a 31.6% baseline median)

> **Takeaway:** the high silhouette score reflects the isolation of a few atypical zones, not a meaningful partition of the network. Once more than two clusters are requested, silhouette falls to 0.22–0.27, which means the 119 baseline zones have no crisp internal structure in this feature space.

## Pipeline Overview

```mermaid
flowchart LR
    A[Raw DAEH CSVs<br/>2024-2026] -->|DuckDB SQL| B[Gold Parquet<br/>12 features x 123 zones]
    B --> C[Pandera<br/>schema validation]
    C --> D[log1p + median imputation<br/>+ RobustScaler]
    D --> E[K-Means / HDBSCAN<br/>8 MLflow runs]
    D --> F[UMAP 2D<br/>visualization only]
    E --> G[Cluster profiles +<br/>Kruskal-Wallis]
    E --> H[Streamlit dashboard]
    F --> H
    G --> H
```

| Step | Script | Output |
|---|---|---|
| 1. Feature engineering | `src/01_feature_engineering_duckdb.py` runs `sql/feature_engineering.sql` | `data/gold/zone_features.parquet` |
| 2. Validation | `src/02_validate_pandera.py` | Pass/fail on the gold table |
| 3. Clustering | `src/03_clustering_mlflow.py` | MLflow runs, `reports/figures/umap_*.html`, `data/gold/zone_clusters.parquet` |
| 4. Statistics | `src/04_stat_validation.py` | `reports/kruskal_wallis_validation.csv`, `reports/cluster_profiles.csv` |
| 5. Dashboard | `src/app_streamlit.py` | Interactive app |
| EDA | `notebooks/01_eda_and_insights.ipynb` | Distributions, correlations, cluster review |

**Details by stage**

1. **Feature engineering (DuckDB SQL).** Reads the raw 2024–2026 CSVs as text (`all_varchar = true`) with quote and escape handling (`quote = '"'`, `escape = '"'`), parses timestamp and duration strings with `TRY_CAST`, aggregates events per zone, and exports the **gold** table: **12 operational features** across **123 zones**. Zones with fewer than 50 events are dropped (`HAVING COUNT(*) >= 50`).
2. **Validation (Pandera).** A `DataFrameSchema` enforces column types, unique zones, bounded proportions (`Check.in_range(0, 1)`), duration ranges, non-negative volatility, and a minimum volume per zone (`Check.ge(50)`). Validation runs lazily so every violation is reported at once.
3. **Clustering and tracking (MLflow).** `total_events` is log-transformed (`log1p`), missing values are median-imputed, and all 12 features are scaled with `RobustScaler`. Eight runs are logged under the `DAEH-Prehospital-Zone-Clustering` experiment: K-Means (`k = 2..6`, `n_init = 20`) and HDBSCAN (`min_cluster_size = 5, 8, 10`). The K-Means run with the best silhouette is exported as the final labeling. UMAP (`n_neighbors = 15`, `min_dist = 0.1`) is used **only** for 2D visualization; clustering runs in the full 12-feature space. All stochastic steps use `random_state = 42`.
4. **Statistical profiling (SciPy).** Median feature profiles per cluster and Kruskal-Wallis tests as a descriptive check of which features separate the clusters. Noise points (`cluster = -1`) are excluded.
5. **Interactive exploration (Streamlit).** PSAP multiselect filter (`ZONA NORTE`, `ZONA METRO`), KPI cards (zones, events, clusters), a UMAP scatter sized by event volume with hover tooltips, a sortable zone table, and the Kruskal-Wallis results.

## Dataset and Engineered Features

- **Scale:** 1,438,128 unlabeled emergency assistance events across 123 zones.
- **Coverage:** `ZONA NORTE` accounts for 91 zones and 610,706 events; the remaining 32 zones fall under `ZONA METRO`.
- **Period:** 2024–2026.

| Feature | Definition (zone level) |
|---|---|
| `total_events` | Number of events (enters the model as `log1p`) |
| `avg_duration_min`, `median_duration_min`, `p90_duration_min` | Mean, median and 90th percentile of the creation-to-closure duration, parsed from `H:MM:SS` into minutes |
| `avg_creation_latency_sec` | Mean seconds between call answered and event creation (values outside 0–3,600 s are excluded) |
| `pct_priority_1` | Share of events with priority 1 |
| `pct_fast_dispatch` | Share of events whose creation-to-dispatch range label starts with `< 2` |
| `pct_fast_arrival` | Share of events whose dispatch-to-arrival range label starts with `< 10` |
| `pct_hospital_transfer` | Share of events whose completion code contains `TRASLADO` |
| `pct_event_not_found` | Share of events whose completion code contains `NOENCONTR` |
| `pct_night_event` | Share of events between 20:00 and 05:59 |
| `annual_volatility_cv` | Coefficient of variation (`STDDEV_SAMP / AVG`) of yearly event counts |

Metadata columns carried alongside the features: `zone`, `psap`, `dominant_event_type` and, after clustering, `cluster`, `umap_1`, `umap_2` (in `data/gold/zone_clusters.parquet`).

## Exploratory Data Analysis

The EDA notebook (`notebooks/01_eda_and_insights.ipynb`) validates the gold table before modeling:

- **Data quality:** 123 zones and no missing values in any of the 12 features.
- **Heavy-tailed volume:** mean 11,692 events per zone vs. a median of 2,967 (range 53–107,494). This skew motivates the `log1p` transform and the use of `RobustScaler`.
- **Largest zones:** the five busiest zones (`S-B3`, `S-A1`, `S-A3`, `S-B2`, `S-B1`) all belong to `ZONA METRO`, which is consistent with the 4 outlier zones being small `ZONA NORTE` zones.
- **Feature correlation:** the Spearman matrix below shows two blocks of redundant features that implicitly receive extra weight in Euclidean distance.

![Spearman correlation matrix](docs/images/spearman_correlation.png)

- **Duration block:** `avg_duration_min` vs. `p90_duration_min` (ρ = 0.97), `avg` vs. `median` (0.83), `median` vs. `p90` (0.73).
- **Response block:** `pct_fast_dispatch` vs. `pct_fast_arrival` (0.76); both are strongly negatively correlated with the duration features (ρ between -0.59 and -0.74).
- `total_events` and `annual_volatility_cv` are nearly independent of everything else (|ρ| ≤ 0.22).

## Experiment Results (MLflow)

Eight runs were logged under `DAEH-Prehospital-Zone-Clustering`, sorted here by silhouette score.

| Run | Silhouette | Davies-Bouldin | Calinski-Harabasz | Clusters | Noise |
|---|---:|---:|---:|---:|---:|
| **`kmeans_k2` (selected)** | **0.7392** | **0.5983** | **84.13** | 2 | 0% |
| `hdbscan_min5` | 0.3574 | 1.0333 | 10.72 | 2 | 88.6% |
| `kmeans_k4` | 0.2686 | 1.0278 | 59.58 | 4 | 0% |
| `kmeans_k5` | 0.2604 | 0.9632 | 60.99 | 5 | 0% |
| `kmeans_k3` | 0.2540 | 1.3506 | 64.31 | 3 | 0% |
| `kmeans_k6` | 0.2242 | 1.0697 | 58.25 | 6 | 0% |
| `hdbscan_min8` | n/a | n/a | n/a | 0 | 100% |
| `hdbscan_min10` | n/a | n/a | n/a | 0 | 100% |

![MLflow runs](docs/images/mlflow_runs.png)

**Reading the table**

- **Sentinel values.** Runs with fewer than two clusters are logged with metrics of `-1`; this is a placeholder, not a real score.
- **HDBSCAN is not comparable.** `hdbscan_min5` is scored only on the 11.4% of zones it did not label as noise (about 14 zones), so its 0.357 silhouette cannot be compared with the K-Means runs, which score all 123 zones.
- **Why HDBSCAN struggles here.** The sample is small relative to the dimensionality (`n = 123`, 12 features), operational density varies across zones, and `min_cluster_size >= 5` prevents the 4-zone outlier group from forming its own cluster.
- **Interactive UMAP projections** for each run are in `reports/figures/umap_*.html` and are also logged as MLflow artifacts.

## Cluster Profiles

### Median Comparison (`reports/cluster_profiles.csv`)

| Feature | Cluster 0 (`n = 119`) | Cluster 1 (`n = 4`) | Difference / Ratio |
|---|---:|---:|---|
| `total_events` | 3,204.0 | 805.5 | 3.98x lower in C1 |
| `avg_duration_min` | 63.15 | 51.24 | -18.9% |
| `median_duration_min` | 57.36 | 48.60 | -8.76 min |
| `p90_duration_min` | 102.14 | 84.83 | -16.9% |
| `avg_creation_latency_sec` | 127.76 s | 99.335 s | -28.43 s (-22.2%) |
| `pct_priority_1` | 0.646 | 0.670 | +2.4 pp |
| `pct_fast_dispatch` | 0.505 | 0.642 | +13.7 pp |
| `pct_fast_arrival` | 0.316 | 0.581 | +26.5 pp |
| `pct_hospital_transfer` | 0.606 | 0.668 | +6.2 pp |
| `pct_event_not_found` | 0.016 | 0.014 | -0.2 pp |
| `pct_night_event` | 0.392 | 0.356 | -3.6 pp |
| `annual_volatility_cv` | 0.333 | 0.903 | 2.71x higher in C1 |

### Cluster 1 Detail (Outlier Zones)

| Zone | PSAP | Total Events | Annual Volatility (CV) | Avg. Creation Latency (s) | Fast Arrival Rate | Dominant Event Type |
|---|---|---:|---:|---:|---:|---|
| `S-PED` | `ZONA NORTE` | 1,136 | 0.8993 | 92.53 | 69.19% | `ACCI TRANSITO` |
| `S-CZA` | `ZONA NORTE` | 822 | 1.6088 | 106.14 | 56.81% | `ACCI TRANSITO` |
| `S-JIA` | `ZONA NORTE` | 789 | 0.7767 | 86.14 | 59.44% | `ACCI TRANSITO` |
| `S-OVI` | `ZONA NORTE` | 471 | 0.9072 | 112.64 | 54.56% | `EMERG OBSTETR` |

**Note on `S-CZA` volatility.** Under `STDDEV_SAMP(yearly_events) / AVG(yearly_events)` across existing `(zone, year)` rows, a zone present in only two year groups has a theoretical sample CV ceiling of `sqrt(2) ≈ 1.4142`. A value of `1.6088` therefore implies at least three distinct year groups (likely 2024–2026, or a `NULL` year bucket, since the SQL uses `TRY_CAST` on the year and keeps unparsable values as `NULL`). If the 822 events are spread across exactly three positive years, roughly 95% (about 782–783 events) would sit in a single year. This pattern is typically associated with newly onboarded zones, recoding, or residual records, and should be confirmed with the yearly audit listed under [Next Steps](#limitations-and-next-steps).

## Statistical Validation (Descriptive Diagnostics)

Non-parametric Kruskal-Wallis tests (equivalent to Mann-Whitney U for two groups) identified **5 of 12 features** that differ at `alpha = 0.05`.

![Kruskal-Wallis results](docs/images/kruskal_wallis_table.png)

| Feature | Kruskal-Wallis H | p-value | Significant (α = 0.05) |
|---|---:|---:|:---:|
| `annual_volatility_cv` | 11.5164 | 0.0007 | Yes |
| `avg_creation_latency_sec` | 11.4197 | 0.0007 | Yes |
| `pct_fast_arrival` | 9.7064 | 0.0018 | Yes |
| `total_events` | 6.2263 | 0.0126 | Yes |
| `pct_night_event` | 4.5745 | 0.0325 | Yes |
| `avg_duration_min` | 3.1767 | 0.0747 | No |
| `median_duration_min` | 2.4600 | 0.1168 | No |
| `pct_fast_dispatch` | 2.3714 | 0.1236 | No |
| `p90_duration_min` | 2.2415 | 0.1344 | No |
| `pct_event_not_found` | 1.4007 | 0.2366 | No |

The two remaining features, `pct_priority_1` (64.6% vs. 67.0%) and `pct_hospital_transfer` (60.6% vs. 66.8%), are also not differentiated. In other words, the clusters differ in volume, volatility, and response speed, not in case severity or hospital transfer rate.

> **Interpretation caveats.** K-Means built the cluster labels from these same 12 features, so the tests are descriptive diagnostics, not confirmatory inference. Key limitations: post-selection inference ("double dipping"), severe group imbalance (`n = 4` vs. `n = 119`), and unadjusted multiple testing across 12 hypotheses. Under a Bonferroni threshold (`0.05 / 12 ≈ 0.00417`), only `annual_volatility_cv`, `avg_creation_latency_sec`, and `pct_fast_arrival` remain below the cutoff.

## Repository Structure

```text
daeh-prehospital-clustering/
├── data/
│   ├── raw/                        # DAEH CSVs 2024-2026 (not versioned)
│   └── gold/
│       ├── zone_features.parquet   # Zone-level feature matrix (step 1 output)
│       └── zone_clusters.parquet   # Features + cluster labels + 2D UMAP coordinates
├── docs/
│   └── images/                     # README screenshots and figures
├── notebooks/
│   └── 01_eda_and_insights.ipynb   # Exploratory data analysis
├── reports/
│   ├── cluster_profiles.csv        # Median feature summary per cluster
│   ├── kruskal_wallis_validation.csv
│   └── figures/                    # umap_kmeans_k*.html, umap_hdbscan_min*.html
├── sql/
│   └── feature_engineering.sql     # DuckDB zone-level feature engineering
├── src/
│   ├── 01_feature_engineering_duckdb.py  # Runs the SQL: raw CSV -> gold Parquet
│   ├── 02_validate_pandera.py      # Pandera schema validation
│   ├── 03_clustering_mlflow.py     # K-Means / HDBSCAN / UMAP + MLflow tracking
│   ├── 04_stat_validation.py       # Kruskal-Wallis + cluster profiles
│   └── app_streamlit.py            # Streamlit dashboard
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9 or newer
- DuckDB 1.1 or newer
- Local copies of the raw DAEH 2024–2026 CSV files in `data/raw/` (see [Data Availability](#data-availability))

### 1. Clone and install

```bash
git clone https://github.com/Toki-prog/daeh-prehospital-clustering.git
cd daeh-prehospital-clustering

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python src/01_feature_engineering_duckdb.py  # raw CSV -> data/gold/zone_features.parquet
python src/02_validate_pandera.py            # schema and range validation
python src/03_clustering_mlflow.py           # clustering experiments + zone_clusters.parquet
python src/04_stat_validation.py             # Kruskal-Wallis + cluster_profiles.csv
```

The SQL can also be run interactively (for example in DBeaver or the DuckDB CLI) from the repository root, because it uses paths relative to it.

### 3. Explore experiments in MLflow

```bash
mlflow ui
```

Run it from the repository root, open <http://127.0.0.1:5000>, and select the `DAEH-Prehospital-Zone-Clustering` experiment to compare the 8 runs and open the UMAP artifacts.

### 4. Launch the Streamlit dashboard

```bash
streamlit run src/app_streamlit.py
```

Open <http://localhost:8501> to filter by PSAP, inspect zone metrics through hover tooltips, and review the cluster tables and Kruskal-Wallis output.

### 5. (Optional) Open the EDA notebook

```bash
jupyter notebook notebooks/01_eda_and_insights.ipynb
```

## Limitations and Next Steps

- **Yearly audit for Cluster 1:** verify `(zone, year, psap)` counts for `S-PED`, `S-CZA`, `S-JIA`, and `S-OVI` to distinguish coverage changes or recoding from true operational shifts, and confirm whether 2026 covers a full 12 months.
- **Official zone mapping:** validate the `S-` prefix and the four zone codes against the official DAEH catalog before assigning municipality names.
- **SQL hardening:** replace `ANY_VALUE(b.psap)` with a deterministic rule (for example, mode by event count or most recent assignment) in case a zone changed PSAP between 2024 and 2026, and report how many rows have an unparsable year, timestamp or duration.
- **Multicollinearity:** the duration features (ρ up to 0.97) and the dispatch/arrival pair (ρ = 0.76) are redundant. Address them via feature selection or PCA, and compare clustering stability before and after.
- **Outlier sensitivity:** `RobustScaler` rescales outliers but does not remove their pull on Euclidean distance. Consider evaluating K-Means with and without the 4 outlier zones.
- **Model selection:** choosing `k` by maximum silhouette favors `k = 2` whenever a tiny outlier group exists. Add stability analysis (bootstrap or seed sensitivity) as a complementary criterion.
- **Second-stage segmentation:** once outliers are audited and separated, re-run clustering exclusively on the 119 baseline zones to look for balanced operational segments.
- **Productionization:** add `pytest` unit and integration tests, raw data versioning (DVC or SHA-256 hashes), drift monitoring, containerization (`Dockerfile`), and CI checks that run Pandera validation on every commit.

## Data Availability

Raw DAEH prehospital assistance CSVs (2024–2026) come from public records of the Dominican Republic and are excluded from version control because of their size. The SQL expects the following columns: `EVENT ID`, `FECHA Y HORA DE LLAMADA CONTESTADA`, `FECHA Y HORA CREACIÓN EVENTO`, `MES`, `AÑO`, `TIPO DE EVENTO`, `ZONA`, `CÓDIGO DE FINALIZACIÓN`, `ESTATUS`, `PRIORIDAD`, `HORA DEL DIA`, `DIA`, `PSAP`, `DESDE CREACIÓN HASTA CIERRE`, `RANGO DE CREACIÓN A DESPACHO DE UNIDAD`, and `RANGO DE DESPACHO DE UNIDAD A LLEGADA AL EVENTO`.

## License

This project is released under the [MIT License](LICENSE). The code is open source; the underlying DAEH data remains subject to the terms of its original public source.

## Author

**Juan Antonio Perez Crespo**: GitHub [@Toki-prog](https://github.com/Toki-prog)
