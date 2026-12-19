from pathlib import Path
import numpy as np
import pandas as pd
import mlflow
import umap
import hdbscan
import plotly.express as px
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

FEATURE_COLS = [
    "total_events_log",
    "avg_duration_min",
    "median_duration_min",
    "p90_duration_min",
    "avg_creation_latency_sec",
    "pct_priority_1",
    "pct_fast_dispatch",
    "pct_fast_arrival",
    "pct_hospital_transfer",
    "pct_event_not_found",
    "pct_night_event",
    "annual_volatility_cv",
]


def load_and_prepare_features(gold_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(gold_path).copy()
    df["total_events_log"] = np.log1p(df["total_events"])

    X_df = df[FEATURE_COLS].copy()
    for col in X_df.columns:
        if X_df[col].isna().any():
            X_df[col] = X_df[col].fillna(X_df[col].median())

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_df)
    return df, X_scaled


def compute_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    mask = labels != -1
    unique_clusters = np.unique(labels[mask])
    if len(unique_clusters) < 2 or mask.sum() < 3:
        return {
            "silhouette_score": -1.0,
            "davies_bouldin_score": -1.0,
            "calinski_harabasz_score": -1.0,
            "n_clusters": int(len(unique_clusters)),
            "noise_ratio": float(np.mean(labels == -1)),
        }

    return {
        "silhouette_score": float(silhouette_score(X[mask], labels[mask])),
        "davies_bouldin_score": float(davies_bouldin_score(X[mask], labels[mask])),
        "calinski_harabasz_score": float(calinski_harabasz_score(X[mask], labels[mask])),
        "n_clusters": int(len(unique_clusters)),
        "noise_ratio": float(np.mean(labels == -1)),
    }


def save_umap_plot(
    df: pd.DataFrame,
    embedding: np.ndarray,
    labels: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    plot_df = df[["zone", "psap", "total_events", "dominant_event_type"]].copy()
    plot_df["umap_1"] = embedding[:, 0]
    plot_df["umap_2"] = embedding[:, 1]
    plot_df["cluster"] = labels.astype(str)

    fig = px.scatter(
        plot_df,
        x="umap_1",
        y="umap_2",
        color="cluster",
        size="total_events",
        hover_data=["zone", "psap", "total_events", "dominant_event_type"],
        title=title,
        template="plotly_dark",
    )
    fig.write_html(str(output_path))


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    gold_path = base_dir / "data" / "gold" / "zone_features.parquet"
    figures_dir = base_dir / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df, X_scaled = load_and_prepare_features(gold_path)

    n_neighbors = min(15, max(2, len(df) - 1))
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(X_scaled)

    mlflow.set_experiment("DAEH-Prehospital-Zone-Clustering")

    best_score = -1.0
    best_labels = None
    best_name = ""

    # 1. K-Means experiments
    for k in range(2, min(7, len(df))):
        with mlflow.start_run(run_name=f"kmeans_k{k}"):
            model = KMeans(n_clusters=k, random_state=42, n_init=20)
            labels = model.fit_predict(X_scaled)
            metrics = compute_metrics(X_scaled, labels)

            mlflow.log_params({"algorithm": "KMeans", "k": k, "scaler": "RobustScaler"})
            mlflow.log_metrics(metrics)

            plot_path = figures_dir / f"umap_kmeans_k{k}.html"
            save_umap_plot(df, embedding, labels, f"DAEH Zones - KMeans (k={k})", plot_path)
            mlflow.log_artifact(str(plot_path))

            print(
                f"[KMeans k={k}] silhouette={metrics['silhouette_score']:.3f} | "
                f"DB={metrics['davies_bouldin_score']:.3f} | clusters={metrics['n_clusters']}"
            )

            if metrics["silhouette_score"] > best_score:
                best_score = metrics["silhouette_score"]
                best_labels = labels
                best_name = f"kmeans_k{k}"

    # 2. HDBSCAN experiments
    for min_size in [5, 8, 10]:
        if min_size >= len(df):
            continue
        with mlflow.start_run(run_name=f"hdbscan_min{min_size}"):
            model = hdbscan.HDBSCAN(min_cluster_size=min_size)
            labels = model.fit_predict(X_scaled)
            metrics = compute_metrics(X_scaled, labels)

            mlflow.log_params({
                "algorithm": "HDBSCAN",
                "min_cluster_size": min_size,
                "scaler": "RobustScaler",
            })
            mlflow.log_metrics(metrics)

            plot_path = figures_dir / f"umap_hdbscan_min{min_size}.html"
            save_umap_plot(
                df, embedding, labels, f"DAEH Zones - HDBSCAN (min_size={min_size})", plot_path
            )
            mlflow.log_artifact(str(plot_path))

            print(
                f"[HDBSCAN min={min_size}] silhouette={metrics['silhouette_score']:.3f} | "
                f"clusters={metrics['n_clusters']} | noise={metrics['noise_ratio']:.1%}"
            )

    df["cluster"] = best_labels
    df["umap_1"] = embedding[:, 0]
    df["umap_2"] = embedding[:, 1]
    out_path = base_dir / "data" / "gold" / "zone_clusters.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nBest run: {best_name} (silhouette={best_score:.3f})")
    print(f"Clustered dataset saved to: {out_path}")


if __name__ == "__main__":
    main()