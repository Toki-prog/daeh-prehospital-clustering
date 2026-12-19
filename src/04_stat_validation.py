from pathlib import Path
import pandas as pd
from scipy.stats import kruskal

NUMERIC_METRICS = [
    "total_events",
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


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    clusters_path = base_dir / "data" / "gold" / "zone_clusters.parquet"
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clusters_path)
    df_valid = df[df["cluster"] != -1].copy()

    results = []
    for col in NUMERIC_METRICS:
        groups = [
            group[col].dropna().values
            for _, group in df_valid.groupby("cluster")
            if group[col].notna().sum() > 0
        ]
        if len(groups) >= 2:
            stat, p_val = kruskal(*groups)
            results.append({
                "feature": col,
                "kruskal_stat": round(float(stat), 4),
                "p_value": float(p_val),
                "significant_alpha_0_05": bool(p_val < 0.05),
            })

    if not results:
        raise ValueError("At least two valid clusters are required to run Kruskal-Wallis.")

    stats_df = pd.DataFrame(results).sort_values("p_value")
    stats_out = reports_dir / "kruskal_wallis_validation.csv"
    stats_df.to_csv(stats_out, index=False)

    # Generate cluster profile summary
    profile_df = df_valid.groupby("cluster")[NUMERIC_METRICS].median().round(3)
    profile_df["n_zones"] = df_valid.groupby("cluster")["zone"].count()
    profile_out = reports_dir / "cluster_profiles.csv"
    profile_df.to_csv(profile_out)

    print("Kruskal-Wallis Validation Results:")
    print(stats_df.to_string(index=False))
    print(f"\nSaved stats to: {stats_out}")
    print(f"Saved cluster profiles to: {profile_out}")


if __name__ == "__main__":
    main()