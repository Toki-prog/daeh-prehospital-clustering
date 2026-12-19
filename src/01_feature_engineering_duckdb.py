"""Step 1: zone-level feature engineering with DuckDB.

Reads the raw DAEH CSV files from data/raw/ and writes the gold feature table
to data/gold/zone_features.parquet by executing sql/feature_engineering.sql.
"""
import os
from pathlib import Path

import duckdb


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    raw_dir = base_dir / "data" / "raw"
    gold_dir = base_dir / "data" / "gold"
    sql_path = base_dir / "sql" / "feature_engineering.sql"

    if not list(raw_dir.glob("*.csv")):
        raise FileNotFoundError(f"No CSV files found in {raw_dir}. See 'Data Availability' in the README.")
    gold_dir.mkdir(parents=True, exist_ok=True)

    # The SQL uses paths relative to the repository root.
    os.chdir(base_dir)
    con = duckdb.connect()
    con.execute(sql_path.read_text(encoding="utf-8"))

    n_zones, n_events = con.execute(
        "SELECT COUNT(*), SUM(total_events) FROM read_parquet('data/gold/zone_features.parquet')"
    ).fetchone()
    print(f"Gold layer saved to: {gold_dir / 'zone_features.parquet'}")
    print(f"Zones exported: {n_zones:,} | Events covered: {int(n_events):,}")


if __name__ == "__main__":
    main()
