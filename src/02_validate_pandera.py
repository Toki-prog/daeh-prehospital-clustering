from pathlib import Path
import pandas as pd
import pandera as pa
from pandera import Column, Check


def validate_gold_table() -> pd.DataFrame:
    base_dir = Path(__file__).resolve().parent.parent
    gold_path = base_dir / "data" / "gold" / "zone_features.parquet"

    df = pd.read_parquet(gold_path)

    schema = pa.DataFrameSchema({
        "zone": Column(str, nullable=False, unique=True),
        "total_events": Column(int, Check.ge(50), nullable=False),
        "avg_duration_min": Column(float, Check.in_range(0, 600), nullable=True),
        "median_duration_min": Column(float, Check.in_range(0, 600), nullable=True),
        "p90_duration_min": Column(float, Check.in_range(0, 1440), nullable=True),
        "pct_priority_1": Column(float, Check.in_range(0, 1), nullable=False),
        "pct_fast_dispatch": Column(float, Check.in_range(0, 1), nullable=False),
        "pct_fast_arrival": Column(float, Check.in_range(0, 1), nullable=False),
        "pct_hospital_transfer": Column(float, Check.in_range(0, 1), nullable=False),
        "pct_event_not_found": Column(float, Check.in_range(0, 1), nullable=False),
        "pct_night_event": Column(float, Check.in_range(0, 1), nullable=False),
        "annual_volatility_cv": Column(float, Check.ge(0), nullable=False),
    })

    validated_df = schema.validate(df, lazy=True)
    print(f"Pandera validation PASSED: {len(validated_df)} zones ready for clustering.")
    return validated_df


if __name__ == "__main__":
    validate_gold_table()