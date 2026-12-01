"""
For1Sight V3 - build the pre-race training table.

Input : for1sight_warehouse/prediction_training_v2_8_prerace.parquet  (validated V2.8 race results, reused)
Output: for1sight_warehouse/prediction_training_v3_prerace.parquet

Run from the project folder:
    python build_prediction_training_v3.py
"""
from pathlib import Path

import pandas as pd

from for1sight_v3 import BASE_COLUMNS, V3_FEATURES, TARGET, VERSION, build_v3_features, leakage_check

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "for1sight_warehouse" / "prediction_training_v2_8_prerace.parquet"
OUTPUT = ROOT / "for1sight_warehouse" / "prediction_training_v3_prerace.parquet"


def main() -> pd.DataFrame:
    print("=" * 64, f"\nFOR1SIGHT {VERSION} - PRE-RACE FEATURE TABLE\n" + "=" * 64)
    src = pd.read_parquet(SOURCE)
    missing = [c for c in BASE_COLUMNS if c not in src.columns]
    if missing:
        raise ValueError(f"Source table is missing columns: {missing}")
    src = src[src["model_training_eligible"].astype(bool)] if "model_training_eligible" in src.columns else src
    if src.duplicated(["event_id", "driver_code_norm"]).any():
        raise ValueError("Duplicate driver-race rows in the source table.")

    table = build_v3_features(src[BASE_COLUMNS])
    checked = leakage_check(table)
    table["dataset_version"] = VERSION
    keep = ["dataset_version", *BASE_COLUMNS, "race_seq", *[f for f in V3_FEATURES if f not in BASE_COLUMNS]]
    table = table[keep]

    print(f"Rows: {len(table)} | races: {table['event_id'].nunique()} | seasons: {sorted(table['year'].unique().tolist())}")
    print(table.groupby("year").agg(races=("event_id", "nunique"), rows=(TARGET, "size")).to_string())
    print("\nMissing share per feature and season:")
    print(table.groupby("year")[V3_FEATURES].apply(lambda x: x.isna().mean().round(2)).T.to_string())
    print(f"\nLeakage check: {checked} random rows recomputed from earlier races only - all match.")

    if __name__ == "__main__":
        table.to_parquet(OUTPUT, index=False, engine="pyarrow")
        print(f"\nSaved: {OUTPUT}")
    return table


if __name__ == "__main__":
    main()
