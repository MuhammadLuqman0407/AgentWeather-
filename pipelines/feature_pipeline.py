"""Hourly feature pipeline: fetch live data, fuse, engineer features, and store in Hopsworks."""

import argparse
from pathlib import Path

import pandas as pd

from pipelines.features import build_features_and_targets
from pipelines.fetch_api import fetch_current_observations
from pipelines.merge import fuse_and_align_sources
from src.feature_store.hopsworks_client import push_features, push_raw_observations

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
HISTORY_PARQUET = PROCESSED_DIR / "islamabad_hourly_history.parquet"
RAW_HISTORY_PARQUET = PROCESSED_DIR / "islamabad_raw_history.parquet"


def _merge_with_history(new_df, history_path):
    """Append new hourly rows to existing history, keeping latest record per (city, timestamp)."""

    new_work = new_df.copy()
    new_work["timestamp"] = pd.to_datetime(new_work["timestamp"], utc=True)

    if history_path.exists():
        existing = pd.read_parquet(history_path)
        existing["timestamp"] = pd.to_datetime(existing["timestamp"], utc=True)
        # Drop columns that are completely NA in one frame only when concatenating cleanly.
        frames = [df for df in (existing, new_work) if not df.empty]
        combined = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0].copy()
    else:
        combined = new_work

    dedup_cols = [col for col in ("city", "timestamp") if col in combined.columns]
    combined = combined.sort_values(dedup_cols or ["timestamp"])
    combined = combined.drop_duplicates(subset=dedup_cols or ["timestamp"], keep="last")
    return combined.reset_index(drop=True)


def persist_local_datasets(raw_df, feature_bundle):
    """Save raw history, full hourly features, labeled training rows, and newest 24h forecast inputs."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_df.to_parquet(RAW_HISTORY_PARQUET, index=False)

    all_df = feature_bundle["all_features_df"]
    training_df = feature_bundle["training_df"]
    forecast_df = feature_bundle["forecast_df"]

    all_df.to_parquet(HISTORY_PARQUET, index=False)
    training_df.to_parquet(PROCESSED_DIR / "islamabad_training_features.parquet", index=False)
    training_df.to_csv(PROCESSED_DIR / "islamabad_training_features.csv", index=False, encoding="utf-8")
    forecast_df.to_parquet(PROCESSED_DIR / "islamabad_forecast_inputs.parquet", index=False)
    forecast_df.to_csv(PROCESSED_DIR / "islamabad_forecast_inputs.csv", index=False, encoding="utf-8")


def run_hourly_feature_pipeline(push_to_hopsworks=True, save_raw_snapshot=True):
    """Execute one hourly run of the AgentWeather feature pipeline."""

    print("1. Fetching live weather (OpenWeather + UV) and pollutant data (AQICN + OpenWeather)...")
    obs = fetch_current_observations(save_raw=save_raw_snapshot)

    print("2. Fusing and time-aligning sources to hourly UTC...")
    fused_current = fuse_and_align_sources(
        weather_df=obs["weather_df"],
        aqicn_df=obs["aqicn_df"],
        ow_pollution_df=obs["ow_pollution_df"],
    )

    print("3. Merging with hourly history for rolling features and 24h targets...")
    raw_history = _merge_with_history(fused_current, RAW_HISTORY_PARQUET)

    print("4. Imputing short gaps, computing time/derived features, and splitting targets...")
    feature_bundle = build_features_and_targets(raw_history, align_hourly_grid=True)

    print("5. Persisting local staged datasets...")
    persist_local_datasets(raw_history, feature_bundle)

    hopsworks_results = {}
    if push_to_hopsworks:
        print("6. Pushing raw observations and engineered features to Hopsworks Feature Store...")
        # Push the updated recent window (last 30 hours covers new row + 24h-ago target update).
        recent_raw = raw_history.tail(30).copy()
        recent_features = feature_bundle["all_features_df"].tail(30).copy()
        hopsworks_results["raw"] = push_raw_observations(recent_raw)
        hopsworks_results["features"] = push_features(recent_features)

    summary = {
        "total_hourly_rows": len(feature_bundle["all_features_df"]),
        "training_rows": len(feature_bundle["training_df"]),
        "forecast_only_rows": len(feature_bundle["forecast_df"]),
        "latest_timestamp": str(feature_bundle["all_features_df"]["timestamp"].max()),
        "hopsworks": hopsworks_results,
    }
    print("Hourly feature pipeline completed:", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hourly AgentWeather feature pipeline.")
    parser.add_argument(
        "--skip-hopsworks",
        action="store_true",
        help="Run pipeline locally without pushing to Hopsworks Feature Store.",
    )
    args = parser.parse_args()
    run_hourly_feature_pipeline(push_to_hopsworks=not args.skip_hopsworks)