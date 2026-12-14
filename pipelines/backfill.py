"""Historical backfill pipeline using the shared fusion and feature pipeline."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pipelines.feature_pipeline import persist_local_datasets
from pipelines.features import build_features_and_targets
from pipelines.merge import fuse_and_align_sources
from src.feature_store.hopsworks_client import push_features, push_raw_observations
from src.ingestion.historical_weather import fetch_historical_weather
from src.ingestion.openweather import get_historical_air_pollution, load_city_config
from src.preprocessing.extraction import extract_openweather_air_pollution

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"


def run_backfill(
    days=14,
    start_date=None,
    end_date=None,
    push_to_hopsworks=True,
):
    """Backfill historical hourly weather + pollutants, compute 24h targets, and push to Hopsworks."""

    config = load_city_config()
    city_name = config["city"]["name"]

    if end_date is None:
        end_dt = datetime.now(timezone.utc).date() - timedelta(days=1)
        end_date = end_dt.isoformat()
    if start_date is None:
        start_dt = datetime.fromisoformat(end_date).date() - timedelta(days=days - 1)
        start_date = start_dt.isoformat()

    print(f"1. Fetching historical weather & UV for {city_name} ({start_date} to {end_date})...")
    weather_hist_df = fetch_historical_weather(start_date=start_date, end_date=end_date)

    start_ts = int(
        datetime.fromisoformat(f"{start_date}T00:00:00+00:00").timestamp()
    )
    end_ts = int(
        datetime.fromisoformat(f"{end_date}T23:59:59+00:00").timestamp()
    )

    print("2. Fetching historical hourly pollutants from OpenWeather Air Pollution History...")
    ow_hist_raw = get_historical_air_pollution(start_ts=start_ts, end_ts=end_ts)
    ow_hist_df = extract_openweather_air_pollution(ow_hist_raw, city_name=city_name)

    print("3. Fusing historical weather and pollutant observations via shared merge pipeline...")
    fused_hist_df = fuse_and_align_sources(
        weather_df=weather_hist_df,
        aqicn_df=None,
        ow_pollution_df=ow_hist_df,
    )

    HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)
    fused_hist_df.to_parquet(HISTORICAL_DIR / "islamabad_backfill_raw.parquet", index=False)

    print("4. Running shared imputation, feature engineering, and 24h target split...")
    feature_bundle = build_features_and_targets(fused_hist_df, align_hourly_grid=True)

    print("5. Saving historical training data and newest 24h forecast-only inputs...")
    persist_local_datasets(fused_hist_df, feature_bundle)

    hopsworks_results = {}
    if push_to_hopsworks:
        print("6. Storing historical raw observations and engineered features in Hopsworks...")
        hopsworks_results["raw"] = push_raw_observations(fused_hist_df)
        hopsworks_results["features"] = push_features(feature_bundle["all_features_df"])

    summary = {
        "start_date": start_date,
        "end_date": end_date,
        "raw_rows": len(fused_hist_df),
        "all_feature_rows": len(feature_bundle["all_features_df"]),
        "training_rows_with_targets": len(feature_bundle["training_df"]),
        "newest_forecast_only_rows": len(feature_bundle["forecast_df"]),
        "hopsworks": hopsworks_results,
    }
    print("Historical backfill completed:", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill historical AgentWeather features.")
    parser.add_argument("--days", type=int, default=14, help="Number of past days to backfill.")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD).")
    parser.add_argument(
        "--skip-hopsworks",
        action="store_true",
        help="Run backfill locally without pushing to Hopsworks Feature Store.",
    )
    args = parser.parse_args()
    run_backfill(
        days=args.days,
        start_date=args.start_date,
        end_date=args.end_date,
        push_to_hopsworks=not args.skip_hopsworks,
    )

