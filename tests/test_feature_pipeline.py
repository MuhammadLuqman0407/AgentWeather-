"""Unit tests for fusion, Hopsworks preparation, and pipeline target splitting."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.features import build_features_and_targets
from pipelines.merge import fuse_and_align_sources
from src.feature_store.hopsworks_client import prepare_for_hopsworks
from src.preprocessing import (
    extract_openweather_air_pollution,
    pm25_to_us_aqi,
)


class FeaturePipelineTests(unittest.TestCase):
    """Verify multi-source fusion, imputation, 24h split, and Hopsworks serialization."""

    def test_pm25_to_us_aqi(self):
        self.assertEqual(pm25_to_us_aqi(0.0), 0)
        self.assertEqual(pm25_to_us_aqi(9.0), 50)
        self.assertGreaterEqual(pm25_to_us_aqi(40.0), 101)
        self.assertIsNone(pm25_to_us_aqi(None))

    def test_extract_openweather_air_pollution(self):
        raw = {
            "coord": {"lon": 73.0479, "lat": 33.6844},
            "list": [
                {
                    "dt": 1797150000,
                    "main": {"aqi": 4},
                    "components": {
                        "pm2_5": 40.0,
                        "pm10": 65.0,
                        "no2": 12.0,
                        "so2": 3.0,
                        "co": 400.0,
                        "o3": 35.0,
                    },
                }
            ],
        }
        df = extract_openweather_air_pollution(raw)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "pm25"], 40.0)
        self.assertGreaterEqual(df.loc[0, "aqi"], 101)

    def test_fusion_priority_and_average_keep_separate_columns(self):
        ts = pd.to_datetime(["2026-12-13T10:15:00Z", "2026-12-13T11:05:00Z"])
        weather_df = pd.DataFrame(
            {
                "city": ["Islamabad", "Islamabad"],
                "timestamp": ts,
                "temperature_c": [18.0, 19.0],
                "humidity": [50.0, 48.0],
            }
        )
        aqicn_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-12-13T09:50:00Z"]),
                "aqi": [110.0],
                "pm25": [110.0],
                "pm10": [44.0],
            }
        )
        ow_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-12-13T10:00:00Z", "2026-12-13T11:00:00Z"]),
                "aqi": [90.0, 96.0],
                "pm25": [30.0, 33.0],
                "pm10": [50.0, 52.0],
            }
        )

        priority = fuse_and_align_sources(
            weather_df, aqicn_df=aqicn_df, ow_pollution_df=ow_df, strategy="priority_with_separate_columns"
        )
        self.assertIn("aqi_aqicn", priority.columns)
        self.assertIn("aqi_openweather", priority.columns)
        self.assertEqual(priority.loc[0, "aqi"], 110.0)
        self.assertEqual(priority.loc[0, "aqi_source"], "aqicn")
        self.assertEqual(priority.loc[1, "aqi"], 110.0)  # within 2h tolerance

        averaged = fuse_and_align_sources(
            weather_df, aqicn_df=aqicn_df, ow_pollution_df=ow_df, strategy="average"
        )
        self.assertAlmostEqual(averaged.loc[0, "aqi"], 100.0)
        self.assertEqual(averaged.loc[0, "aqi_source"], "aqicn+openweather_avg")

    def test_build_features_and_newest_24h_forecast_split(self):
        timestamps = pd.date_range("2026-12-01 00:00:00", periods=48, freq="h", tz="UTC")
        df = pd.DataFrame(
            {
                "city": ["Islamabad"] * 48,
                "timestamp": timestamps,
                "temperature_c": [20.0 + i * 0.1 for i in range(48)],
                "humidity": [60.0] * 48,
                "pressure": [1012.0] * 48,
                "wind_speed": [2.5] * 48,
                "wind_direction": [180.0] * 48,
                "clouds": [20.0] * 48,
                "precipitation_mm": [0.0] * 48,
                "uv_index": [1.0] * 48,
                "aqi": [100.0 + i for i in range(48)],
            }
        )
        df.loc[5, "temperature_c"] = np.nan

        bundle = build_features_and_targets(df, align_hourly_grid=True, horizon_hours=24)
        self.assertEqual(len(bundle["all_features_df"]), 48)
        self.assertEqual(len(bundle["training_df"]), 24)
        self.assertEqual(len(bundle["forecast_df"]), 24)
        self.assertTrue(bundle["training_df"]["temperature_c_target_24h"].notna().all())
        self.assertTrue(bundle["forecast_df"]["temperature_c_target_24h"].isna().all())
        self.assertIn("wind_dir_sin", bundle["all_features_df"].columns)

    def test_prepare_for_hopsworks(self):
        df = pd.DataFrame(
            {
                "city": ["Islamabad"],
                "timestamp": pd.to_datetime(["2026-12-13T12:00:00Z"]),
                "local_time": pd.to_datetime(["2026-12-13T17:00:00+05:00"]),
                "temperature_c": [18.5],
                "aqi_openweather": [112],
                "hour": [17],
            }
        )
        prepared = prepare_for_hopsworks(df)
        self.assertIn("timestamp_epoch", prepared.columns)
        self.assertEqual(prepared.loc[0, "city"], "Islamabad")
        self.assertIsInstance(prepared.loc[0, "local_time"], str)
        self.assertEqual(prepared["hour"].dtype, "int64")
        self.assertEqual(prepared["aqi_openweather"].dtype, "float64")


if __name__ == "__main__":
    unittest.main()

