"""Unit tests for src.preprocessing modules."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    clean_weather_data,
    convert_to_islamabad_time,
    create_features,
    create_targets,
    extract_aqi,
    extract_weather,
    handle_missing_values,
    integrate_weather_aqi,
    preprocess_weather,
    transform_weather_data,
)


class PreprocessingTests(unittest.TestCase):
    """Verify every step of the AgentWeather preprocessing pipeline."""

    def test_extract_weather(self):
        raw = {
            "name": "Islamabad",
            "id": 1176615,
            "coord": {"lon": 73.0479, "lat": 33.6844},
            "main": {"temp": 22.5, "humidity": 55, "pressure": 1012},
            "wind": {"speed": 3.2, "deg": 180},
            "clouds": {"all": 20},
            "dt": 1797150000,
        }
        df = extract_weather(raw)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "city"], "Islamabad")
        self.assertEqual(df.loc[0, "temperature_c"], 22.5)
        self.assertEqual(df.loc[0, "source"], "openweather")

    def test_extract_aqi(self):
        raw = {
            "idx": -541420,
            "aqi": 112,
            "dominentpol": "pm25",
            "city": {"name": "E11/4 Sector Islamabad", "geo": [33.6985, 72.9831]},
            "iaqi": {"pm25": {"v": 112}, "pm10": {"v": 44}},
            "time": {"iso": "2026-12-13T12:40:58Z"},
        }
        df = extract_aqi(raw)
        self.assertEqual(df.loc[0, "aqi"], 112)
        self.assertEqual(df.loc[0, "pm25"], 112)
        self.assertEqual(df.loc[0, "source"], "aqicn")

    def test_clean_weather_data_dedup_and_bounds(self):
        df = pd.DataFrame(
            {
                "city": ["Islamabad", "Islamabad", "Islamabad"],
                "timestamp": [100, 100, 200],
                "temperature_c": [25.0, 25.0, 500.0],
                "humidity": [60, 60, 150],
                "pressure": [1012, 1012, -5],
                "wind_speed": [2.0, 2.0, -1.0],
                "wind_direction": [180, 180, 400],
                "clouds": [20, 20, 120],
            }
        )
        cleaned = clean_weather_data(df)
        self.assertEqual(len(cleaned), 2)
        invalid_row = cleaned.iloc[1]
        for col in (
            "temperature_c",
            "humidity",
            "pressure",
            "wind_speed",
            "wind_direction",
            "clouds",
        ):
            self.assertTrue(pd.isna(invalid_row[col]))

    def test_handle_missing_values_limit_2_only(self):
        timestamps = pd.date_range("2026-12-01", periods=7, freq="h", tz="UTC")
        df = pd.DataFrame(
            {
                "city": ["Islamabad"] * 7,
                "timestamp": timestamps,
                "temperature_c": [20.0, np.nan, 22.0, np.nan, np.nan, np.nan, 26.0],
                "aqi": [80.0, np.nan, 90.0, 95.0, 100.0, 105.0, 110.0],
            }
        )
        filled = handle_missing_values(df)
        self.assertAlmostEqual(filled.loc[1, "temperature_c"], 21.0)
        # 3-row gap exceeds limit=2, so row 5 remains NaN
        self.assertTrue(pd.isna(filled.loc[5, "temperature_c"]))
        # AQI is never auto-interpolated
        self.assertTrue(pd.isna(filled.loc[1, "aqi"]))

    def test_transform_and_local_time(self):
        df = pd.DataFrame({"timestamp": [1797150000, 1797146400], "temperature_c": [21, 20]})
        transformed = transform_weather_data(df)
        transformed = convert_to_islamabad_time(transformed)
        self.assertTrue(transformed["timestamp"].is_monotonic_increasing)
        self.assertEqual(str(transformed["local_time"].dt.tz), "Asia/Karachi")

    def test_integrate_weather_aqi_with_age(self):
        weather_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2026-12-13T10:00:00Z", "2026-12-13T15:00:00Z"]
                ),
                "temperature_c": [18.0, 20.0],
            }
        )
        aqi_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-12-13T09:30:00Z"]),
                "aqi": [112],
                "pm25": [112],
            }
        )
        combined = integrate_weather_aqi(weather_df, aqi_df, tolerance="2h")
        self.assertEqual(combined.loc[0, "aqi"], 112)
        self.assertAlmostEqual(combined.loc[0, "aqi_age_minutes"], 30.0)
        # 5.5 hours later exceeds 2h tolerance
        self.assertTrue(pd.isna(combined.loc[1, "aqi"]))

    def test_features_and_targets_shift_24h(self):
        timestamps = (
            pd.date_range("2026-12-01 00:00:00", periods=30, freq="h", tz="UTC")
            .astype("int64")
            // 10**9
        )
        df = pd.DataFrame(
            {
                "city": ["Islamabad"] * 30,
                "timestamp": timestamps,
                "temperature_c": [20.0 + i for i in range(30)],
                "humidity": [60] * 30,
                "pressure": [1012] * 30,
                "wind_speed": [3.5] * 30,
                "wind_direction": [180] * 30,
                "clouds": [25] * 30,
            }
        )
        processed = preprocess_weather(df, verbose=False)
        self.assertIn("hour_sin", processed.columns)
        self.assertIn("hour_cos", processed.columns)
        self.assertIn("temperature_rolling_3h", processed.columns)
        self.assertIn("temperature_c_target_24h", processed.columns)
        # Hour 0 target should equal hour 24 temperature (20 + 24 = 44.0)
        self.assertAlmostEqual(processed.loc[0, "temperature_c_target_24h"], 44.0)
        # Last 24 rows should have NaN 24h target
        self.assertEqual(processed["temperature_c_target_24h"].notna().sum(), 6)


if __name__ == "__main__":
    unittest.main()

