"""Integrate UTC-aligned weather and air-quality observations via backward as-of join."""

import pandas as pd


def integrate_weather_aqi(weather_df, aqi_df, tolerance="2h"):
    """Match each weather observation with the latest AQI reading within tolerance.

    Preserves `aqi_observation_timestamp` and `aqi_age_minutes` so stale AQI
    observations can be detected and never silently treated as fresh.
    """

    weather_df = weather_df.copy()
    aqi_df = aqi_df.copy()

    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"], utc=True)
    aqi_df["timestamp"] = pd.to_datetime(aqi_df["timestamp"], utc=True)

    weather_df = weather_df.sort_values("timestamp")
    aqi_df = aqi_df.sort_values("timestamp")

    aqi_df["aqi_observation_timestamp"] = aqi_df["timestamp"]

    combined = pd.merge_asof(
        weather_df,
        aqi_df,
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta(tolerance),
        suffixes=("_weather", "_aqi"),
    )

    combined["aqi_age_minutes"] = (
        (combined["timestamp"] - combined["aqi_observation_timestamp"])
        .dt.total_seconds()
        .div(60.0)
    )

    return combined

