"""Engineer temporal, cyclic, lag/rolling features and 24-hour forecast targets."""

import numpy as np
import pandas as pd

TARGET_COLUMNS = (
    "temperature_c",
    "humidity",
    "aqi",
    "precipitation_mm",
    "uv_index",
    "wind_speed",
    "rain_probability",
)


def create_features(df):
    """Create Islamabad local time, cyclic, difference, and 3-hour rolling features."""

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    sort_cols = [col for col in ("city", "timestamp") if col in df.columns]
    df = df.sort_values(sort_cols or ["timestamp"]).reset_index(drop=True)

    local_time = df["timestamp"].dt.tz_convert("Asia/Karachi")
    df["hour"] = local_time.dt.hour
    df["day"] = local_time.dt.day
    df["month"] = local_time.dt.month
    df["day_of_week"] = local_time.dt.dayofweek
    df["is_weekend"] = (local_time.dt.dayofweek >= 5).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    has_city = "city" in df.columns

    if "temperature_c" in df.columns:
        if has_city:
            df["temperature_change"] = df.groupby("city")["temperature_c"].diff()
            df["temperature_rolling_3h"] = (
                df.groupby("city")["temperature_c"]
                .rolling(window=3)
                .mean()
                .reset_index(level=0, drop=True)
            )
        else:
            df["temperature_change"] = df["temperature_c"].diff()
            df["temperature_rolling_3h"] = df["temperature_c"].rolling(window=3).mean()

    if "aqi" in df.columns:
        if has_city:
            df["aqi_change"] = df.groupby("city")["aqi"].diff()
            df["aqi_rolling_3h"] = (
                df.groupby("city")["aqi"]
                .rolling(window=3)
                .mean()
                .reset_index(level=0, drop=True)
            )
        else:
            df["aqi_change"] = df["aqi"].diff()
            df["aqi_rolling_3h"] = df["aqi"].rolling(window=3).mean()

    return df


def create_targets(df, horizon_hours=24):
    """Create 24-hour ahead forecast target columns assuming hourly observations."""

    df = df.copy()
    has_city = "city" in df.columns

    for col in TARGET_COLUMNS:
        if col in df.columns:
            target_name = f"{col}_target_{horizon_hours}h"
            if has_city:
                df[target_name] = df.groupby("city")[col].shift(-horizon_hours)
            else:
                df[target_name] = df[col].shift(-horizon_hours)

    return df

