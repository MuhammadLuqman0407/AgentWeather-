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

    if "wind_direction" in df.columns:
        wind_rad = np.deg2rad(pd.to_numeric(df["wind_direction"], errors="coerce"))
        df["wind_dir_sin"] = np.sin(wind_rad)
        df["wind_dir_cos"] = np.cos(wind_rad)

    has_city = "city" in df.columns

    for metric in ("temperature_c", "humidity", "pressure", "wind_speed", "aqi"):
        if metric not in df.columns:
            continue
        short_name = "temperature" if metric == "temperature_c" else metric
        if has_city:
            df[f"{short_name}_change"] = df.groupby("city")[metric].diff()
            df[f"{short_name}_rolling_3h"] = (
                df.groupby("city")[metric]
                .rolling(window=3)
                .mean()
                .reset_index(level=0, drop=True)
            )
        else:
            df[f"{short_name}_change"] = df[metric].diff()
            df[f"{short_name}_rolling_3h"] = df[metric].rolling(window=3).mean()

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


def split_training_and_forecast_rows(df, horizon_hours=24):
    """Split processed DataFrame into labeled training rows and newest forecast-only rows.

    Rows within the newest `horizon_hours` (default 24h) lack future target
    observations and must only be used for forecasting, never model training.
    """

    target_cols = [
        f"{col}_target_{horizon_hours}h"
        for col in TARGET_COLUMNS
        if f"{col}_target_{horizon_hours}h" in df.columns
    ]
    if df.empty or not target_cols:
        return df.iloc[0:0].copy(), df.copy()

    if "timestamp" in df.columns:
        timestamps = pd.to_datetime(df["timestamp"], utc=True)
        cutoff = timestamps.max() - pd.Timedelta(hours=horizon_hours)
        is_newest_window = timestamps > cutoff
        has_any_target = df[target_cols].notna().any(axis=1)
        training_df = df[(~is_newest_window) & has_any_target].copy().reset_index(drop=True)
        forecast_df = df[is_newest_window].copy().reset_index(drop=True)
        return training_df, forecast_df

    has_any_target = df[target_cols].notna().any(axis=1)
    training_df = df[has_any_target].copy().reset_index(drop=True)
    forecast_df = df[~has_any_target].copy().reset_index(drop=True)
    return training_df, forecast_df
