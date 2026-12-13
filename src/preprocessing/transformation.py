"""Transform timestamps to UTC and Islamabad local time and sort chronologically."""

import pandas as pd


def _to_utc_timestamp(series):
    """Convert Unix epoch seconds or datetime-like strings into timezone-aware UTC timestamps."""

    if pd.api.types.is_datetime64_any_dtype(series):
        if series.dt.tz is None:
            return series.dt.tz_localize("UTC")
        return series.dt.tz_convert("UTC")

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="s", utc=True)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return pd.to_datetime(numeric, unit="s", utc=True)

    return pd.to_datetime(series, utc=True)


def transform_weather_data(df):
    """Normalize timestamps to UTC, sort chronologically, and reset the index."""

    df = df.copy()
    df["timestamp"] = _to_utc_timestamp(df["timestamp"])

    sort_cols = [col for col in ("city", "timestamp") if col in df.columns]
    df = df.sort_values(sort_cols or ["timestamp"])
    df = df.reset_index(drop=True)
    return df


def convert_to_islamabad_time(df):
    """Add an Asia/Karachi local_time column derived from UTC timestamp."""

    df = df.copy()
    timestamps = _to_utc_timestamp(df["timestamp"])
    df["local_time"] = timestamps.dt.tz_convert("Asia/Karachi")
    return df