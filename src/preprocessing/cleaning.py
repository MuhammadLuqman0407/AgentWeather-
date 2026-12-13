"""Clean weather DataFrames by deduplicating, coercing types, and validating bounds."""

import pandas as pd

NUMERIC_COLUMNS = (
    "temperature_c",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_direction",
    "clouds",
    "precipitation_mm",
    "rain_probability",
    "uv_index",
)

# Broad physical sanity bounds (not weather hazard thresholds).
BOUNDED_LIMITS = {
    "temperature_c": (-90, 65),
    "humidity": (0, 100),
    "wind_direction": (0, 360),
    "clouds": (0, 100),
    "rain_probability": (0, 100),
    "uv_index": (0, 25),
}


def clean_weather_data(df):
    """Remove duplicate records, coerce numeric types, and replace invalid values with NaN."""

    df = df.copy()

    dedup_subset = [col for col in ("city", "timestamp") if col in df.columns]
    if dedup_subset:
        df = df.drop_duplicates(subset=dedup_subset)

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col, (low, high) in BOUNDED_LIMITS.items():
        if col in df.columns:
            df.loc[~df[col].between(low, high), col] = float("nan")

    if "pressure" in df.columns:
        df.loc[df["pressure"] <= 0, "pressure"] = float("nan")

    for non_negative_col in ("wind_speed", "precipitation_mm"):
        if non_negative_col in df.columns:
            df.loc[df[non_negative_col] < 0, non_negative_col] = float("nan")

    return df

