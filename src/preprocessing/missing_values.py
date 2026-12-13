"""Handle missing values conservatively in weather time-series DataFrames."""

import pandas as pd

INTERPOLATE_COLUMNS = (
    "temperature_c",
    "humidity",
    "pressure",
    "wind_speed",
)


def get_missing_value_report(df):
    """Return a Series with the count of missing values per column."""

    return df.isnull().sum()


def handle_missing_values(df):
    """Sort chronologically and linearly interpolate only short gaps (<= 2 rows) in core weather fields.

    Pollutants, AQI, UV index, precipitation, rain probability, and target columns
    are intentionally left untouched so long or non-continuous gaps are never fabricated.
    """

    df = df.copy()

    sort_cols = [col for col in ("city", "timestamp") if col in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    for col in INTERPOLATE_COLUMNS:
        if col not in df.columns:
            continue
        if "city" in df.columns:
            df[col] = df.groupby("city", group_keys=False)[col].apply(
                lambda series: series.interpolate(
                    method="linear", limit=2, limit_area="inside"
                )
            )
        else:
            df[col] = df[col].interpolate(
                method="linear", limit=2, limit_area="inside"
            )

    return df

