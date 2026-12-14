"""Handle missing values conservatively with a documented imputation strategy."""

import pandas as pd

INTERPOLATE_COLUMNS = (
    "temperature_c",
    "humidity",
    "pressure",
    "wind_speed",
    "clouds",
    "uv_index",
)

IMPUTATION_STRATEGY_DOC = (
    "Reindex hourly UTC timestamps per city; linearly interpolate short gaps "
    "(<= 2 consecutive hours, limit_area='inside') for continuous weather variables "
    "(temperature_c, humidity, pressure, wind_speed, clouds, uv_index). "
    "Leave circular wind_direction, discrete precipitation_mm/rain_probability, "
    "pollutant/AQI readings (handled via cross-source priority fusion), and 24h "
    "forecast targets un-interpolated to prevent fabricated values or leakage."
)


def get_missing_value_report(df):
    """Return a Series with the count of missing values per column."""

    return df.isnull().sum()


def reindex_hourly_grid(df):
    """Ensure a continuous hourly UTC grid per city so interpolation limits mean hours."""

    if df.empty or "timestamp" not in df.columns:
        return df.copy()

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)

    if "city" not in work.columns:
        full_idx = pd.date_range(
            start=work["timestamp"].min(),
            end=work["timestamp"].max(),
            freq="h",
            tz="UTC",
        )
        return (
            work.drop_duplicates(subset=["timestamp"], keep="last")
            .set_index("timestamp")
            .reindex(full_idx)
            .rename_axis("timestamp")
            .reset_index()
        )

    frames = []
    for city_name, group in work.groupby("city", sort=False):
        full_idx = pd.date_range(
            start=group["timestamp"].min(),
            end=group["timestamp"].max(),
            freq="h",
            tz="UTC",
        )
        reindexed = (
            group.drop_duplicates(subset=["timestamp"], keep="last")
            .set_index("timestamp")
            .reindex(full_idx)
            .rename_axis("timestamp")
            .reset_index()
        )
        reindexed["city"] = city_name
        for static_col in ("city_id", "latitude", "longitude"):
            if static_col in group.columns:
                non_null = group[static_col].dropna()
                if not non_null.empty:
                    reindexed[static_col] = reindexed[static_col].fillna(non_null.iloc[0])
        frames.append(reindexed)

    return pd.concat(frames, ignore_index=True)


def handle_missing_values(df, align_hourly_grid=False):
    """Sort chronologically and linearly interpolate only short gaps (<= 2 rows) in core weather fields.

    Pollutants, AQI, precipitation, rain probability, wind direction, and target
    columns are intentionally left untouched so long or non-continuous gaps are
    never fabricated.
    """

    df = reindex_hourly_grid(df) if align_hourly_grid else df.copy()

    sort_cols = [col for col in ("city", "timestamp") if col in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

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
