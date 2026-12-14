"""Integrate and fuse UTC-aligned weather and pollutant observations."""

import numpy as np
import pandas as pd

from src.preprocessing.transformation import _to_utc_timestamp


def integrate_weather_aqi(weather_df, aqi_df, tolerance="2h"):
    """Match each weather observation with the latest AQI reading within tolerance.

    Preserves `aqi_observation_timestamp` and `aqi_age_minutes` so stale AQI
    observations can be detected and never silently treated as fresh.
    """

    weather_df = weather_df.copy()
    aqi_df = aqi_df.copy()

    weather_df["timestamp"] = _to_utc_timestamp(weather_df["timestamp"])
    aqi_df["timestamp"] = _to_utc_timestamp(aqi_df["timestamp"])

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


def _align_hourly(df):
    """Floor timestamps to hourly UTC buckets and keep the latest record per hour."""

    out = df.copy()
    out["timestamp"] = _to_utc_timestamp(out["timestamp"]).dt.floor("h")
    sort_cols = [col for col in ("city", "timestamp") if col in out.columns]
    out = out.sort_values(sort_cols or ["timestamp"])
    dedup_cols = [col for col in ("city", "timestamp") if col in out.columns]
    out = out.drop_duplicates(subset=dedup_cols or ["timestamp"], keep="last")
    return out.reset_index(drop=True)


def fuse_weather_and_pollutants(
    weather_df,
    aqicn_df=None,
    ow_pollution_df=None,
    strategy="priority_with_separate_columns",
    tolerance="2h",
):
    """Fuse weather, AQICN, and OpenWeather Air Pollution into one record per hour.

    Supported fusion strategies:
      - `priority_with_separate_columns` (default): Keeps both sources as separate
        columns (`*_aqicn`, `*_openweather`) and chooses primary `aqi`/`pm25`/`pm10`
        using AQICN when fresh within `tolerance`, falling back to OpenWeather.
      - `average`: Keeps separate columns and averages valid AQICN + OpenWeather values.
      - `separate`: Keeps separate source columns without cross-source fallback.
    """

    fused = _align_hourly(weather_df)

    # Track AQICN separately via backward asof join so sub-hourly sensor readings match.
    if aqicn_df is not None and not aqicn_df.empty:
        aq = aqicn_df.copy()
        aq["timestamp"] = _to_utc_timestamp(aq["timestamp"])
        aq = aq.sort_values("timestamp")
        aq["aqi_observation_timestamp"] = aq["timestamp"]

        keep_cols = ["timestamp", "aqi_observation_timestamp"]
        rename_map = {}
        for col in ("aqi", "pm25", "pm10", "no2", "so2", "co", "station_id", "station_name"):
            if col in aq.columns:
                keep_cols.append(col)
                if col in ("aqi", "pm25", "pm10", "no2", "so2", "co"):
                    rename_map[col] = f"{col}_aqicn"

        aq_subset = aq[keep_cols].rename(columns=rename_map)
        fused = pd.merge_asof(
            fused.sort_values("timestamp"),
            aq_subset,
            on="timestamp",
            direction="backward",
            tolerance=pd.Timedelta(tolerance),
        )
        fused["aqi_age_minutes"] = (
            (fused["timestamp"] - fused["aqi_observation_timestamp"])
            .dt.total_seconds()
            .div(60.0)
        )
    else:
        fused["aqi_observation_timestamp"] = pd.NaT
        fused["aqi_age_minutes"] = np.nan
        fused["station_id"] = np.nan
        fused["station_name"] = pd.Series(pd.NA, index=fused.index, dtype="string")
        for col in ("aqi_aqicn", "pm25_aqicn", "pm10_aqicn", "no2_aqicn", "so2_aqicn", "co_aqicn"):
            fused[col] = np.nan

    for optional_col in ("city_id", "api_timestamp", "rain_probability", "uv_index"):
        if optional_col not in fused.columns:
            fused[optional_col] = np.nan

    for optional_aq_col in ("station_id", "no2_aqicn", "so2_aqicn", "co_aqicn"):
        if optional_aq_col not in fused.columns:
            fused[optional_aq_col] = np.nan

    if "station_name" not in fused.columns:
        fused["station_name"] = pd.Series(pd.NA, index=fused.index, dtype="string")

    # Align OpenWeather Air Pollution on hourly UTC timestamp.
    if ow_pollution_df is not None and not ow_pollution_df.empty:
        ow = _align_hourly(ow_pollution_df)
        ow_rename = {
            col: f"{col}_openweather"
            for col in ("aqi", "pm25", "pm10", "no2", "so2", "co", "o3")
            if col in ow.columns
        }
        ow_cols = ["timestamp"] + list(ow_rename.values())
        if "ow_aqi_index" in ow.columns:
            ow_cols.append("ow_aqi_index")
        ow_subset = ow.rename(columns=ow_rename)[ow_cols]
        fused = fused.merge(ow_subset, on="timestamp", how="left")
    else:
        for col in (
            "aqi_openweather",
            "pm25_openweather",
            "pm10_openweather",
            "no2_openweather",
            "so2_openweather",
            "co_openweather",
            "o3_openweather",
        ):
            fused[col] = np.nan

    # Fuse pollutant metrics according to the documented strategy.
    for metric in ("aqi", "pm25", "pm10", "no2", "so2", "co"):
        col_aq = f"{metric}_aqicn"
        col_ow = f"{metric}_openweather"
        s_aq = (
            pd.to_numeric(fused[col_aq], errors="coerce").astype("float64")
            if col_aq in fused
            else pd.Series(np.nan, index=fused.index, dtype="float64")
        )
        s_ow = (
            pd.to_numeric(fused[col_ow], errors="coerce").astype("float64")
            if col_ow in fused
            else pd.Series(np.nan, index=fused.index, dtype="float64")
        )

        if strategy == "average":
            fused[metric] = pd.concat([s_aq, s_ow], axis=1).mean(axis=1)
        elif strategy == "separate":
            fused[metric] = s_aq
        else:
            # priority_with_separate_columns: AQICN first, OpenWeather fallback
            fused[metric] = s_aq.where(s_aq.notna(), s_ow)

    has_aqicn = pd.to_numeric(fused.get("aqi_aqicn"), errors="coerce").notna()
    has_ow = pd.to_numeric(fused.get("aqi_openweather"), errors="coerce").notna()

    if strategy == "average":
        fused["aqi_source"] = np.where(
            has_aqicn & has_ow,
            "aqicn+openweather_avg",
            np.where(has_aqicn, "aqicn", np.where(has_ow, "openweather_air_pollution", "missing")),
        )
    else:
        fused["aqi_source"] = np.where(
            has_aqicn,
            "aqicn",
            np.where(has_ow, "openweather_air_pollution", "missing"),
        )

    return fused.sort_values("timestamp").reset_index(drop=True)
