"""Hopsworks Feature Store integration for raw observations and engineered features."""

import os
from pathlib import Path

import hopsworks
import pandas as pd
from dotenv import load_dotenv

from src.ingestion.openweather import load_city_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def get_hopsworks_project():
    """Authenticate and return the configured Hopsworks project."""

    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        raise ValueError("HOPSWORKS_API_KEY is missing in .env")

    project_name = os.getenv("HOPSWORKS_PROJECT")
    kwargs = {"api_key_value": api_key}
    if project_name:
        kwargs["project"] = project_name

    return hopsworks.login(**kwargs)


def prepare_for_hopsworks(df):
    """Normalize DataFrame types and column names for Hopsworks Feature Store ingestion."""

    out = df.copy()
    out.columns = [str(col).strip().lower().replace(" ", "_") for col in out.columns]

    if "city" not in out.columns:
        config = load_city_config()
        out["city"] = config["city"]["name"]
    out["city"] = out["city"].astype(str)

    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["timestamp_epoch"] = (out["timestamp"].astype("int64") // 10**9).astype("int64")

    # Convert secondary datetime columns to ISO strings ('' for missing) for clean PyArrow/HSFS validation.
    for col in out.columns:
        if col == "timestamp":
            continue
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.Series(
                [x.isoformat() if pd.notna(x) else "" for x in out[col]],
                index=out.index,
                dtype="object",
            )

    for str_col in ("source", "aqi_source", "station_ref", "station_name", "dominant_pollutant"):
        if str_col in out.columns:
            out[str_col] = pd.Series(
                [str(x) if pd.notna(x) else "" for x in out[str_col]],
                index=out.index,
                dtype="object",
            )

    calendar_int_cols = {
        "timestamp_epoch",
        "hour",
        "day",
        "month",
        "day_of_week",
        "is_weekend",
    }

    # Normalize remaining dtypes so PyArrow never sees `null` and measurement columns
    # stay `float64` (`double`) even when a batch happens to have no NaNs.
    for col in out.columns:
        if col in ("timestamp", "city"):
            continue
        if col in calendar_int_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")
            continue
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            non_null = out[col].dropna()
            if not non_null.empty and all(isinstance(v, str) for v in non_null):
                out[col] = pd.Series(
                    [str(x) if pd.notna(x) else "" for x in out[col]],
                    index=out.index,
                    dtype="object",
                )
            elif str(col).endswith("_timestamp") or str(col).endswith("_time"):
                out[col] = pd.Series(
                    [str(x) if pd.notna(x) else "" for x in out[col]],
                    index=out.index,
                    dtype="object",
                )
            else:
                numeric_col = pd.to_numeric(out[col], errors="coerce")
                if not non_null.empty and numeric_col.notna().sum() == len(non_null):
                    out[col] = numeric_col.astype("float64")
                elif non_null.empty:
                    out[col] = pd.Series(float("nan"), index=out.index, dtype="float64")
                else:
                    out[col] = pd.Series(
                        [str(x) if pd.notna(x) else "" for x in out[col]],
                        index=out.index,
                        dtype="object",
                    )
        elif pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype("int64")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    return out.sort_values("timestamp").reset_index(drop=True)


def _upsert_feature_group(df, fg_name, version, description):
    """Create or get a Hopsworks Feature Group and insert prepared records."""

    prepared = prepare_for_hopsworks(df)
    project = get_hopsworks_project()
    fs = project.get_feature_store()

    fg = fs.get_or_create_feature_group(
        name=fg_name,
        version=version,
        primary_key=["city", "timestamp_epoch"],
        event_time="timestamp",
        description=description,
        online_enabled=True,
        time_travel_format="HUDI",
    )
    fg.insert(prepared, wait=True)
    return {
        "project": project.name,
        "feature_group": fg_name,
        "version": version,
        "rows_inserted": len(prepared),
        "columns": list(prepared.columns),
    }


def push_raw_observations(df):
    """Store raw fused weather & pollutant observations in Hopsworks Feature Store."""

    config = load_city_config()
    fs_cfg = config.get("feature_store", {})
    fg_name = fs_cfg.get("raw_feature_group", "islamabad_raw_observations")
    version = int(fs_cfg.get("version", 1))
    return _upsert_feature_group(
        df,
        fg_name=fg_name,
        version=version,
        description=(
            "Raw aligned hourly weather (OpenWeather / Open-Meteo) and pollutant "
            "observations (AQICN primary sensor A541420 + OpenWeather Air Pollution) for Islamabad."
        ),
    )


def push_features(df):
    """Store engineered weather/AQI features and 24h targets in Hopsworks Feature Store."""

    config = load_city_config()
    fs_cfg = config.get("feature_store", {})
    fg_name = fs_cfg.get("features_feature_group", "islamabad_weather_aqi_features")
    version = int(fs_cfg.get("version", 1))
    return _upsert_feature_group(
        df,
        fg_name=fg_name,
        version=version,
        description=(
            "Hourly imputed, time-engineered, and rolling weather/AQI features plus "
            "24-hour ahead forecast targets for Islamabad."
        ),
    )


def read_feature_group(fg_name=None, version=None):
    """Read an existing feature group from Hopsworks as a Pandas DataFrame."""

    config = load_city_config()
    fs_cfg = config.get("feature_store", {})
    name = fg_name or fs_cfg.get("features_feature_group", "islamabad_weather_aqi_features")
    ver = int(version if version is not None else fs_cfg.get("version", 1))

    project = get_hopsworks_project()
    fs = project.get_feature_store()
    fg = fs.get_feature_group(name=name, version=ver)
    return fg.read()

