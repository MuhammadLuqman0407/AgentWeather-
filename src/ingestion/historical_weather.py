"""Fetch hourly historical weather and UV index for Islamabad from Open-Meteo."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from src.ingestion.openweather import load_city_config


def fetch_historical_weather(start_date=None, end_date=None, days=14):
    """Fetch hourly historical weather and UV index from Open-Meteo for past dates."""

    config = load_city_config()
    city = config["city"]
    weather_cfg = config["weather"]

    if end_date is None:
        end_dt = datetime.now(timezone.utc).date() - timedelta(days=1)
        end_date = end_dt.isoformat()
    if start_date is None:
        start_dt = datetime.fromisoformat(end_date).date() - timedelta(days=days - 1)
        start_date = start_dt.isoformat()

    archive_url = weather_cfg.get(
        "historical_archive_endpoint", "https://archive-api.open-meteo.com/v1/archive"
    )
    uv_url = weather_cfg.get(
        "historical_uv_endpoint", "https://air-quality-api.open-meteo.com/v1/air-quality"
    )

    archive_params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(
            [
                "temperature_2m",
                "relative_humidity_2m",
                "surface_pressure",
                "wind_speed_10m",
                "wind_direction_10m",
                "cloud_cover",
                "precipitation",
            ]
        ),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    resp = requests.get(archive_url, params=archive_params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})

    weather_df = pd.DataFrame(
        {
            "city": city["name"],
            "latitude": city["latitude"],
            "longitude": city["longitude"],
            "timestamp": pd.to_datetime(hourly.get("time", []), utc=True),
            "temperature_c": hourly.get("temperature_2m", []),
            "humidity": hourly.get("relative_humidity_2m", []),
            "pressure": hourly.get("surface_pressure", []),
            "wind_speed": hourly.get("wind_speed_10m", []),
            "wind_direction": hourly.get("wind_direction_10m", []),
            "clouds": hourly.get("cloud_cover", []),
            "precipitation_mm": hourly.get("precipitation", []),
            "source": "openmeteo_archive",
        }
    )

    uv_params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "uv_index",
        "timezone": "UTC",
    }
    uv_resp = requests.get(uv_url, params=uv_params, timeout=30)
    uv_resp.raise_for_status()
    uv_hourly = uv_resp.json().get("hourly", {})
    uv_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(uv_hourly.get("time", []), utc=True),
            "uv_index": uv_hourly.get("uv_index", []),
        }
    )

    if not uv_df.empty:
        weather_df = weather_df.merge(uv_df, on="timestamp", how="left")
    else:
        weather_df["uv_index"] = float("nan")

    return weather_df


def fetch_current_uv_index():
    """Fetch the latest hourly UV index from Open-Meteo for today in UTC."""

    config = load_city_config()
    city = config["city"]
    uv_url = config["weather"].get(
        "historical_uv_endpoint", "https://air-quality-api.open-meteo.com/v1/air-quality"
    )
    today = datetime.now(timezone.utc).date().isoformat()
    resp = requests.get(
        uv_url,
        params={
            "latitude": city["latitude"],
            "longitude": city["longitude"],
            "start_date": today,
            "end_date": today,
            "hourly": "uv_index",
            "timezone": "UTC",
        },
        timeout=20,
    )
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    times = pd.to_datetime(hourly.get("time", []), utc=True)
    uv_values = hourly.get("uv_index", [])
    if len(times) == 0:
        return None
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    df = pd.DataFrame({"timestamp": times, "uv_index": uv_values}).dropna()
    if df.empty:
        return None
    past = df[df["timestamp"] <= now_utc]
    row = past.iloc[-1] if not past.empty else df.iloc[0]
    return float(row["uv_index"])

