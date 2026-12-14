"""Fetch current raw weather and pollutant observations from OpenWeather, AQICN, and Open-Meteo."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingestion.aqicn import get_air_quality, load_city_info
from src.ingestion.historical_weather import fetch_current_uv_index
from src.ingestion.openweather import (
    get_current_air_pollution,
    get_current_weather,
    get_weather_forecast,
    load_city_config,
)
from src.preprocessing.extraction import (
    extract_forecast_rain_probability,
    extract_openweather_air_pollution,
    extract_weather,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fetch_current_observations(save_raw=True):
    """Fetch current OpenWeather, AQICN, OpenWeather Air Pollution, and UV observations."""

    config = load_city_config()
    city_info = load_city_info()
    aq_cfg = config.get("air_quality", {})
    primary_station = aq_cfg.get("primary_station_id", "A541420")

    weather_raw = get_current_weather()
    forecast_raw = get_weather_forecast()
    ow_pollution_raw = get_current_air_pollution()
    aqicn_data = get_air_quality(station_id=primary_station, city_info=city_info)

    try:
        uv_index = fetch_current_uv_index()
    except Exception:
        uv_index = None

    weather_df = extract_weather(weather_raw)
    weather_df["rain_probability"] = extract_forecast_rain_probability(forecast_raw)
    weather_df["uv_index"] = uv_index

    ow_pollution_df = extract_openweather_air_pollution(
        ow_pollution_raw, city_name=city_info["city_name"]
    )

    aq_station = aqicn_data["station"]
    aq_pollutants = aqicn_data["pollutants"]
    aqicn_df = pd.DataFrame(
        [
            {
                "city": city_info["city_name"],
                "station_id": aq_station.get("station_id"),
                "station_name": aq_station.get("station_name"),
                "latitude": aq_station.get("latitude"),
                "longitude": aq_station.get("longitude"),
                "timestamp": aq_station.get("last_updated_utc")
                or datetime.now(timezone.utc).isoformat(),
                "aqi": aq_station.get("aqi"),
                "pm25": aq_pollutants.get("pm25"),
                "pm10": aq_pollutants.get("pm10"),
                "no2": aq_pollutants.get("no2"),
                "so2": aq_pollutants.get("so2"),
                "co": aq_pollutants.get("co"),
                "source": "aqicn",
            }
        ]
    )

    if save_raw:
        raw_dir = PROJECT_ROOT / "data" / "raw" / "api"
        raw_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snapshot_path = raw_dir / f"islamabad_raw_{stamp}.json"
        with open(snapshot_path, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "openweather_weather": weather_raw,
                    "openweather_forecast_first_slot": (
                        forecast_raw.get("list", [None])[0]
                        if isinstance(forecast_raw, dict)
                        else None
                    ),
                    "openweather_air_pollution": ow_pollution_raw,
                    "aqicn": aqicn_data,
                    "uv_index": uv_index,
                },
                file,
                indent=2,
            )

    return {
        "weather_df": weather_df,
        "aqicn_df": aqicn_df,
        "ow_pollution_df": ow_pollution_df,
    }

