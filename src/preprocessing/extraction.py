"""Extract flat tabular records from raw OpenWeather and AQICN JSON payloads."""

import pandas as pd


def _extract_single_weather(raw_data):
    """Extract required weather fields from a single OpenWeather JSON dict."""

    rain = raw_data.get("rain") or {}
    return {
        "city": raw_data.get("name"),
        "city_id": raw_data.get("id"),
        "latitude": raw_data.get("coord", {}).get("lat"),
        "longitude": raw_data.get("coord", {}).get("lon"),
        "temperature_c": raw_data.get("main", {}).get("temp"),
        "humidity": raw_data.get("main", {}).get("humidity"),
        "pressure": raw_data.get("main", {}).get("pressure"),
        "wind_speed": raw_data.get("wind", {}).get("speed"),
        "wind_direction": raw_data.get("wind", {}).get("deg"),
        "clouds": raw_data.get("clouds", {}).get("all"),
        "precipitation_mm": rain.get("1h") if isinstance(rain, dict) else None,
        "timestamp": raw_data.get("dt"),
        "api_timestamp": raw_data.get("dt"),
        "source": "openweather",
    }


def extract_weather(raw_data):
    """Convert raw OpenWeather JSON (single dict or list of dicts) into a DataFrame."""

    records = raw_data if isinstance(raw_data, list) else [raw_data]
    return pd.DataFrame([_extract_single_weather(item) for item in records])


def _extract_single_aqi(raw_data):
    """Extract station and pollutant fields from a single AQICN JSON dict."""

    data = raw_data.get("data", raw_data)
    iaqi = data.get("iaqi", {})
    city_meta = data.get("city", {})
    geo = city_meta.get("geo") or [None, None]
    time_meta = data.get("time", {})

    def _iaqi_val(key):
        val = iaqi.get(key)
        return val.get("v") if isinstance(val, dict) else val

    return {
        "station_id": data.get("idx"),
        "station_name": city_meta.get("name"),
        "latitude": geo[0] if len(geo) > 0 else None,
        "longitude": geo[1] if len(geo) > 1 else None,
        "aqi": data.get("aqi"),
        "dominant_pollutant": data.get("dominentpol"),
        "pm25": _iaqi_val("pm25"),
        "pm10": _iaqi_val("pm10"),
        "pm1": _iaqi_val("pm1"),
        "no2": _iaqi_val("no2"),
        "so2": _iaqi_val("so2"),
        "co": _iaqi_val("co"),
        "timestamp": time_meta.get("iso") or time_meta.get("s"),
        "api_timestamp": time_meta.get("iso") or time_meta.get("s"),
        "source": "aqicn",
    }


def extract_aqi(raw_data):
    """Convert raw AQICN JSON (single dict or list of dicts) into a DataFrame."""

    records = raw_data if isinstance(raw_data, list) else [raw_data]
    return pd.DataFrame([_extract_single_aqi(item) for item in records])

