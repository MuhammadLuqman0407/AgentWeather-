"""Extract flat tabular records from raw OpenWeather and AQICN JSON payloads."""

import pandas as pd


def pm25_to_us_aqi(pm25):
    """Convert PM2.5 concentration (ug/m3) to the standard US EPA 0-500 AQI scale."""

    if pm25 is None or pd.isna(pm25):
        return None
    c = float(pm25)
    if c < 0:
        return None

    breakpoints = (
        (0.0, 9.0, 0, 50),
        (9.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300),
        (225.5, 325.4, 301, 400),
        (325.5, 500.4, 401, 500),
    )
    c_trunc = int(c * 10) / 10.0
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_trunc <= c_high:
            return round(((i_high - i_low) / (c_high - c_low)) * (c_trunc - c_low) + i_low)
    return 500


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
        "precipitation_mm": rain.get("1h", 0.0) if isinstance(rain, dict) else 0.0,
        "timestamp": raw_data.get("dt"),
        "api_timestamp": raw_data.get("dt"),
        "source": "openweather",
    }


def extract_weather(raw_data):
    """Convert raw OpenWeather JSON (single dict or list of dicts) into a DataFrame."""

    records = raw_data if isinstance(raw_data, list) else [raw_data]
    return pd.DataFrame([_extract_single_weather(item) for item in records])


def extract_forecast_rain_probability(forecast_raw):
    """Extract near-term rain probability (0-100%) from OpenWeather 3-hour forecast JSON."""

    items = forecast_raw.get("list", []) if isinstance(forecast_raw, dict) else []
    if not items:
        return None
    pop = items[0].get("pop")
    return round(float(pop) * 100.0, 2) if pop is not None else None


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


def extract_openweather_air_pollution(raw_data, city_name="Islamabad"):
    """Convert OpenWeather /air_pollution or /air_pollution/history JSON into a DataFrame."""

    coord = raw_data.get("coord", {}) if isinstance(raw_data, dict) else {}
    entries = raw_data.get("list", []) if isinstance(raw_data, dict) else []

    rows = []
    for item in entries:
        components = item.get("components", {})
        pm25 = components.get("pm2_5")
        rows.append(
            {
                "city": city_name,
                "latitude": coord.get("lat"),
                "longitude": coord.get("lon"),
                "timestamp": pd.to_datetime(item.get("dt"), unit="s", utc=True),
                "ow_aqi_index": item.get("main", {}).get("aqi"),
                "aqi": pm25_to_us_aqi(pm25),
                "pm25": pm25,
                "pm10": components.get("pm10"),
                "no2": components.get("no2"),
                "so2": components.get("so2"),
                "co": components.get("co"),
                "o3": components.get("o3"),
                "source": "openweather_air_pollution",
            }
        )

    return pd.DataFrame(rows)
