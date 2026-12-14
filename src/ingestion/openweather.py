
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from .env at project root
load_dotenv(PROJECT_ROOT / ".env")


def load_city_config():
    """Read city information from YAML."""

    config_path = PROJECT_ROOT / "config" / "city_config.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def _get_openweather_api_key():
    """Return OpenWeather API key from .env."""

    api_key = os.getenv("OPENWEATHER_API_KEY") or os.getenv("OPENWEATHER_KEY")
    if not api_key:
        raise ValueError("OPENWEATHER_API_KEY (or OPENWEATHER_KEY) is missing in .env")
    return api_key


def _fetch_openweather(url, extra_params=None):
    """Call an OpenWeather endpoint configured with Islamabad coordinates."""

    config = load_city_config()
    city = config["city"]
    weather = config["weather"]
    params = {
        "lat": city["latitude"],
        "lon": city["longitude"],
        "appid": _get_openweather_api_key(),
        "units": weather["units"],
        "lang": weather["language"],
    }
    if extra_params:
        params.update(extra_params)

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


def get_current_weather():
    """Fetch raw current weather JSON from OpenWeather."""

    config = load_city_config()
    return _fetch_openweather(config["weather"]["endpoint"])


def get_weather_forecast():
    """Fetch raw 5-day / 3-hour forecast JSON from OpenWeather (includes rain probability)."""

    config = load_city_config()
    url = config["weather"].get(
        "forecast_endpoint", "https://api.openweathermap.org/data/2.5/forecast"
    )
    return _fetch_openweather(url)


def get_current_air_pollution():
    """Fetch raw current air-pollution JSON from OpenWeather."""

    config = load_city_config()
    url = config["weather"].get(
        "air_pollution_endpoint", "https://api.openweathermap.org/data/2.5/air_pollution"
    )
    return _fetch_openweather(url)


def get_historical_air_pollution(start_ts, end_ts):
    """Fetch hourly historical air-pollution JSON from OpenWeather between Unix timestamps."""

    config = load_city_config()
    url = config["weather"].get(
        "air_pollution_history_endpoint",
        "https://api.openweathermap.org/data/2.5/air_pollution/history",
    )
    return _fetch_openweather(url, {"start": int(start_ts), "end": int(end_ts)})


def get_city_information():
    """Get Islamabad information from OpenWeather."""

    config = load_city_config()
    city = config["city"]
    data = get_current_weather()

    # Convert Unix timestamps into UTC datetimes
    sunrise_utc = datetime.fromtimestamp(
        data["sys"]["sunrise"], tz=timezone.utc
    )

    sunset_utc = datetime.fromtimestamp(
        data["sys"]["sunset"], tz=timezone.utc
    )

    # Convert into Islamabad local time
    local_timezone = ZoneInfo(city["timezone"])

    sunrise_local = sunrise_utc.astimezone(local_timezone)
    sunset_local = sunset_utc.astimezone(local_timezone)

    city_info = {
        "city_id": data["id"],
        "city_name": data["name"],
        "country": data["sys"]["country"],

        "latitude": data["coord"]["lat"],
        "longitude": data["coord"]["lon"],

        # OpenWeather returns timezone offset in seconds
        "timezone_offset_seconds": data["timezone"],

        # Our configured IANA timezone
        "timezone": city["timezone"],

        "sunrise_utc": sunrise_utc.isoformat(),
        "sunset_utc": sunset_utc.isoformat(),

        "sunrise_local": sunrise_local.isoformat(),
        "sunset_local": sunset_local.isoformat()
    }

    return city_info


if __name__ == "__main__":

    information = get_city_information()

    print("\n========== CITY INFORMATION ==========")

    for key, value in information.items():
        print(f"{key}: {value}")
