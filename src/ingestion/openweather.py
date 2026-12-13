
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


def get_city_information():
    """Get Islamabad information from OpenWeather."""

    config = load_city_config()

    api_key = os.getenv("OPENWEATHER_API_KEY") or os.getenv("OPENWEATHER_KEY")

    if not api_key:
        raise ValueError("OPENWEATHER_API_KEY (or OPENWEATHER_KEY) is missing in .env")

    city = config["city"]
    weather = config["weather"]

    url = weather["endpoint"]

    params = {
        "lat": city["latitude"],
        "lon": city["longitude"],
        "appid": api_key,
        "units": weather["units"],
        "lang": weather["language"]
    }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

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
