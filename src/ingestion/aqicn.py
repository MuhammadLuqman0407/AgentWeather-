import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from .env at project root
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_AIR_QUALITY_CONFIG = {
    "city_info_file": "data/processed/islamabad_city_info.json",
    "primary_station_id": "A541420",
    "networks": "all",
    "geo_endpoint": "https://api.waqi.info/feed/geo:{latitude};{longitude}/",
    "station_endpoint": "https://api.waqi.info/feed/{station_ref}/",
    "search_endpoint": "https://api.waqi.info/search/",
    "bounds_endpoint": "https://api.waqi.info/map/bounds/",
    "search_keyword": "Islamabad",
    "nearby_box_degrees": 0.25,
}


def load_city_config():
    """Read city and API configuration from YAML."""

    config_path = PROJECT_ROOT / "config" / "city_config.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _get_api_key():
    """Return the AQICN API token from environment variables."""

    api_key = os.getenv("AQICN_API_KEY") or os.getenv("AQICN_TOKEN")
    if not api_key:
        raise ValueError("AQICN_API_KEY (or AQICN_TOKEN) is missing in .env")
    return api_key


def _get_aqicn_config(config):
    """Merge configured air_quality settings with defaults."""

    return {**DEFAULT_AIR_QUALITY_CONFIG, **config.get("air_quality", {})}


def _normalize_station_refs(station_id):
    """Return candidate AQICN API station refs (handles @id, A<id>, negative idx, and URLs)."""

    raw = str(station_id).strip()
    url_match = re.search(r"/@(-?\d+)", raw)
    if url_match:
        raw = url_match.group(1)

    if raw.upper().startswith("A"):
        digits = raw[1:]
        return [f"A{digits}"]

    if raw.startswith("@"):
        num = raw[1:]
        if num.startswith("-"):
            return [f"A{num[1:]}"]
        return [f"@{num}", f"A{num}"]

    if raw.startswith("-"):
        return [f"A{raw[1:]}"]

    return [f"@{raw}", f"A{raw}"]


def _uid_to_station_ref(uid):
    """Convert a numeric AQICN uid (negative for sensor stations) into an API ref."""

    if uid is None:
        return None
    if isinstance(uid, int) and uid < 0:
        return f"A{abs(uid)}"
    if isinstance(uid, str) and uid.startswith("-"):
        return f"A{uid[1:]}"
    return f"@{uid}"


def load_city_info(city_info_path=None):
    """Load city metadata from OpenWeather output JSON, falling back to city_config.yaml."""

    config = load_city_config()
    aq_cfg = _get_aqicn_config(config)
    resolved_path = (
        Path(city_info_path)
        if city_info_path is not None
        else PROJECT_ROOT / aq_cfg["city_info_file"]
    )

    if resolved_path.exists():
        with open(resolved_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        return {
            "source": str(resolved_path),
            "city_id": data.get("city_id"),
            "city_name": data["city_name"],
            "country": data["country"],
            "latitude": data["latitude"],
            "longitude": data["longitude"],
            "timezone_offset_seconds": data.get("timezone_offset_seconds"),
            "timezone": data["timezone"],
        }

    city = config["city"]
    return {
        "source": str(PROJECT_ROOT / "config" / "city_config.yaml"),
        "city_id": None,
        "city_name": city["name"],
        "country": city["country_code"],
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "timezone_offset_seconds": None,
        "timezone": city["timezone"],
    }


def _haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance between two coordinates in kilometers."""

    if None in (lat1, lon1, lat2, lon2):
        return None

    radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return round(2 * radius_km * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def _parse_aqicn_time(time_data, local_tz_name):
    """Parse AQICN timestamp fields into UTC and configured local ISO strings."""

    if isinstance(time_data, str):
        raw_iso = time_data
        station_time = time_data
    elif isinstance(time_data, dict):
        station_time = time_data.get("iso") or time_data.get("s") or time_data.get("stime")
        raw_iso = time_data.get("iso")
        if not raw_iso and time_data.get("stime") and time_data.get("tz"):
            raw_iso = f"{time_data['stime'].replace(' ', 'T')}{time_data['tz']}"
        elif not raw_iso and time_data.get("s") and time_data.get("tz"):
            raw_iso = f"{time_data['s'].replace(' ', 'T')}{time_data['tz']}"
    else:
        return {
            "last_updated_station": None,
            "last_updated_utc": None,
            "last_updated_local": None,
        }

    utc_iso = None
    local_iso = None
    if raw_iso:
        try:
            dt = datetime.fromisoformat(raw_iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            utc_iso = dt.astimezone(timezone.utc).isoformat()
            local_iso = dt.astimezone(ZoneInfo(local_tz_name)).isoformat()
        except ValueError:
            pass

    return {
        "last_updated_station": station_time,
        "last_updated_utc": utc_iso,
        "last_updated_local": local_iso,
    }


def _request_aqicn(url, params):
    """Execute an AQICN GET request and validate its JSON status."""

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    result = response.json()

    if result.get("status") != "ok":
        raise ValueError(f"AQICN API error: {result}")

    data = result.get("data")
    if isinstance(data, dict) and data.get("status") == "error":
        raise ValueError(f"AQICN API error: {data}")

    return data


def get_air_quality(station_id=None, city_info=None):
    """Get air quality from AQICN using city_info coordinates or a specific station ID/URL."""

    config = load_city_config()
    api_key = _get_api_key()
    aq_cfg = _get_aqicn_config(config)
    city = city_info or load_city_info()

    target_lat = city["latitude"]
    target_lon = city["longitude"]

    if station_id is not None:
        refs = _normalize_station_refs(station_id)
        data = None
        last_error = None
        for ref in refs:
            url = aq_cfg["station_endpoint"].format(station_ref=ref)
            try:
                data = _request_aqicn(url, {"token": api_key})
                break
            except ValueError as err:
                last_error = err
        if data is None:
            raise last_error
    else:
        url = aq_cfg["geo_endpoint"].format(latitude=target_lat, longitude=target_lon)
        data = _request_aqicn(url, {"token": api_key})

    idx = data.get("idx")
    station_geo = data.get("city", {}).get("geo") or [None, None]
    station_lat = station_geo[0] if len(station_geo) > 0 else None
    station_lon = station_geo[1] if len(station_geo) > 1 else None
    time_info = _parse_aqicn_time(data.get("time"), city["timezone"])

    station_info = {
        "station_id": idx,
        "station_ref": _uid_to_station_ref(idx),
        "station_name": data.get("city", {}).get("name"),
        "station_location": data.get("city", {}).get("location") or None,
        "station_url": data.get("city", {}).get("url"),
        "attributions": [
            attr.get("name") for attr in data.get("attributions", []) if attr.get("name")
        ],
        "latitude": station_lat,
        "longitude": station_lon,
        "distance_from_target_km": _haversine_km(
            target_lat, target_lon, station_lat, station_lon
        ),
        "aqi": data.get("aqi"),
        "dominant_pollutant": data.get("dominentpol"),
        **time_info,
    }

    iaqi = data.get("iaqi", {})
    pollutants = {
        pollutant: (value.get("v") if isinstance(value, dict) else value)
        for pollutant, value in iaqi.items()
    }

    return {
        "city_info": city,
        "station": station_info,
        "pollutants": pollutants,
    }


def search_stations(keyword=None, city_info=None):
    """Search AQICN reference stations for the city and prioritize matching country & distance."""

    config = load_city_config()
    api_key = _get_api_key()
    aq_cfg = _get_aqicn_config(config)
    city = city_info or load_city_info()

    query = keyword or city["city_name"] or aq_cfg.get("search_keyword")
    data = _request_aqicn(
        aq_cfg["search_endpoint"],
        {"token": api_key, "keyword": query, "networks": aq_cfg["networks"]},
    )

    target_lat = city["latitude"]
    target_lon = city["longitude"]
    target_country = city.get("country")

    stations = []
    for item in data:
        uid = item.get("uid")
        station = item.get("station", {})
        geo = station.get("geo") or [None, None]
        station_lat = geo[0] if len(geo) > 0 else None
        station_lon = geo[1] if len(geo) > 1 else None
        aqi = item.get("aqi")
        country = station.get("country")
        time_info = _parse_aqicn_time(item.get("time"), city["timezone"])

        stations.append(
            {
                "station_id": uid,
                "station_ref": _uid_to_station_ref(uid),
                "station_name": station.get("name"),
                "country": country,
                "matches_target_country": bool(target_country and country == target_country),
                "station_url": (
                    f"https://aqicn.org/city/{station['url']}" if station.get("url") else None
                ),
                "latitude": station_lat,
                "longitude": station_lon,
                "distance_from_target_km": _haversine_km(
                    target_lat, target_lon, station_lat, station_lon
                ),
                "aqi": aqi,
                "is_active": aqi not in (None, "-", ""),
                **time_info,
            }
        )

    stations.sort(
        key=lambda s: (
            not s["matches_target_country"],
            not s["is_active"],
            s["distance_from_target_km"] is None,
            s["distance_from_target_km"] or float("inf"),
        )
    )
    return stations


def get_nearby_stations(box_degrees=None, city_info=None, reference_coords=None):
    """List AQICN stations (including community/sensor networks) in the target region."""

    config = load_city_config()
    api_key = _get_api_key()
    aq_cfg = _get_aqicn_config(config)
    city = city_info or load_city_info()

    center_lat, center_lon = reference_coords or (city["latitude"], city["longitude"])
    delta = float(box_degrees if box_degrees is not None else aq_cfg["nearby_box_degrees"])

    latlng = (
        f"{center_lat - delta},{center_lon - delta},"
        f"{center_lat + delta},{center_lon + delta}"
    )
    data = _request_aqicn(
        aq_cfg["bounds_endpoint"],
        {"token": api_key, "latlng": latlng, "networks": aq_cfg["networks"]},
    )

    target_lat = city["latitude"]
    target_lon = city["longitude"]

    stations = []
    for item in data:
        uid = item.get("uid")
        station_meta = item.get("station", {})
        station_lat = item.get("lat")
        station_lon = item.get("lon")
        aqi = item.get("aqi")
        time_info = _parse_aqicn_time(station_meta.get("time"), city["timezone"])

        station_url = (
            f"https://aqicn.org/station/@{abs(uid)}"
            if isinstance(uid, int) and uid < 0
            else None
        )

        stations.append(
            {
                "station_id": uid,
                "station_ref": _uid_to_station_ref(uid),
                "station_name": station_meta.get("name"),
                "station_url": station_url,
                "latitude": station_lat,
                "longitude": station_lon,
                "distance_from_target_km": _haversine_km(
                    target_lat, target_lon, station_lat, station_lon
                ),
                "distance_from_region_km": _haversine_km(
                    center_lat, center_lon, station_lat, station_lon
                ),
                "aqi": aqi,
                "is_active": aqi not in (None, "-", ""),
                **time_info,
            }
        )

    stations.sort(
        key=lambda s: (
            not s["is_active"],
            s["distance_from_region_km"] is None,
            s["distance_from_region_km"] or float("inf"),
        )
    )
    return stations


def select_aqicn_station(city_info=None):
    """Select the configured primary station (or nearest active regional station) for city_info."""

    config = load_city_config()
    aq_cfg = _get_aqicn_config(config)
    city = city_info or load_city_info()

    primary_station_id = aq_cfg.get("primary_station_id")
    city_candidates = search_stations(city_info=city)

    if primary_station_id:
        primary_data = get_air_quality(station_id=primary_station_id, city_info=city)
        primary_station = primary_data["station"]
        primary_is_active = primary_station.get("aqi") not in (None, "-", "")

        if primary_is_active:
            region_coords = (
                primary_station["latitude"],
                primary_station["longitude"],
            )
            nearby_stations = get_nearby_stations(
                city_info=city, reference_coords=region_coords
            )
            return {
                "selection_mode": "configured_primary_station",
                "selection_reason": (
                    f"Selected configured primary station for {city['city_name']} ({city['country']}): "
                    f"{primary_station['station_name']} ({primary_station['station_ref']}, "
                    f"{primary_station['station_url']}, {primary_station['distance_from_target_km']} km "
                    f"from OpenWeather city coordinates)."
                ),
                "selected_station_ref": primary_station["station_ref"],
                "selected_station_data": primary_data,
                "city_candidates": city_candidates,
                "nearby_stations": nearby_stations,
            }

    nearby_stations = get_nearby_stations(city_info=city)
    nearest_active = next((s for s in nearby_stations if s["is_active"]), None)

    if nearest_active:
        selected_data = get_air_quality(
            station_id=nearest_active["station_ref"], city_info=city
        )
        return {
            "selection_mode": "nearest_active_regional_station",
            "selection_reason": (
                f"Selected nearest active regional station to {city['city_name']} "
                f"({city['latitude']}, {city['longitude']}): "
                f"{nearest_active['station_name']} ({nearest_active['station_ref']}, "
                f"{nearest_active['distance_from_target_km']} km away)."
            ),
            "selected_station_ref": nearest_active["station_ref"],
            "selected_station_data": selected_data,
            "city_candidates": city_candidates,
            "nearby_stations": nearby_stations,
        }

    geo_data = get_air_quality(city_info=city)
    return {
        "selection_mode": "geo_fallback",
        "selection_reason": (
            f"No active station found in regional box around {city['city_name']}; "
            "used AQICN geo feed fallback."
        ),
        "selected_station_ref": geo_data["station"]["station_ref"],
        "selected_station_data": geo_data,
        "city_candidates": city_candidates,
        "nearby_stations": nearby_stations,
    }


def get_aqicn_overview(city_info=None):
    """Select the Islamabad AQICN station from OpenWeather city info and fetch nearby stations."""

    city = city_info or load_city_info()
    selection = select_aqicn_station(city_info=city)
    selected_data = selection["selected_station_data"]

    return {
        "city_info": city,
        "station_selection": {
            "selection_mode": selection["selection_mode"],
            "selection_reason": selection["selection_reason"],
            "selected_station_id": selected_data["station"]["station_id"],
            "selected_station_ref": selection["selected_station_ref"],
            "selected_station_name": selected_data["station"]["station_name"],
            "selected_station_url": selected_data["station"]["station_url"],
            "city_search_candidates": selection["city_candidates"],
        },
        "selected_station_data": {
            "station": selected_data["station"],
            "pollutants": selected_data["pollutants"],
        },
        "nearby_active_stations": selection["nearby_stations"],
    }


if __name__ == "__main__":

    overview = get_aqicn_overview()
    city = overview["city_info"]
    selection = overview["station_selection"]
    selected = overview["selected_station_data"]

    print("\n========== TARGET CITY (FROM OPENWEATHER) ==========")
    for key, value in city.items():
        print(f"{key}: {value}")

    print("\n========== SELECTED AQICN STATION ==========")
    print(f"selection_mode: {selection['selection_mode']}")
    print(f"selection_reason: {selection['selection_reason']}")
    for key, value in selected["station"].items():
        print(f"{key}: {value}")

    print("\nAVAILABLE POLLUTANTS")
    for key, value in selected["pollutants"].items():
        print(f"{key}: {value}")

    print("\n========== NEARBY ACTIVE STATIONS (ISLAMABAD / RAWALPINDI REGION) ==========")
    for st in overview["nearby_active_stations"]:
        print(
            f"[{st['station_ref']}] {st['station_name']} | "
            f"aqi={st['aqi']} | distance_from_region_km={st['distance_from_region_km']} | "
            f"distance_from_city_km={st['distance_from_target_km']} | "
            f"last_updated_local={st['last_updated_local']}"
        )
