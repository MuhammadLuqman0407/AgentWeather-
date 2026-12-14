"""Fuse and time-align weather and pollutant observations into one hourly record."""

from src.ingestion.openweather import load_city_config
from src.preprocessing.integration import fuse_weather_and_pollutants


def fuse_and_align_sources(
    weather_df,
    aqicn_df=None,
    ow_pollution_df=None,
    strategy=None,
    tolerance_hours=None,
):
    """Align weather, AQICN, and OpenWeather Air Pollution onto one hourly UTC record."""

    config = load_city_config()
    fs_cfg = config.get("feature_store", {})
    chosen_strategy = strategy or fs_cfg.get(
        "fusion_strategy", "priority_with_separate_columns"
    )
    tol_hours = (
        tolerance_hours
        if tolerance_hours is not None
        else fs_cfg.get("aqi_tolerance_hours", 2)
    )

    return fuse_weather_and_pollutants(
        weather_df=weather_df,
        aqicn_df=aqicn_df,
        ow_pollution_df=ow_pollution_df,
        strategy=chosen_strategy,
        tolerance=f"{tol_hours}h",
    )

