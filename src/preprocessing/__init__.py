"""Preprocessing package for AgentWeather weather and air-quality datasets."""

from src.preprocessing.cleaning import clean_weather_data
from src.preprocessing.extraction import (
    extract_aqi,
    extract_forecast_rain_probability,
    extract_openweather_air_pollution,
    extract_weather,
    pm25_to_us_aqi,
)
from src.preprocessing.feature_engineering import (
    create_features,
    create_targets,
    split_training_and_forecast_rows,
)
from src.preprocessing.integration import (
    fuse_weather_and_pollutants,
    integrate_weather_aqi,
)
from src.preprocessing.missing_values import (
    IMPUTATION_STRATEGY_DOC,
    get_missing_value_report,
    handle_missing_values,
    reindex_hourly_grid,
)
from src.preprocessing.pipeline import (
    preprocess_weather,
    preprocess_weather_and_aqi,
)
from src.preprocessing.transformation import (
    convert_to_islamabad_time,
    transform_weather_data,
)

__all__ = [
    "IMPUTATION_STRATEGY_DOC",
    "clean_weather_data",
    "convert_to_islamabad_time",
    "create_features",
    "create_targets",
    "extract_aqi",
    "extract_forecast_rain_probability",
    "extract_openweather_air_pollution",
    "extract_weather",
    "fuse_weather_and_pollutants",
    "get_missing_value_report",
    "handle_missing_values",
    "integrate_weather_aqi",
    "pm25_to_us_aqi",
    "preprocess_weather",
    "preprocess_weather_and_aqi",
    "reindex_hourly_grid",
    "split_training_and_forecast_rows",
    "transform_weather_data",
]
