"""Shared cleaning, imputation, feature engineering, and 24h target generation."""

from src.ingestion.openweather import load_city_config
from src.preprocessing.cleaning import clean_weather_data
from src.preprocessing.feature_engineering import (
    create_features,
    create_targets,
    split_training_and_forecast_rows,
)
from src.preprocessing.missing_values import (
    get_missing_value_report,
    handle_missing_values,
)
from src.preprocessing.transformation import (
    convert_to_islamabad_time,
    transform_weather_data,
)


def build_features_and_targets(fused_df, align_hourly_grid=True, horizon_hours=None):
    """Run cleaning, UTC/local transform, imputation, features, and 24h target split."""

    config = load_city_config()
    horizon = int(
        horizon_hours
        if horizon_hours is not None
        else config.get("feature_store", {}).get("forecast_horizon_hours", 24)
    )

    cleaned = clean_weather_data(fused_df)
    transformed = transform_weather_data(cleaned)
    imputed = handle_missing_values(transformed, align_hourly_grid=align_hourly_grid)
    imputed = convert_to_islamabad_time(imputed)
    featured = create_features(imputed)
    with_targets = create_targets(featured, horizon_hours=horizon)
    training_df, forecast_df = split_training_and_forecast_rows(
        with_targets, horizon_hours=horizon
    )

    return {
        "all_features_df": with_targets,
        "training_df": training_df,
        "forecast_df": forecast_df,
        "missing_report": get_missing_value_report(with_targets),
    }

