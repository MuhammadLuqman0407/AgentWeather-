"""End-to-end preprocessing pipeline orchestrating cleaning, transformation, and features."""

from src.preprocessing.cleaning import clean_weather_data
from src.preprocessing.feature_engineering import create_features, create_targets
from src.preprocessing.integration import integrate_weather_aqi
from src.preprocessing.missing_values import (
    get_missing_value_report,
    handle_missing_values,
)
from src.preprocessing.transformation import (
    convert_to_islamabad_time,
    transform_weather_data,
)


def preprocess_weather(df, create_target_columns=True, verbose=True):
    """Run the full preprocessing pipeline on a weather DataFrame."""

    if verbose:
        print("1. Cleaning data...")
    df = clean_weather_data(df)

    if verbose:
        print("2. Transforming data...")
    df = transform_weather_data(df)
    df = convert_to_islamabad_time(df)

    if verbose:
        print("3. Handling missing values...")
    df = handle_missing_values(df)

    if verbose:
        print("4. Creating features...")
    df = create_features(df)

    if create_target_columns:
        if verbose:
            print("5. Creating forecasting targets...")
        df = create_targets(df)

    if verbose:
        print("\nMissing-value report:")
        print(get_missing_value_report(df))
        print("\nPreprocessing completed!")

    return df


def preprocess_weather_and_aqi(
    weather_df,
    aqi_df,
    tolerance="2h",
    create_target_columns=True,
    verbose=True,
):
    """Preprocess weather data, integrate permitted AQI observations, and engineer features.

    Note: Keep AQICN data out of persistent storage and model training until
    data-licensing permission is confirmed.
    """

    if verbose:
        print("1. Cleaning weather data...")
    weather_df = clean_weather_data(weather_df)

    if verbose:
        print("2. Transforming weather timestamps...")
    weather_df = transform_weather_data(weather_df)
    weather_df = convert_to_islamabad_time(weather_df)

    if verbose:
        print("3. Handling missing weather values...")
    weather_df = handle_missing_values(weather_df)

    if verbose:
        print("4. Integrating weather and AQI observations...")
    combined = integrate_weather_aqi(weather_df, aqi_df, tolerance=tolerance)

    if verbose:
        print("5. Creating features...")
    combined = create_features(combined)

    if create_target_columns:
        if verbose:
            print("6. Creating forecasting targets...")
        combined = create_targets(combined)

    if verbose:
        print("\nMissing-value report:")
        print(get_missing_value_report(combined))
        print("\nPreprocessing completed!")

    return combined

