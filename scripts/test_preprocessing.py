import sys
from pathlib import Path

import pandas as pd

# Ensure the project root is on sys.path when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.pipeline import preprocess_weather


def build_sample_weather_df():
    """Generate 30 synthetic hourly Islamabad rows (plus a duplicate and an outlier for testing)."""

    timestamps = (
        pd.date_range(
            start="2026-12-01 00:00:00",
            periods=30,
            freq="h",
            tz="UTC",
        ).astype("int64")
        // 10**9
    )

    data = {
        "city": ["Islamabad"] * 30,
        "timestamp": timestamps,
        "temperature_c": [20.0 + (i * 0.2) for i in range(30)],
        "humidity": [60 + (i % 10) for i in range(30)],
        "pressure": [1012] * 30,
        "wind_speed": [3.5] * 30,
        "wind_direction": [180] * 30,
        "clouds": [25] * 30,
    }
    df = pd.DataFrame(data)

    # Inject a duplicate row and a short-gap invalid value to verify cleaning + interpolation.
    df.loc[5, "temperature_c"] = 500.0
    duplicate_row = df.iloc[[2]].copy()
    df = pd.concat([df, duplicate_row], ignore_index=True)

    return df


def main():

    raw_df = build_sample_weather_df()

    print("\n========== RAW DATA ==========")
    print(raw_df.head(8))
    print(f"Raw shape (with 1 injected duplicate): {raw_df.shape}")

    processed_df = preprocess_weather(raw_df)

    print("\n========== PROCESSED DATA ==========")
    print(processed_df.head(8))
    print(f"Processed shape: {processed_df.shape}")

    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "preprocessing_test.csv"
    processed_df.to_csv(output_file, index=False, encoding="utf-8")

    print(f"\nTest result saved successfully to: {output_file}")


if __name__ == "__main__":
    main()

