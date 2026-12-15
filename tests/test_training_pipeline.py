import numpy as np
import pandas as pd

from pipelines.train import TARGET, metrics, prepare_split


def test_prepare_split_is_time_based():
    rows = 100
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=rows, freq="h", tz="UTC"),
            "city": ["Islamabad"] * rows,
            "temperature_c": np.arange(rows, dtype=float),
            "humidity": np.arange(rows, dtype=float) + 10,
            TARGET: np.arange(rows, dtype=float) + 24,
        }
    )

    train, validation, feature_cols = prepare_split(df)

    assert len(train) == 80
    assert len(validation) == 20
    assert train["timestamp"].max() < validation["timestamp"].min()
    assert "temperature_c" in feature_cols


def test_metrics_include_rmse_mae_and_r2():
    result = metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

    assert result["RMSE"] == 0.0
    assert result["MAE"] == 0.0
    assert result["R2"] == 1.0
