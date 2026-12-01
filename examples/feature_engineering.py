"""
Statistical and temporal feature engineering
using synthetic sensor measurements.
"""

from pathlib import Path

import pandas as pd


def create_features(data):
    """Generate statistical and temporal features."""

    result = data.copy()

    result = result.dropna(
        subset=["temperature", "humidity"]
    )

    result = result[
        result["humidity"].between(0, 100)
    ].copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        utc=True
    )

    result = result.sort_values(
        ["device_id", "timestamp"]
    )

    # Extract temporal features
    result["hour"] = result["timestamp"].dt.hour
    result["day_of_week"] = (
        result["timestamp"].dt.dayofweek
    )

    # Convert humidity to a normalized scale
    result["humidity_ratio"] = (
        result["humidity"] / 100
    )

    # Calculate rolling averages per device
    result["rolling_temperature"] = (
        result.groupby("device_id")["temperature"]
        .transform(
            lambda values: values.rolling(
                window=3,
                min_periods=1
            ).mean()
        )
    )

    # Calculate deviation from the rolling average
    result["temperature_deviation"] = (
        result["temperature"]
        - result["rolling_temperature"]
    )

    return result


def main():
    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "sample_data.csv"
    )

    data = pd.read_csv(dataset_path)
    processed = create_features(data)

    print("Generated features:")
    print(processed.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
