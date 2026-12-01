"""
Demonstration of group-aware dataset splitting
and data leakage prevention using synthetic data.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_dataset(data, group_column, test_size=0.25):
    """Split data while keeping groups separate."""

    if data[group_column].isna().any():
        raise ValueError("Group identifiers cannot be missing.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=42
    )

    train_index, test_index = next(
        splitter.split(
            data,
            groups=data[group_column]
        )
    )

    train_data = data.iloc[train_index].copy()
    test_data = data.iloc[test_index].copy()

    overlap = set(train_data[group_column]) & set(
        test_data[group_column]
    )

    if overlap:
        raise ValueError("Data leakage detected.")

    return train_data, test_data


def main():
    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "sample_data.csv"
    )

    data = pd.read_csv(dataset_path)

    train, test = split_dataset(
        data,
        group_column="device_id"
    )

    print("Dataset splitting completed.")
    print(f"Total records: {len(data)}")
    print(f"Training records: {len(train)}")
    print(f"Testing records: {len(test)}")

    print("\nTraining devices:")
    print(train["device_id"].unique())

    print("\nTesting devices:")
    print(test["device_id"].unique())

    print("\nValidation: No overlapping device IDs.")


if __name__ == "__main__":
    main()
