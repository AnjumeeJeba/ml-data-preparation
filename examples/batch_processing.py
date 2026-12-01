"""
Batch processing and data quality validation
for synthetic sensor datasets.
"""

from pathlib import Path

import pandas as pd


def clean_batch(batch):
    """Remove missing and invalid sensor readings."""

    cleaned = batch.dropna(
        subset=["temperature", "humidity"]
    ).copy()

    cleaned = cleaned[
        cleaned["humidity"].between(0, 100)
    ].copy()

    return cleaned


def process_dataset(file_path, batch_size=5):
    """Process a CSV dataset in configurable batches."""

    total_records = 0
    valid_records = 0

    for batch_number, batch in enumerate(
        pd.read_csv(file_path, chunksize=batch_size),
        start=1
    ):
        cleaned = clean_batch(batch)

        total_records += len(batch)
        valid_records += len(cleaned)

        print(
            f"Batch {batch_number}: "
            f"{len(cleaned)}/{len(batch)} valid records"
        )

    summary = {
        "total_records": total_records,
        "valid_records": valid_records,
        "rejected_records": total_records - valid_records
    }

    return summary


def main():
    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "sample_data.csv"
    )

    report = process_dataset(dataset_path)

    print("\nData Quality Summary")

    for name, value in report.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
