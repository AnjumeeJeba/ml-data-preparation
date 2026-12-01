import pandas as pd

from examples.dataset_splitting import split_dataset
from examples.batch_processing import clean_batch


def test_no_data_leakage():
    data = pd.DataFrame({
        "device_id": ["A", "A", "B", "B", "C", "C"],
        "temperature": [20, 21, 22, 23, 24, 25]
    })

    train, test = split_dataset(
        data,
        group_column="device_id"
    )

    assert set(train["device_id"]).isdisjoint(
        set(test["device_id"])
    )


def test_missing_values():
    data = pd.DataFrame({
        "temperature": [20, None, 25],
        "humidity": [40, 50, 60]
    })

    result = clean_batch(data)

    assert len(result) == 2


def test_invalid_humidity():
    data = pd.DataFrame({
        "temperature": [20, 21, 22],
        "humidity": [45, 120, -5]
    })

    result = clean_batch(data)

    assert len(result) == 1


def test_valid_records_preserved():
    data = pd.DataFrame({
        "temperature": [20, 21],
        "humidity": [45, 50]
    })

    result = clean_batch(data)

    assert len(result) == 2
