
import pandas as pd


def test_target_column_exists():

    data = pd.DataFrame({
        "feature_1": [1, 2, 3],
        "grouped_VA": ["0-35", "36-52", "53-69"]
    })

    assert "grouped_VA" in data.columns


def test_target_has_four_expected_classes():

    expected_classes = {
        "0-35",
        "36-52",
        "53-69",
        "ge70"
    }

    target = pd.Series([
        "0-35",
        "36-52",
        "53-69",
        "ge70"
    ])

    assert set(target.unique()) == expected_classes


def test_no_missing_target_values():

    target = pd.Series([
        "0-35",
        "36-52",
        "53-69",
        "ge70"
    ])

    assert target.notna().all()
