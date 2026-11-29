import pandas as pd
from pandas.testing import assert_frame_equal
from src.clean_data import clean_data


def make_data():
    return pd.DataFrame({
        "record_id": ["R001", "R002", "R003", "R004"],
        "date": ["2026-01-01"] * 4,
        "route_km": [10.5, 12.0, 15.5, 20.0],
        "stops": [10, 0, -5, 20],
        "passengers": [25, 30, 40, 50],
        "weather": ["clear", "rain", "fog", "clear"],
        "depot_zone": ["North", "South", "East", "North"],
        "delay_logged_by_conductor": [5, 8, 12, 15],
        "delay_min": [5, 8, 12, 15]
    })


def test_original_dataframe_unchanged():
    original = make_data()
    snapshot = original.copy(deep=True)
    clean_data(original)
    assert_frame_equal(original, snapshot)


def test_zero_stops_replaced():
    result = clean_data(make_data())
    value = result.loc[result["record_id"] == "R002", "stops"].iloc[0]
    assert value == 15


def test_multiple_negative_stops():
    data = make_data()
    data["stops"] = [10, -1, -5, 20]
    result = clean_data(data)
    assert result["stops"].tolist() == [10, 15, 15, 20]


def test_date_conversion():
    result = clean_data(make_data())
    assert pd.api.types.is_datetime64_any_dtype(result["date"])
    assert result["date"].notna().all()


def test_target_values_unchanged():
    data = make_data()
    result = clean_data(data)
    assert result["delay_min"].tolist() == data["delay_min"].tolist()


def test_valid_features_preserved():
    data = make_data()
    result = clean_data(data)

    for column in ["route_km", "passengers", "weather", "depot_zone"]:
        assert result[column].tolist() == data[column].tolist()

def test_missing_stops_replaced():
    data = make_data()
    data["stops"] = [10, None, 20, 0]

    result = clean_data(data)

    assert result["stops"].tolist() == [10, 15, 20, 15]


def test_all_invalid_stops_raise_error():
    import pytest

    data = make_data()
    data["stops"] = [0, -1, None, -5]

    with pytest.raises(ValueError, match="No valid positive stops"):
        clean_data(data)

