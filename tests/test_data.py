import pandas as pd
import pytest

from demand.data import load


def write(path, hours):
    rows = [
        {
            "dteday": "2011-01-01",
            "hr": hour,
            "cnt": 10 + hour,
            "holiday": 0,
            "temp": 0.2 + hour / 100,
            "hum": 0.5,
            "windspeed": 0.1,
            "weathersit": 1,
        }
        for hour in hours
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_missing_hours_become_zero_demand(tmp_path):
    write(tmp_path / "hour.csv", [h for h in range(24) if h not in (3, 4)])
    data = load(tmp_path / "hour.csv")
    assert len(data) == 24
    assert data["demand"].iloc[2:6].tolist() == [12, 0, 0, 15]
    assert data["temp"].iloc[3] == pytest.approx(0.22)  # carried over from the hour before


def test_incomplete_first_and_last_days_are_filled(tmp_path):
    write(tmp_path / "hour.csv", range(5, 20))
    data = load(tmp_path / "hour.csv")
    assert len(data) == 24 and not data.isna().any().any()


def test_duplicate_hours_are_rejected(tmp_path):
    write(tmp_path / "hour.csv", [1, 2, 2])
    with pytest.raises(ValueError, match="duplicate"):
        load(tmp_path / "hour.csv")
