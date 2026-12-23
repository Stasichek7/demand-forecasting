import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_series

from demand.cli import forecast_day, main


@pytest.fixture
def csv(tmp_path):
    data = make_series(days=150)
    raw = pd.DataFrame(
        {
            "dteday": data.index.strftime("%Y-%m-%d"),
            "hr": data.index.hour,
            "cnt": data["demand"].to_numpy(),
            "holiday": 0,
            "temp": data["temp"].to_numpy(),
            "hum": 0.5,
            "windspeed": 0.2,
            "weathersit": 1,
        }
    )
    raw.to_csv(tmp_path / "hour.csv", index=False)
    return tmp_path / "hour.csv"


def test_backtest_writes_report_and_plot(csv, tmp_path):
    report, plot = tmp_path / "r" / "backtest.json", tmp_path / "p" / "forecast.png"
    main(
        [
            "--data",
            str(csv),
            "backtest",
            "--days",
            "14",
            "--report",
            str(report),
            "--plot",
            str(plot),
        ]
    )
    models = json.loads(report.read_text())["models"]
    assert len(models) == 4
    assert all(0 <= m["calibrated_coverage"] <= 1 for m in models.values())
    assert plot.stat().st_size > 1000


def test_next_day_forecast_is_close_to_the_truth():
    data = make_series(days=150)
    known, truth = data.iloc[:-24], data["demand"].iloc[-24:]
    future = data.iloc[-24:].assign(demand=np.nan)
    table = forecast_day(known, future, 0.8)
    assert table.index.equals(truth.index)
    assert not table.isna().any().any()
    assert (table["median"] - truth).abs().mean() < 0.15 * truth.mean()
    assert (table["low"] <= table["high"]).all()
