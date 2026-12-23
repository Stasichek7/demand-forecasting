import numpy as np
import pandas as pd
import pytest
from conftest import make_series

from demand.backtest import backtest, summarise
from demand.conformal import AdaptiveConformal
from demand.models import LightGBMConfig, QuantileLightGBM, SeasonalNaive

FAST = LightGBMConfig(n_trees=60, learning_rate=0.1)


def run(data, make_model, days=40, coverage=0.8):
    return backtest(
        data, make_model, start=data.index[-24 * days], coverage=coverage, refit_days=20
    )


def test_every_hour_is_forecast_once(data):
    result = run(data, lambda: SeasonalNaive(0.8), days=30)
    assert result.index.equals(data.index[-24 * 30 :])
    assert np.array_equal(result["actual"], data["demand"].iloc[-24 * 30 :])


def test_seasonal_naive_repeats_last_week(data):
    result = run(data, lambda: SeasonalNaive(0.8), days=10)
    assert np.array_equal(result["median"], data["demand"].shift(168).loc[result.index])


def test_models_never_see_the_day_they_forecast(data):
    seen = []

    class Spy(SeasonalNaive):
        def fit(self, train):
            seen.append(train.index[-1])
            return super().fit(train)

        def predict(self, visible, rows):
            assert visible.loc[rows, "demand"].isna().all()
            assert visible.index[-1] == rows[-1]
            assert rows[0] > seen[-1]
            return super().predict(visible, rows)

    run(data, lambda: Spy(0.8), days=30)
    assert len(seen) == 2


def test_lightgbm_beats_last_week_and_orders_its_quantiles(data):
    naive = run(data, lambda: SeasonalNaive(0.8))
    boosted = run(data, lambda: QuantileLightGBM(0.8, FAST))
    history = data["demand"].iloc[: -24 * 40]
    assert summarise(boosted, history, 0.8)["mase"] < summarise(naive, history, 0.8)["mase"]
    assert (boosted["raw_low"] <= boosted["median"]).all()
    assert (boosted["median"] <= boosted["raw_high"]).all()


def test_relative_target_follows_growth():
    data = make_series(growth=2.0)

    def bias(relative):
        result = run(data, lambda: QuantileLightGBM(0.8, FAST, relative=relative))
        return summarise(result, data["demand"], 0.8)["bias"]

    assert bias(False) < -5
    assert abs(bias(True)) < abs(bias(False)) / 2


def test_calibration_repairs_intervals_that_are_too_narrow():
    rng = np.random.default_rng(0)
    calibrator = AdaptiveConformal(0.9)
    covered = []
    for _ in range(200):
        actual, scale = rng.normal(100, 10, 24), np.full(24, 100.0)
        low, high = np.full(24, 98.0), np.full(24, 102.0)
        a, b = calibrator.apply(low, high, scale)
        covered.append(((actual >= a) & (actual <= b)).mean())
        calibrator.update(actual, low, high, scale)
    assert np.mean(covered[30:]) == pytest.approx(0.9, abs=0.02)


def test_calibration_narrows_intervals_that_are_too_wide():
    calibrator = AdaptiveConformal(0.8)
    actual = np.linspace(95, 105, 24)
    low, high, scale = np.full(24, 0.0), np.full(24, 200.0), np.full(24, 100.0)
    for _ in range(10):
        calibrator.update(actual, low, high, scale)
    a, b = calibrator.apply(low, high, scale)
    assert (b - a < 20).all() and (a <= b).all()


def test_summary_by_hand():
    result = pd.DataFrame(
        {
            "actual": [10.0, 20.0],
            "median": [12.0, 20.0],
            "raw_low": [11.0, 15.0],
            "raw_high": [13.0, 25.0],
            "low": [9.0, 15.0],
            "high": [13.0, 25.0],
        }
    )
    history = pd.Series(np.r_[np.zeros(168), np.full(168, 4.0)])
    summary = summarise(result, history, 0.8)
    assert summary["mae"] == 1 and summary["mase"] == 0.25 and summary["bias"] == 1
    assert summary["wape"] == pytest.approx(2 / 30)
    assert summary["raw_coverage"] == 0.5 and summary["calibrated_coverage"] == 1
    assert summary["raw_interval_score"] == pytest.approx((2 + 10 + 10 * 1) / 2)
