import numpy as np
import pandas as pd
import pytest


def make_series(days=200, growth=0.0, seed=0):
    """Hourly demand with daily and weekly patterns, growth and multiplicative noise."""
    index = pd.date_range("2023-01-02", periods=24 * days, freq="h")
    rng = np.random.default_rng(seed)
    daily = 1.2 + np.sin((index.hour - 8) / 24 * 2 * np.pi)
    weekend = np.where(index.day_of_week >= 5, 0.6, 1.0)
    trend = 1 + growth * np.arange(len(index)) / len(index)
    demand = 100 * daily * weekend * trend * rng.lognormal(sigma=0.1, size=len(index))
    return pd.DataFrame(
        {
            "demand": demand.round(),
            "holiday": 0,
            "temp": rng.normal(15, 5, len(index)),
            "humidity": 0.5,
            "wind": 0.2,
            "weather": 1,
        },
        index=index,
    )


@pytest.fixture(scope="session")
def data():
    return make_series()
