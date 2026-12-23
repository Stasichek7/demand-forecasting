"""Features for day-ahead forecasts issued at midnight.

Every forecast covers the 24 hours of one day and may use only what was known when that
day began. All demand and weather inputs are therefore at least one full day old.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (24, 48, 168, 336)
LEVEL_DAYS = 28
WARMUP_DAYS = 28
WEATHER = ("temp", "humidity", "wind", "weather")


def level(demand: pd.Series) -> pd.Series:
    """Mean demand over the previous 28 full days, constant within a day."""
    daily = demand.resample("D").mean()
    known = daily.rolling(LEVEL_DAYS).mean().shift(1)
    return known.reindex(demand.index, method="ffill")


def build(data: pd.DataFrame, *, known_weather: bool = False) -> pd.DataFrame:
    """Feature table aligned with ``data`` (hourly, no gaps).

    ``known_weather`` adds the weather of the target hour itself. It is not available in
    practice and serves to measure how much a perfect weather forecast would be worth.
    """
    index = data.index
    if len(index) % 24 or index[0].hour or (np.diff(index) != np.timedelta64(1, "h")).any():
        raise ValueError("data must consist of whole days of consecutive hours")
    demand = data["demand"]
    base = level(demand)
    out = pd.DataFrame(index=index)
    out["hour"] = index.hour
    out["weekday"] = index.day_of_week
    out["month"] = index.month
    out["holiday"] = data["holiday"]
    out["day_off"] = ((index.day_of_week >= 5) | (data["holiday"] == 1)).astype(int)
    # Relative to the level, so patterns learned in a quiet year carry over to a busy one.
    for lag in LAGS:
        out[f"lag_{lag}"] = demand.shift(lag) / base
    same_hour = pd.concat([demand.shift(168 * week) for week in range(1, 5)], axis=1)
    out["same_hour_4w"] = same_hour.mean(axis=1) / base
    yesterday = demand.resample("D").mean().shift(1)
    out["yesterday"] = yesterday.reindex(index, method="ffill") / base
    for name in WEATHER:
        out[f"{name}_yesterday"] = data[name].shift(24)
        if known_weather:
            out[name] = data[name]
    return out


def usable(index: pd.DatetimeIndex) -> np.ndarray:
    """Rows after the warm-up, for which every lag and the level exist."""
    return np.asarray(index >= index[0] + pd.Timedelta(days=WARMUP_DAYS))
