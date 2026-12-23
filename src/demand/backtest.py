"""Rolling-origin backtest that replays daily operation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from demand import features
from demand.conformal import AdaptiveConformal


def backtest(
    data: pd.DataFrame,
    make_model: Callable[[], object],
    *,
    start: pd.Timestamp,
    coverage: float,
    refit_days: int = 28,
) -> pd.DataFrame:
    """Forecast every day from ``start`` on, one day at a time.

    The model is refitted every ``refit_days`` days on all data before that day. Demand
    from the forecast day onwards is blanked out before the model sees the table, so a
    leaking feature shows up as missing values instead of good results.
    """
    days = data.index[data.index >= start].normalize().unique()
    scale = features.level(data["demand"])
    calibrator = AdaptiveConformal(coverage)
    model, rows = None, []
    for number, day in enumerate(days):
        hours = pd.date_range(day, periods=24, freq="h")
        if number % refit_days == 0:
            model = make_model().fit(data[data.index < day])
        visible = data[data.index < day + pd.Timedelta(days=1)].copy()
        visible.loc[hours, "demand"] = np.nan
        low, median, high = model.predict(visible, hours).T
        day_scale = scale.loc[hours].to_numpy()
        calibrated_low, calibrated_high = calibrator.apply(low, high, day_scale)
        actual = data.loc[hours, "demand"].to_numpy()
        rows.append(
            pd.DataFrame(
                {
                    "actual": actual,
                    "median": median,
                    "raw_low": low,
                    "raw_high": high,
                    "low": calibrated_low,
                    "high": calibrated_high,
                },
                index=hours,
            )
        )
        calibrator.update(actual, low, high, day_scale)
    return pd.concat(rows)


def summarise(result: pd.DataFrame, history: pd.Series, coverage: float) -> dict[str, float]:
    """Point and interval metrics.

    MASE divides by the error of "same hour last week" on ``history``; below 1 is better
    than that rule. The interval score rewards narrow intervals and fines misses.
    """
    error = (result["actual"] - result["median"]).abs()
    naive = (history - history.shift(168)).abs().mean()
    summary = {
        "mae": float(error.mean()),
        "wape": float(error.sum() / result["actual"].sum()),
        "mase": float(error.mean() / naive),
        "bias": float((result["median"] - result["actual"]).mean()),
    }
    for name, low, high in (("raw", "raw_low", "raw_high"), ("calibrated", "low", "high")):
        inside = result["actual"].between(result[low], result[high])
        width = result[high] - result[low]
        miss = (result[low] - result["actual"]).clip(lower=0) + (
            result["actual"] - result[high]
        ).clip(lower=0)
        summary[f"{name}_coverage"] = float(inside.mean())
        summary[f"{name}_width"] = float(width.mean())
        summary[f"{name}_interval_score"] = float((width + 2 / (1 - coverage) * miss).mean())
    return summary
