"""Forecasters. Each returns lower, median and upper quantiles for given rows."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from demand import features


@dataclass(frozen=True)
class LightGBMConfig:
    n_trees: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 40
    seed: int = 42


class SeasonalNaive:
    """Same hour last week; the spread comes from its own errors over the training data."""

    def __init__(self, coverage: float):
        self.tails = ((1 - coverage) / 2, (1 + coverage) / 2)

    def fit(self, data: pd.DataFrame) -> SeasonalNaive:
        error = data["demand"] - data["demand"].shift(168)
        by_hour = error.groupby(data.index.hour)
        self.low, self.high = (by_hour.quantile(q) for q in self.tails)
        return self

    def predict(self, data: pd.DataFrame, rows: pd.DatetimeIndex) -> np.ndarray:
        point = data["demand"].shift(168).loc[rows].to_numpy()
        hours = rows.hour
        return np.column_stack(
            [point + self.low.loc[hours].to_numpy(), point, point + self.high.loc[hours].to_numpy()]
        ).clip(min=0)


class QuantileLightGBM:
    """One gradient-boosted model per quantile, on demand relative to its recent level.

    Trees cannot extrapolate, so raw demand would be underestimated in a growing business.
    The log transform is monotone and therefore keeps quantiles valid.
    """

    def __init__(
        self,
        coverage: float,
        config: LightGBMConfig | None = None,
        *,
        relative: bool = True,
        known_weather: bool = False,
    ):
        self.quantiles = ((1 - coverage) / 2, 0.5, (1 + coverage) / 2)
        self.config = config or LightGBMConfig()
        self.relative = relative
        self.known_weather = known_weather

    def _scale(self, data: pd.DataFrame) -> pd.Series:
        level = features.level(data["demand"])
        return level if self.relative else pd.Series(1.0, index=level.index)

    def fit(self, data: pd.DataFrame) -> QuantileLightGBM:
        keep = features.usable(data.index)
        x = self._features(data)[keep]
        y = np.log1p((data["demand"] / self._scale(data))[keep])
        config = self.config
        self.models = [
            lgb.train(
                {
                    "objective": "quantile",
                    "alpha": quantile,
                    "learning_rate": config.learning_rate,
                    "num_leaves": config.num_leaves,
                    "min_data_in_leaf": config.min_data_in_leaf,
                    "feature_fraction": 0.8,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "seed": config.seed,
                    "deterministic": True,
                    "force_row_wise": True,
                    "verbosity": -1,
                },
                lgb.Dataset(x, y),
                num_boost_round=config.n_trees,
            )
            for quantile in self.quantiles
        ]
        return self

    def _features(self, data: pd.DataFrame) -> pd.DataFrame:
        x = features.build(data, known_weather=self.known_weather)
        if not self.relative:
            level = features.level(data["demand"])
            ratios = [c for c in x if c.startswith(("lag_", "same_hour", "yesterday"))]
            x[ratios] = x[ratios].mul(level, axis=0)
        return x

    def predict(self, data: pd.DataFrame, rows: pd.DatetimeIndex) -> np.ndarray:
        x = self._features(data).loc[rows]
        raw = np.column_stack([model.predict(x) for model in self.models])
        # Separately trained quantiles may cross.
        ordered = np.sort(np.expm1(raw), axis=1)
        return (ordered * self._scale(data).loc[rows].to_numpy()[:, None]).clip(min=0)
