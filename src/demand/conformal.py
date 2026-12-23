"""Interval calibration on past forecast errors."""

from __future__ import annotations

import numpy as np


class AdaptiveConformal:
    """Conformalized quantile regression with an adaptive level (Gibbs and Candes, 2021).

    Each interval is widened, or narrowed, by a quantile of recent errors measured outside
    the interval. When coverage slips the quantile moves up, and back down once it recovers.
    Errors are expressed relative to the demand level, so quiet nights and busy
    afternoons share one correction.
    """

    def __init__(self, coverage: float, *, window: int = 28 * 24, rate: float = 0.02):
        self.target = coverage
        self.rate = rate
        self.window = window
        self.level = coverage
        self.scores: list[float] = []

    @property
    def offset(self) -> float:
        if not self.scores:
            return 0.0
        n = len(self.scores)
        rank = min(1.0, max(0.0, self.level) * (n + 1) / n)
        return float(np.quantile(self.scores, rank, method="higher"))

    def apply(self, low: np.ndarray, high: np.ndarray, scale: np.ndarray):
        margin = self.offset * scale
        low, high = np.maximum(low - margin, 0), high + margin
        # A strong negative offset could turn an interval inside out.
        middle = (low + high) / 2
        return np.minimum(low, middle), np.maximum(high, middle)

    def update(self, actual, low, high, scale) -> None:
        """Learn from a finished day. ``low`` and ``high`` are the uncalibrated bounds."""
        adjusted_low, adjusted_high = self.apply(low, high, scale)
        covered = np.mean((actual >= adjusted_low) & (actual <= adjusted_high))
        self.level = float(np.clip(self.level + self.rate * (self.target - covered), 0.0, 1.0))
        self.scores.extend((np.maximum(low - actual, actual - high) / scale).tolist())
        self.scores = self.scores[-self.window :]
