import numpy as np
import pandas as pd
import pytest

from demand import features


def test_future_values_never_reach_the_features(data):
    day = data.index[24 * 100]
    changed = data.copy()
    changed.loc[changed.index >= day, ["demand", "temp"]] = 9_999
    before, after = features.build(data), features.build(changed)
    hours = pd.date_range(day, periods=24, freq="h")
    pd.testing.assert_frame_equal(before.loc[: hours[-1]], after.loc[: hours[-1]])


def test_known_weather_is_the_only_exception(data):
    extra = set(features.build(data, known_weather=True)) - set(features.build(data))
    assert extra == set(features.WEATHER)


def test_level_is_the_mean_of_the_previous_28_days(data):
    level = features.level(data["demand"])
    row = 24 * 50 + 7
    expected = data["demand"].iloc[24 * 22 : 24 * 50].mean()
    assert level.iloc[row] == pytest.approx(expected)


def test_usable_rows_have_no_gaps(data):
    keep = features.usable(data.index)
    assert (~keep).sum() == 28 * 24
    assert not features.build(data)[keep].isna().any().any()


def test_lags_are_ratios_to_the_level(data):
    row = 24 * 60 + 5
    level = features.level(data["demand"]).iloc[row]
    built = features.build(data).iloc[row]
    assert built["lag_168"] == pytest.approx(data["demand"].iloc[row - 168] / level)
    weeks = [data["demand"].iloc[row - 168 * w] for w in range(1, 5)]
    assert built["same_hour_4w"] == pytest.approx(np.mean(weeks) / level)


def test_gaps_and_partial_days_are_rejected(data):
    with pytest.raises(ValueError, match="whole days"):
        features.build(data.iloc[1:])
    with pytest.raises(ValueError, match="whole days"):
        features.build(data.drop(data.index[100:124]))
