"""Command line: download, backtest, forecast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from demand.backtest import backtest, summarise  # noqa: E402
from demand.data import download, load  # noqa: E402
from demand.models import QuantileLightGBM, SeasonalNaive  # noqa: E402

CALIBRATION_DAYS = 28


def run_backtest(args) -> None:
    """All models over the same days. The first 28 only warm up the interval calibration."""
    data = load(args.data)
    start = data.index[-1].normalize() - pd.Timedelta(days=args.days - 1)
    warm_start = start - pd.Timedelta(days=CALIBRATION_DAYS)
    history = data["demand"][data.index < start]
    coverage = args.coverage
    models = {
        "same hour last week": lambda: SeasonalNaive(coverage),
        "LightGBM, raw demand": lambda: QuantileLightGBM(coverage, relative=False),
        "LightGBM, relative demand": lambda: QuantileLightGBM(coverage),
        "LightGBM, relative, perfect weather": lambda: QuantileLightGBM(
            coverage, known_weather=True
        ),
    }
    report = {"start": str(start.date()), "days": args.days, "coverage": coverage, "models": {}}
    results = {}
    for name, make_model in models.items():
        result = backtest(data, make_model, start=warm_start, coverage=coverage)
        results[name] = result[result.index >= start]
        report["models"][name] = summarise(results[name], history, coverage)
        print(name, json.dumps({k: round(v, 3) for k, v in report["models"][name].items()}))
    main = results["LightGBM, relative demand"]
    inside = main["actual"].between(main["low"], main["high"])
    raw_inside = main["actual"].between(main["raw_low"], main["raw_high"])
    report["monthly_coverage"] = {
        str(month): {
            "raw": float(raw_inside[rows].mean()),
            "calibrated": float(inside[rows].mean()),
        }
        for month, rows in main.groupby(main.index.to_period("M")).groups.items()
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot(main, args.plot, coverage)


def plot(result: pd.DataFrame, path: Path, coverage: float, days: int = 14) -> None:
    shown = result.iloc[-24 * (days + 60) : -24 * 60] if len(result) > 24 * 74 else result
    figure, axis = plt.subplots(figsize=(10, 3.6))
    axis.fill_between(
        shown.index, shown["low"], shown["high"], color="#b9d0ee", label=f"{coverage:.0%} interval"
    )
    axis.plot(shown.index, shown["median"], color="#2a5db0", linewidth=1.3, label="Forecast")
    axis.plot(shown.index, shown["actual"], color="#222222", linewidth=0.9, label="Actual")
    axis.set_ylabel("Rentals per hour")
    axis.margins(x=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1))
    figure.autofmt_xdate()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run_forecast(args) -> None:
    """Forecast the day after the data ends, with intervals calibrated on recent weeks."""
    data = load(args.data)
    day = data.index[-1].normalize() + pd.Timedelta(days=1)
    hours = pd.date_range(day, periods=24, freq="h")
    future = pd.DataFrame(index=hours, columns=data.columns, dtype=float)
    future["holiday"] = int(args.holiday)
    table = forecast_day(data, future, args.coverage)
    print(table.round().astype(int).to_string())


def forecast_day(data: pd.DataFrame, future: pd.DataFrame, coverage: float) -> pd.DataFrame:
    """Calibrated forecast for the 24 hours in ``future``, which follow ``data`` directly."""
    extended = pd.concat([data, future])
    recent = future.index[0] - pd.Timedelta(days=CALIBRATION_DAYS)
    result = backtest(extended, lambda: QuantileLightGBM(coverage), start=recent, coverage=coverage)
    return result.loc[future.index, ["low", "median", "high"]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="demand", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hour.csv"))
    parser.add_argument("--coverage", type=float, default=0.8)
    commands = parser.add_subparsers(required=True)

    commands.add_parser("download").set_defaults(run=lambda args: download(args.data))

    command = commands.add_parser("backtest", help="compare models on the last days of data")
    command.add_argument("--days", type=int, default=182)
    command.add_argument("--report", type=Path, default=Path("reports/backtest.json"))
    command.add_argument("--plot", type=Path, default=Path("docs/forecast.png"))
    command.set_defaults(run=run_backtest)

    command = commands.add_parser("forecast", help="forecast the day after the data ends")
    command.add_argument("--holiday", action="store_true", help="the day is a public holiday")
    command.set_defaults(run=run_forecast)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
