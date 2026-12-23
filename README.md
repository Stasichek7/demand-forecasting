# Day-ahead demand forecasting

[![tests](https://github.com/Stasichek7/demand-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/Stasichek7/demand-forecasting/actions/workflows/tests.yml)

Forecasts hourly bike rentals for the next day, with intervals that really contain the outcome as often as they claim. Everything is judged by replaying six months of daily operation.

![Two weeks of forecasts against actual rentals](docs/forecast.png)

The flat stretch on 29–30 October 2012 is Hurricane Sandy, which shut Washington down. No feature here could have announced it.

## Results

182 daily forecasts, July to December 2012, with 80% intervals. Models are refitted every 28 days on earlier data only.

| Model | MAE | WAPE | Coverage before / after calibration | Interval score |
|---|---|---|---|---|
| Same hour last week | 66.2 | 26.3% | 71% / 80% | 370 |
| LightGBM, raw demand | 48.1 | 19.1% | 70% / 80% | 252 |
| **LightGBM, demand relative to its level** | **44.8** | **17.8%** | 76% / 80% | **234** |
| The same with a perfect weather forecast | 38.7 | 15.4% | 73% / 80% | 190 |

MAE is in rentals per hour and WAPE is the total error as a share of total demand. The interval score is lower for intervals that are narrow and rarely missed.

- **Predicting demand relative to the last 28 days cuts MAE by 7%.** Rentals grew by 64% from 2011 to 2012, and trees cannot predict above what they saw in training.
- **Weather is worth another 14% at most.** The last row uses the actual weather of the day being forecast, which nobody has in advance, so it is an upper bound for adding a real weather forecast.
- **Calibration makes the intervals honest, not better.** Coverage goes from 76% to the promised 80%, while the interval score stays the same.

Details, including coverage by month, are in [`reports/backtest.json`](reports/backtest.json).

## How it works

1. `data.py` restores 165 hours that the source leaves out because nobody rented a bike. Without them every lag would point at the wrong hour.
2. `features.py` builds lags, calendar and yesterday's weather. Forecasts are issued at midnight for the whole day, so every input is at least a day old.
3. `models.py` trains one LightGBM model per quantile on `log(1 + demand / level)`.
4. `conformal.py` shifts the interval bounds by a quantile of recent errors. It also adapts that quantile when coverage drifts ([Gibbs and Candès, 2021](https://arxiv.org/abs/2106.00170)).
5. `backtest.py` steps through the days. It blanks out demand for the day being forecast before the model sees the table, so a leaking feature would produce gaps instead of flattering numbers.

## Run it

```bash
pip install -e ".[dev]"
demand download
demand backtest          # about a minute on one CPU core
demand forecast          # the day after the data ends
```

On a busy machine LightGBM can slow down badly from too many threads. `OMP_NUM_THREADS=1` avoids that.

## Limitations

- One city and one bike scheme. Many series at once would call for a shared model with series features.
- Coverage holds on average over time, not for every hour. Rush hours can be missed more often than nights.
- The forecast has no idea of closures, strikes or storms.
- LightGBM settings were picked once and not tuned, so there is probably some accuracy left on the table.

## Data

[Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), Hadi Fanaee-T, UCI Machine Learning Repository, CC BY 4.0.
