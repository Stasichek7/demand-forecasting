"""UCI Bike Sharing: hourly rentals of a city bike scheme with weather, 2011-2012."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
COLUMNS = {
    "cnt": "demand",
    "holiday": "holiday",
    "temp": "temp",
    "hum": "humidity",
    "windspeed": "wind",
    "weathersit": "weather",
}


def download(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    path.write_bytes(archive.read("hour.csv"))


def load(path: Path) -> pd.DataFrame:
    """Hourly table without gaps.

    The source omits hours in which nobody rented a bike. They are real zeros, and
    leaving them out would shift every lag, so they are put back.
    """
    raw = pd.read_csv(path)
    index = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    table = raw[list(COLUMNS)].rename(columns=COLUMNS).set_index(pd.DatetimeIndex(index))
    if table.index.has_duplicates:
        raise ValueError("duplicate hours in the source file")
    first, last = table.index.min().normalize(), table.index.max().normalize()
    hours = pd.date_range(first, last + pd.Timedelta(hours=23), freq="h")
    full = table.reindex(hours)
    full["demand"] = full["demand"].fillna(0.0)
    context = [c for c in full if c != "demand"]
    full[context] = full[context].ffill().bfill()
    return full
