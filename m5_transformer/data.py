"""Build the same 364-day history and 28-day calendar at training and forecast time."""
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

HISTORY = 364
HORIZON = 28
PUBLIC_CUTOFF = 1913  # Number of observed days, including 2016-04-24.
DEV_CUTOFFS = tuple(range(PUBLIC_CUTOFF - 13 * HORIZON, PUBLIC_CUTOFF, HORIZON))
STATES = ("CA", "TX", "WI")
SERIES_KEY = ["item_id", "store_id"]


def read_table(archive: Path, filename: str, **options):
    with ZipFile(archive) as files, files.open(filename) as stream:
        return pd.read_csv(stream, **options)


@dataclass
class Catalog:
    series: pd.DataFrame
    sales: np.ndarray
    calendar: pd.DataFrame

    @classmethod
    def load(cls, archive):
        day_columns = [f"d_{day}" for day in range(1, PUBLIC_CUTOFF + 1)]
        table = read_table(archive, "sales_train_validation.csv",
                           dtype=dict.fromkeys(day_columns, "int16"))
        series = table.drop(columns=day_columns)
        sales = np.ascontiguousarray(table[day_columns].to_numpy())
        calendar = read_table(archive, "calendar.csv", parse_dates=["date"])
        if sales.shape != (30490, PUBLIC_CUTOFF) or series.duplicated(SERIES_KEY).any():
            raise ValueError("Expected the 30,490 unique M5 item–store series")
        expected = pd.date_range("2011-01-29", periods=len(calendar))
        if not expected.equals(pd.DatetimeIndex(calendar.date)):
            raise ValueError("The calendar must be in consecutive M5 day order")
        return cls(series, sales, calendar)


def calendar_features(calendar, cutoff):
    """Make a [state, day, feature] array through the last known forecast date."""
    dates = calendar.iloc[:cutoff + HORIZON]
    names = dates[["event_name_1", "event_name_2"]].fillna("")
    events = sorted(set(names.to_numpy().ravel()) - {""})
    codes = {"": 0, **{name: i + 1 for i, name in enumerate(events)}}
    features = [np.column_stack((dates.date.dt.weekday, names.event_name_1.map(codes),
                                 names.event_name_2.map(codes), dates["snap_" + state]))
                for state in STATES]
    return np.asarray(features, dtype=np.int64), codes


def training_schedule(cutoff, series_count, seed=7):
    """One origin per series in each chronological quarter of eligible weekly origins."""
    eligible = np.arange(cutoff - HORIZON, HISTORY - 1, -7)[::-1]
    if len(eligible) < 4:
        raise ValueError("Need at least four eligible weekly training origins")
    rng = np.random.default_rng(seed)
    origins = np.concatenate([rng.choice(quarter, series_count)
                              for quarter in np.array_split(eligible, 4)])
    rows = np.tile(np.arange(series_count), 4)
    order = rng.permutation(len(rows))
    return np.column_stack((rows[order], origins[order])).astype(np.int64)


class FoldData:
    """Only sales available at the cutoff can be gathered by this loader."""

    def __init__(self, catalog, cutoff, device="cpu"):
        if not HISTORY <= cutoff <= catalog.sales.shape[1]:
            raise ValueError("Cutoff outside observed sales history")
        self.cutoff = cutoff
        features, self.event_codes = calendar_features(catalog.calendar, cutoff)
        if features.shape[1] != cutoff + HORIZON:
            raise ValueError("Missing dates in the forecast calendar")
        states = pd.Categorical(catalog.series.state_id, categories=STATES).codes.astype("int64")
        if (states < 0).any():
            raise ValueError("Unknown state for SNAP calendar")
        self.states = torch.as_tensor(states, device=device)
        self.sales = torch.as_tensor(np.ascontiguousarray(catalog.sales[:, :cutoff]),
                                     dtype=torch.float32, device=device)
        self.calendar = torch.as_tensor(features, device=device)
        self.offsets = torch.arange(-HISTORY, HORIZON, device=device)

    def inputs(self, rows, origins):
        """For origin t, read sales [t-364, t) and known calendar [t-364, t+28)."""
        dates = origins[:, None] + self.offsets
        history = self.sales[rows[:, None], dates[:, :HISTORY]]
        calendar = self.calendar[self.states[rows, None], dates]
        return history, calendar

    def training_batch(self, rows, origins):
        history, calendar = self.inputs(rows, origins)
        target_days = origins[:, None] + self.offsets[HISTORY:]
        counts = self.sales[rows[:, None], target_days].long()
        return history, calendar, counts


def weekday_baseline(history):
    """One average for each weekday, repeated for the four forecast weeks."""
    weeks = history[:, -28:].reshape(len(history), 4, 7)
    return np.tile(weeks.mean(axis=1), (1, 4))
