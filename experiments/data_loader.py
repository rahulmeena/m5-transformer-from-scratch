"""Lesson 1: one dated M5 training example and a matching-weekday forecast."""
import argparse
import csv
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "m5.zip"
HISTORY_DAYS = 52 * 7
HORIZON = 28


def load_series(archive_path, item_id, store_id):
    """Read one sales series and the calendar for its state."""
    with ZipFile(archive_path) as archive:
        with archive.open("calendar.csv") as stream:
            calendar = pd.read_csv(stream, parse_dates=["date"]).set_index("date")
        with archive.open("sales_train_validation.csv") as stream:
            reader = csv.DictReader(TextIOWrapper(stream, encoding="utf-8-sig"))
            row = next((r for r in reader if r["item_id"] == item_id and r["store_id"] == store_id), None)
    if row is None:
        raise ValueError(f"No sales series for {item_id} at {store_id}")

    # In the local archive, the first calendar date is d_1. The official calendar
    # also carries explicit d_1, d_2, ... labels. Check either representation.
    dates = pd.date_range("2011-01-29", periods=len(calendar), freq="D")
    if not calendar.index.equals(dates):
        raise ValueError("Expected one consecutive calendar row per M5 day")
    if "d" in calendar and calendar["d"].tolist() != [f"d_{i+1}" for i in range(len(dates))]:
        raise ValueError("Calendar day labels do not match their dates")
    n_days = sum(column.startswith("d_") for column in row)
    counts = [int(row[f"d_{i+1}"]) for i in range(n_days)]
    sales = pd.Series(counts, index=dates[:n_days], dtype="int32", name="units")

    state = row["state_id"]
    calendar_inputs = pd.DataFrame(index=dates)
    calendar_inputs["weekday_mon0"] = dates.dayofweek
    calendar_inputs["has_event"] = calendar[["event_name_1", "event_name_2"]].notna().any(axis=1).astype(int)
    calendar_inputs["snap"] = calendar[f"snap_{state}"]
    return sales, calendar_inputs


@dataclass
class TrainingExample:
    history: pd.Series
    future_calendar: pd.DataFrame
    targets: pd.Series

    @property
    def weekly_tokens(self):
        # Row 0 holds the oldest seven days. Row 51 holds the most recent seven.
        return self.history.to_numpy().reshape(52, 7)


def make_example(sales, calendar_inputs, cutoff):
    """Use cutoff as the last observed day. Day 1 of the forecast is cutoff + 1."""
    cutoff = pd.Timestamp(cutoff)
    past = pd.date_range(end=cutoff, periods=HISTORY_DAYS, freq="D")
    future = pd.date_range(start=cutoff + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    if not past.isin(sales.index).all():
        raise ValueError("This cutoff needs 364 observed history days")
    if not future.isin(sales.index).all():
        raise ValueError("This training example needs 28 observed target days")
    calendar = calendar_inputs.loc[future].copy()
    calendar.insert(0, "lead_day", np.arange(1, HORIZON + 1))
    return TrainingExample(sales.loc[past], calendar, sales.loc[future])


def weekday_baseline(weekly_tokens):
    """Average the four most recent observations for each weekday."""
    last_four_weeks = weekly_tokens[..., -4:, :]
    one_week = last_four_weeks.mean(axis=-2)
    return np.concatenate([one_week] * (HORIZON // 7), axis=-1)


def show_example(example):
    history, targets = example.history, example.targets
    tokens = example.weekly_tokens
    weekdays = history.index[:7].strftime("%a")
    week_starts = history.index[::7].strftime("%Y-%m-%d")
    print(f"1. History: {history.index[0].date()} through {history.index[-1].date()} ({len(history)} days)")
    print(f"2. Raw weekly tokens: {tokens.shape} (rows run oldest to newest)")
    print(pd.DataFrame(tokens, index=week_starts, columns=weekdays).to_string())

    forecast = weekday_baseline(tokens)
    print(f"\n3. Baseline: the last four {weekdays[0]} counts are {tokens[-4:, 0].tolist()}.")
    print("One forecast week:", forecast[:7].tolist())
    print(f"\n4. Known future calendar: {example.future_calendar.shape}. First three dates:")
    print(example.future_calendar.head(3).to_string())
    print(f"\n5. Actual targets: {targets.shape}. Each printed row is seven successive target days.")
    print(pd.DataFrame(targets.to_numpy().reshape(4, 7),
                       index=targets.index[::7].strftime("%Y-%m-%d"), columns=weekdays).to_string())
    error = np.abs(forecast - targets.to_numpy())
    print(f"28-day forecast total: {forecast.sum():g}; actual total: {targets.sum()}.")
    print(f"Mean absolute error for this one example: {error.mean():.4f} units per day.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item", default="HOBBIES_1_001")
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--cutoff", default="2015-01-04")
    args = parser.parse_args()
    sales, calendar_inputs = load_series(ARCHIVE, args.item, args.store)
    print(f"{args.item} at {args.store}\n")
    show_example(make_example(sales, calendar_inputs, args.cutoff))
