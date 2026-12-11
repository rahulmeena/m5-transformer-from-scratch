"""M5 weighted root mean squared scaled error across the 12 retail hierarchy levels."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .data import HORIZON, SERIES_KEY, read_table

LEVELS = [
    ["total"], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"],
    ["state_id", "cat_id"], ["state_id", "dept_id"], ["store_id", "cat_id"],
    ["store_id", "dept_id"], ["item_id"], ["state_id", "item_id"], SERIES_KEY,
]


def public_labels(archive, series):
    columns = [f"d_{d}" for d in range(1914, 1942)]
    truth = read_table(archive, "sales_test_validation.csv", usecols=SERIES_KEY + columns)
    truth = truth.set_index(SERIES_KEY, verify_integrity=True)
    return truth.loc[pd.MultiIndex.from_frame(series[SERIES_KEY]), columns].to_numpy()


def prices_by_week(archive, series):
    prices = read_table(archive, "sell_prices.csv", dtype={"sell_price": "float32"})
    weekly = prices.pivot(index=SERIES_KEY, columns="wm_yr_wk", values="sell_price")
    return weekly.loc[pd.MultiIndex.from_frame(series[SERIES_KEY])]


def recent_revenue(catalog, cutoff, weekly_prices):
    days = slice(cutoff - HORIZON, cutoff)
    counts = catalog.sales[:, days]
    weeks = catalog.calendar.wm_yr_wk.iloc[days]
    prices = weekly_prices.loc[:, weeks].to_numpy(dtype=float)
    if not np.isfinite(prices[counts > 0]).all():
        raise ValueError("A day with positive sales is missing its price")
    return np.sum(counts * np.nan_to_num(prices), axis=1)


def series_scales(nodes, history):
    """Mean squared daily change after each series first sells. Process nodes in chunks."""
    scales = np.zeros(nodes.shape[0])
    for start in range(0, len(scales), 256):
        grouped = nodes[start:start + 256] @ history
        first_sale = (grouped != 0).argmax(axis=1)
        periods = grouped.shape[1] - 1 - first_sale
        changes = np.diff(grouped, axis=1)
        changes[np.arange(changes.shape[1]) < first_sale[:, None]] = 0
        scale = np.zeros(len(grouped))
        np.divide(np.sum(changes**2, axis=1), periods, out=scale, where=periods > 0)
        scales[start:start + len(grouped)] = scale
    return scales


def wrmsse(series, history, actual, forecasts, *, revenue=None, public_weights=None):
    """Score each forecast. Supply trailing revenue for development or official public weights."""
    if (revenue is None) == (public_weights is None):
        raise ValueError("Supply exactly one source of weights")
    series = series.assign(total="Total")
    history = np.ascontiguousarray(history, dtype=float)
    errors = {}
    for name, forecast in forecasts.items():
        if forecast.shape != actual.shape or not np.isfinite(forecast).all():
            raise ValueError(f"Invalid forecast for {name}")
        errors[name] = forecast.astype(float) - actual
    by_level = {name: [] for name in forecasts}

    for level, columns in enumerate(LEVELS, start=1):
        keys = pd.MultiIndex.from_frame(series[columns])
        codes, labels = pd.factorize(keys, sort=True)
        nodes = csr_matrix((np.ones(len(series)), (codes, np.arange(len(series)))),
                           shape=(len(labels), len(series)))
        scales = series_scales(nodes, history)
        if public_weights is None:
            weights = nodes @ revenue
            # At early origins a newly selling item can have no defined scale yet.
            weights[scales == 0] = 0
            weights /= weights.sum()
        else:
            level_weights = public_weights.loc[public_weights.Level_id == f"Level{level}"]
            fields = ["Agg_Level_1", "Agg_Level_2"][:len(columns)]
            index = labels.get_level_values(0) if len(columns) == 1 else labels
            weights = level_weights.set_index(fields).weight.loc[index].to_numpy()
        if not np.isclose(weights.sum(), 1) or (weights < 0).any():
            raise ValueError(f"Invalid weights at level {level}")
        active = weights > 0
        if (scales[active] <= 0).any():
            raise ValueError(f"A positive-weight series has an undefined scale at level {level}")
        for name, error in errors.items():
            grouped = (nodes @ error)[active]
            mean_squared_error = np.mean(grouped**2, axis=1)
            rmsse = np.sqrt(mean_squared_error / scales[active])
            by_level[name].append(float(weights[active] @ rmsse))
    return {name: float(np.mean(scores)) for name, scores in by_level.items()}
