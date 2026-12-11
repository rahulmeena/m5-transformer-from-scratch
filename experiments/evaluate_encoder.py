"""Fit two paired Poisson encoders and score all 13 M5 development windows."""
import hashlib
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data_loader import ARCHIVE, HORIZON, HISTORY_DAYS, weekday_baseline
from poisson_encoder import CalendarEncoder

HERE = Path(__file__).resolve().parent
from scoring_cache import CUTS, OUT, hierarchy

DEST = HERE / "poisson_results"
BATCH = 128
SEED = 7
ORIGINS_PER_SERIES = 4
LR = 0.001
STATES = ["CA", "TX", "WI"]


def catalog():
    days = [f"d_{n}" for n in range(1, max(CUTS) + HORIZON + 1)]
    with ZipFile(ARCHIVE) as archive:
        with archive.open("sales_train_validation.csv") as stream:
            table = pd.read_csv(stream, dtype=dict.fromkeys(days, "int16"))
        with archive.open("calendar.csv") as stream:
            calendar = pd.read_csv(stream, parse_dates=["date"])
    meta = table.drop(columns=days)
    counts = table[days].to_numpy(dtype=np.int16)
    assert counts.shape == (30490, 1913) and not meta.duplicated(["item_id", "store_id"]).any()
    assert pd.DatetimeIndex(calendar.date).equals(pd.date_range("2011-01-29", periods=len(calendar)))
    return meta, counts, calendar


def calendar_features(calendar, cutoff):
    dates = calendar.iloc[:cutoff + HORIZON]
    names = dates[["event_name_1", "event_name_2"]].fillna("")
    event_names = sorted(set(names.to_numpy().ravel()) - {""})
    codes = {"": 0, **{name: i + 1 for i, name in enumerate(event_names)}}
    features = [np.column_stack((dates.date.dt.weekday, names.event_name_1.map(codes),
                                 names.event_name_2.map(codes), dates["snap_" + state])) for state in STATES]
    return np.asarray(features, dtype=np.int64), codes


def training_schedule(cutoff, n_series):
    """Sample each series once per chronological quarter of eligible weekly origins."""
    eligible = np.arange(cutoff - HORIZON, HISTORY_DAYS - 1, -7)[::-1]
    rng = np.random.default_rng(SEED)
    origins = np.concatenate([rng.choice(block, n_series) for block in np.array_split(eligible, ORIGINS_PER_SERIES)])
    rows = np.tile(np.arange(n_series), ORIGINS_PER_SERIES)
    order = rng.permutation(len(rows))
    schedule = np.column_stack((rows[order], origins[order])).astype(np.int64)
    assert origins.min() >= HISTORY_DAYS and origins.max() + HORIZON <= cutoff
    assert np.all(np.bincount(rows) == ORIGINS_PER_SERIES)
    return schedule


def fit(train_sales, states, calendar, codes, schedule, heads, device):
    """Only sales through this fold's origin are supplied to either fit."""
    cutoff = train_sales.shape[1]
    torch.manual_seed(SEED)
    model = CalendarEncoder(len(codes), heads=heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    initial_hash = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    known = torch.as_tensor(np.ascontiguousarray(train_sales), device=device, dtype=torch.float32)
    states = torch.as_tensor(states, device=device)
    calendar = torch.as_tensor(calendar, device=device)
    offsets = torch.arange(-HISTORY_DAYS, HORIZON, device=device)
    assert calendar.shape[1] == cutoff + HORIZON and schedule[:, 1].max() + HORIZON <= cutoff

    def inputs(rows, origins):
        dates = origins[:, None] + offsets
        history = known[rows[:, None], dates[:, :HISTORY_DAYS]]
        return history, calendar[states[rows, None], dates]

    for batch in torch.as_tensor(schedule, device=device).split(BATCH):
        rows, origins = batch.unbind(1)
        mu = model(*inputs(rows, origins))
        actual = known[rows[:, None], origins[:, None] + offsets[HISTORY_DAYS:]]
        loss = F.poisson_nll_loss(mu, actual, log_input=False)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        outputs = [model(*inputs(rows, torch.full_like(rows, cutoff))).cpu().numpy()
                   for rows in torch.arange(len(states), device=device).split(BATCH)]
    forecasts = np.concatenate(outputs)
    assert forecasts.shape == (len(states), 28) and np.isfinite(forecasts).all() and (forecasts >= 0).all()
    checkpoint = DEST / f"cut{cutoff}_heads{heads}.pt"
    tmp = checkpoint.with_suffix(".tmp")
    torch.save({"state_dict": model.cpu().state_dict(), "heads": heads, "event_codes": codes, "cutoff": cutoff}, tmp)
    tmp.replace(checkpoint)
    return forecasts, initial_hash


def score(forecast, nodes, truth, weights):
    residual = nodes @ forecast - truth
    return float(np.sqrt(np.mean(residual**2, axis=1)) @ weights)


def run():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta, counts, cal = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    assert (states >= 0).all()
    result = []
    for cutoff in CUTS:
        saved = DEST / f"cut{cutoff}.json"
        if saved.exists():
            result.append(json.loads(saved.read_text()))
            continue
        started = monotonic()
        history = counts[:, :cutoff]
        schedule = training_schedule(cutoff, len(meta))
        features, codes = calendar_features(cal, cutoff)
        predictions = {"weekday": weekday_baseline(history[:, -28:].reshape(-1, 4, 7))}
        seeds = []
        for heads in (1, 2):
            predictions[str(heads)], fingerprint = fit(history, states, features, codes, schedule, heads, device)
            seeds.append(fingerprint)
        assert seeds[0] == seeds[1]
        # Labels are accessed only after all three forecast matrices are complete.
        truth = np.load(OUT / "metric" / f"truth_{cutoff}.npy")
        weights = np.load(OUT / "metric" / f"weights_{cutoff}.npy")
        np.testing.assert_array_equal(truth, nodes @ counts[:, cutoff:cutoff+HORIZON].astype(float))
        scores = {k: score(v, nodes, truth, weights) for k, v in predictions.items()}
        row = dict(cutoff=cutoff, first_forecast_date=cal.date.iloc[cutoff].date().isoformat(),
                   scores=scores, examples=len(schedule), updates=(len(schedule)+BATCH-1)//BATCH,
                   last_training_target_day=int(schedule[:, 1].max())+HORIZON,
                   schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),
                   initialization_sha256=seeds[0], seed=SEED, batch_size=BATCH, learning_rate=LR,
                   origins_per_series=ORIGINS_PER_SERIES, device=device, seconds=round(monotonic()-started, 2))
        tmp = saved.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, indent=2))
        tmp.replace(saved)
        result.append(row)
        print(cutoff, scores, row["seconds"], flush=True)
    means = {k: float(np.mean([r["scores"][k] for r in result])) for k in ("weekday", "1", "2")}
    summary = dict(means=means, two_beats_one=sum(r["scores"]["2"]<r["scores"]["1"] for r in result),
                   one_beats_weekday=sum(r["scores"]["1"]<r["scores"]["weekday"] for r in result),
                   two_beats_weekday=sum(r["scores"]["2"]<r["scores"]["weekday"] for r in result), windows=result)
    (DEST / "results.json").write_text(json.dumps(summary, indent=2))
    print("means", means, flush=True)


if __name__ == "__main__":
    run()
