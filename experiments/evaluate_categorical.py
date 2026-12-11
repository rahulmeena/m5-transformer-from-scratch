"""Paired M5 backtest of categorical outputs on both existing encoder designs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from categorical_transformer import CalendarClassifier, CategoricalForecaster, OVERFLOW, count_cross_entropy
from evaluate_encoder import (BATCH, CUTS, DEST as POISSON, HISTORY_DAYS, HORIZON, LR, OUT,
                              SEED, STATES, calendar_features, catalog, hierarchy, score, training_schedule)
from poisson_encoder import CalendarEncoder

DEST = Path(__file__).resolve().parent / "categorical_results"
VARIANTS = {"calendar_1": 1, "calendar_2": 2, "original_2": 2}


def teaching_inputs(history, calendar):
    """Reproduce the original six-class model's inputs from the shared data loader."""
    weekday, first_event, second_event, snap = calendar[:, -HORIZON:].unbind(-1)
    weekday = F.one_hot(weekday, 7)
    event = (first_event != 0) | (second_event != 0)
    lead = torch.arange(1, HORIZON+1, device=calendar.device) / HORIZON
    features = torch.cat((lead.expand(len(history), -1).unsqueeze(-1), weekday,
                          event.unsqueeze(-1), snap.unsqueeze(-1)), dim=-1).float()
    return history.reshape(-1, 52, 7), features


def tail_values(history, schedule):
    """Each series' mean on distinct sampled training target days selling 5+ units."""
    series, origin = schedule.T
    if origin.min() < 0 or origin.max() + HORIZON > history.shape[1]:
        raise ValueError("Sampled target outside historical sales")
    dates = origin[:, None] + np.arange(HORIZON)
    # A day can be targeted by overlapping windows. Count its actual units once.
    observed = np.zeros(history.shape, dtype=bool)
    observed[series[:, None], dates] = True
    observed &= history >= OVERFLOW
    n = observed.sum(axis=1)
    total = np.sum(history, where=observed, axis=1, dtype=np.float64)
    units = np.full(len(history), float(OVERFLOW), dtype=np.float32)
    np.divide(total, n, out=units, where=n>0)
    return units, int((n == 0).sum())


def fingerprint(parameters):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in parameters)).hexdigest()


def fit(variant, history, states, calendar, codes, schedule, reference, device):
    heads = VARIANTS[variant]
    torch.manual_seed(SEED)
    if variant == "original_2":
        model = CategoricalForecaster(heads=heads)
    else:
        # Verify the archived comparison's seed and every shared starting parameter.
        poisson = CalendarEncoder(len(codes), heads)
        assert fingerprint(poisson.parameters()) == reference["initialization_sha256"]
        torch.manual_seed(SEED)
        model = CalendarClassifier(len(codes), heads)
        for name, value in model.named_parameters():
            if not name.startswith("sales_head."):
                assert torch.equal(value, poisson.get_parameter(name))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    known = torch.as_tensor(np.ascontiguousarray(history), device=device, dtype=torch.float32)
    states = torch.as_tensor(states, device=device)
    calendar = torch.as_tensor(calendar, device=device)
    offsets = torch.arange(-HISTORY_DAYS, HORIZON, device=device)

    def logits(rows, origins):
        dates = origins[:, None] + offsets
        sales = known[rows[:, None], dates[:, :HISTORY_DAYS]]
        features = calendar[states[rows, None], dates]
        if variant == "original_2":
            return model(*teaching_inputs(sales, features))
        return model(sales, features)

    for batch in torch.as_tensor(schedule, device=device).split(BATCH):
        rows, origins = batch.unbind(1)
        classes = logits(rows, origins)
        units = known[rows[:, None], origins[:, None] + offsets[HISTORY_DAYS:]].long()
        loss = count_cross_entropy(classes, units)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logp = torch.cat([logits(rows, torch.full_like(rows, history.shape[1])).log_softmax(-1).cpu()
                          for rows in torch.arange(len(states), device=device).split(BATCH)]).numpy()
    assert logp.shape == (len(states), HORIZON, OVERFLOW+1) and np.isfinite(logp).all()
    checkpoint = DEST / f"cut{history.shape[1]}_{variant}.pt"
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(dict(weights=model.cpu().state_dict(), event_codes=codes, variant=variant), tmp)
    tmp.replace(checkpoint)
    return logp


def write_report(summary, sales):
    means = summary["mean_wrmsse"]
    windows = summary["windows"]
    names = {"weekday": "Four-week weekday average", "poisson_1": "Calendar encoder, Poisson, 1 head",
             "calendar_1": "Calendar encoder, cross-entropy, 1 head", "poisson_2": "Calendar encoder, Poisson, 2 heads",
             "calendar_2": "Calendar encoder, cross-entropy, 2 heads", "original_2": "Original teaching encoder, cross-entropy, 2 heads"}
    def score_in(row, key):
        return row["wrmsse"][key] if key in VARIANTS else row[key]
    lines = ["# M5 categorical cross-entropy backtest", "",
             "Daily outcomes were 0, 1, 2, 3, 4 and 5+ units. All forecasts cover 30,490 item–store series for 28 days at each of 13 consecutive cutoffs. Overall WRMSSE is the unweighted mean of the 13 full-hierarchy scores. Lower is better.", "",
             "| Forecast | Mean WRMSSE | Windows beating weekday average |", "|---|---:|---:|"]
    for key, label in names.items():
        wins = sum(score_in(row, key) < row["weekday"] for row in windows)
        lines.append(f"| {label} | {means[key]:.6f} | {wins if key != 'weekday' else '—'} |")
    lines.extend(["", "## Controlled comparison", ""])
    for key in ("calendar_1", "calendar_2"):
        h = VARIANTS[key]
        base = means[f"poisson_{h}"]
        lines.append(f"- With {h} head(s), the categorical output changed mean WRMSSE by {means[key]-base:+.6f} and beat the matched Poisson output on {summary['paired_wins_vs_poisson'][key]} of 13 cutoffs.")
    lines.extend(["", "Each fit used the same ordered 121,960 training examples, 953 AdamW updates, learning rate 0.001 and seed 7 as the original Poisson run. In the matched calendar models all starting encoder parameters were checked against the archived initialization. The output changed from one positive mean to six logits per forecast day. The original two-head teaching encoder was separately refitted under the same budget and uses its original weekly tokens and calendar inputs.", "",
                  "## Converting probabilities into units", "",
                  "For each series, use the mean sales count on its distinct sampled training-target dates with at least five sales. Use five if there were none. Multiply each class probability by its unit value and add the six contributions. All conversion values are fixed at the fold cutoff. This tests the categorical objective, its output layer, and its conversion to expected units together.", ""])
    actual = np.concatenate([sales[:, c:c+HORIZON] for c in CUTS], axis=1)
    top = actual >= OVERFLOW
    lines.append(f"Across the validation windows, the top class covered {top.mean():.2%} of item–store days and {actual[top].sum()/actual.sum():.2%} of units sold. A date-specific change in expected units conditional on reaching 5+ is beyond this six-class decoder.")
    lines.extend(["", "## By forecast window", "", "| Forecast start | " + " | ".join(names.values()) + " |",
                  "|---|" + "---:|"*len(names)])
    for row in windows:
        lines.append("| " + row["first_forecast_date"] + " | " + " | ".join(f"{score_in(row, k):.6f}" for k in names) + " |")
    lines.extend(["", "These are rolling development scores under one training seed. Each fold manifest records the last training target date, the hash of the ordered examples, and the number of series using the 5-unit fallback.", "",
                  "[Training and scoring code](../evaluate_categorical.py) · [Results and fold details](results.json) · [Poisson reference](../poisson_results/REPORT.md)"])
    (DEST/"REPORT.md").write_text("\n".join(lines)+"\n")


def run():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta, sales, calendar = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    archived = json.loads((POISSON/"results.json").read_text())
    reference = {r["cutoff"]: r for r in archived["windows"]}
    assert set(CUTS) == set(reference) and (states >= 0).all()
    results = []
    for cut in CUTS:
        ref = reference[cut]
        schedule = training_schedule(cut, len(meta))
        assert hashlib.sha256(schedule.tobytes()).hexdigest() == ref["schedule_sha256"]
        assert ref["updates"] == (len(schedule)+BATCH-1)//BATCH
        assert ref["learning_rate"] == LR and ref["batch_size"] == BATCH and ref["seed"] == SEED
        saved = DEST / f"cut{cut}.json"
        if saved.is_file():
            results.append(json.loads(saved.read_text()))
            continue
        history = sales[:, :cut]
        features, codes = calendar_features(calendar, cut)
        tail, fallback_series = tail_values(history, schedule)
        logp = {name: fit(name, history, states, features, codes, schedule, ref, device) for name in VARIANTS}
        forecasts = {}
        for name, values in logp.items():
            prob = np.exp(values)
            np.testing.assert_allclose(prob.sum(-1), 1., rtol=1e-5)
            forecasts[name] = prob[..., :OVERFLOW] @ np.arange(OVERFLOW, dtype=np.float32) + prob[..., OVERFLOW] * tail[:, None]
        # Only here do we open the fold's 28 future sales for scoring.
        actual = sales[:, cut:cut+HORIZON]
        truth = np.load(OUT / "metric" / f"truth_{cut}.npy")
        weights = np.load(OUT / "metric" / f"weights_{cut}.npy")
        np.testing.assert_array_equal(nodes @ actual.astype(float), truth)
        observed_class = np.minimum(actual, OVERFLOW)[..., None]
        scores = {name: score(pred, nodes, truth, weights) for name, pred in forecasts.items()}
        ce = {name: float(-np.take_along_axis(lp, observed_class, axis=-1).mean(dtype=np.float64)) for name,lp in logp.items()}
        row = dict(cutoff=cut, first_forecast_date=ref["first_forecast_date"], wrmsse=scores, categorical_nll=ce,
                   weekday=ref["scores"]["weekday"], poisson_1=ref["scores"]["1"], poisson_2=ref["scores"]["2"],
                   fallback_series=fallback_series, examples=len(schedule), batch_size=BATCH, updates=ref["updates"],
                   learning_rate=LR, seed=SEED, schedule_sha256=ref["schedule_sha256"],
                   last_training_target_day=int(schedule[:,1].max())+HORIZON, device=device)
        tmp=saved.with_suffix(".tmp")
        tmp.write_text(json.dumps(row,indent=2))
        tmp.replace(saved)
        results.append(row)
        print(cut, scores, flush=True)
    def avg(values):
        return float(np.mean(values))
    means = {name: avg([r["wrmsse"][name] for r in results]) for name in VARIANTS}
    means.update({name: avg([r[name] for r in results]) for name in ("weekday","poisson_1","poisson_2")})
    weekday_wins={k:sum(r["wrmsse"][k] < r["weekday"] for r in results) for k in VARIANTS}
    poisson_wins={k:sum(r["wrmsse"][k] < r[f"poisson_{VARIANTS[k]}"] for r in results) for k in ("calendar_1","calendar_2")}
    data=dict(mean_wrmsse=means, wins_vs_weekday=weekday_wins, paired_wins_vs_poisson=poisson_wins, windows=results)
    (DEST/"results.json").write_text(json.dumps(data,indent=2))
    write_report(data, sales)
    print(json.dumps({k:v for k,v in data.items() if k!="windows"}))


if __name__ == "__main__":
    run()
