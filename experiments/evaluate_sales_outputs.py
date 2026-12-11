"""Test sales output heads on the unchanged two-head full-calendar decoder."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from decoder_models import CategoricalDecoder
from evaluate_calendar_mask import DEST as MASK_RESULTS, expected_units, save_json
from evaluate_categorical import (
    BATCH, CUTS, HISTORY_DAYS, HORIZON, LR, OUT, SEED, STATES, calendar_features,
    catalog, hierarchy, score, tail_values, training_schedule,
)
from evaluate_decoders import fit_initialized

DEST = Path(__file__).resolve().parent / "sales_output_results"
# Ordered counts from each bin's inclusive lower bound. The last bin is open-ended.
LOWER = np.array([*range(11), 11, 21, 31, 51, 101], dtype=np.int64)
LOOKUP = np.searchsorted(LOWER, np.arange(LOWER[-1] + 1), side="right") - 1
ERROR_LOWER = np.array([0, 1, 5, 11, 51, 101])
TAIL_THRESHOLDS = {"learned_tail": 5, "learned_tail_20": 20}
OUTPUT_SIZES = {"six_classes": 6, "wide_bins": len(LOWER), "mse": 1, "tweedie": 1,
                **{name: threshold + 2 for name, threshold in TAIL_THRESHOLDS.items()}}


def output_model(events, name, heads=2):
    """Construct an architecture for training or restoring a saved checkpoint."""
    size = OUTPUT_SIZES[name]
    model = CategoricalDecoder(events, True, False, heads=heads, full_calendar_attention=True)
    if name == "six_classes":
        return model
    if name in TAIL_THRESHOLDS:
        # Match the archived five-unit readout for all classes with shared meanings.
        original = nn.Linear(32, 7)
        with torch.no_grad():
            original.weight[:6].copy_(model.sales_head.weight)
            original.bias[:6].copy_(model.sales_head.bias)
        model.sales_head = original
        if size == 7:
            return model
        linear = nn.Linear(32, size)
        with torch.no_grad():
            for rows in (slice(0, 5), slice(-2, None)):
                linear.weight[rows].copy_(original.weight[rows])
                linear.bias[rows].copy_(original.bias[rows])
    else:
        linear = nn.Linear(32, size)
    model.sales_head = nn.Sequential(linear, nn.Softplus()) if size == 1 else linear
    return model


def mse_loss(prediction, target):
    return F.mse_loss(prediction.squeeze(-1), target.float())


def tweedie_loss(prediction, target):
    """Half the p=1.5 deviance, omitting the term independent of the forecast."""
    root = prediction.squeeze(-1).clamp_min(1e-8).sqrt()
    return (2 * (root + target / root)).mean()


def tail_rate(output):
    return F.softplus(output[..., -1]).clamp_min(1e-8)


def joint_loss(output, counts):
    """Class NLL plus conditional Poisson NLL for units above the tail threshold."""
    threshold = output.shape[-1] - 2
    classification = F.cross_entropy(output[..., :-1].reshape(-1, threshold + 1),
                                     counts.clamp_max(threshold).flatten())
    rate = tail_rate(output)
    excess = (counts - threshold).clamp_min(0)
    conditional = torch.where(counts >= threshold, rate - excess * rate.log(), 0.)
    return classification + conditional.mean()


def learned_tail_units(output):
    output = torch.from_numpy(output)
    threshold = output.shape[-1] - 2
    probabilities = output[..., :-1].softmax(-1)
    small = probabilities[..., :threshold] @ torch.arange(threshold, dtype=output.dtype)
    return (small + probabilities[..., -1] * (threshold + tail_rate(output))).numpy()


def bin_representatives(history, schedule):
    """Estimate each bin's mean from unique training targets for each series."""
    series, origin = schedule.T
    seen = np.zeros(history.shape, dtype=bool)
    seen[series[:, None], origin[:, None] + np.arange(HORIZON)] = True
    row, day = np.nonzero(seen)
    counts = history[row, day]
    keys = row * len(LOWER) + LOOKUP[counts.clip(max=LOWER[-1])]
    size = len(history) * len(LOWER)
    freq = np.bincount(keys, minlength=size).reshape(len(history), -1)
    units = np.bincount(keys, weights=counts, minlength=size).reshape(freq.shape)
    values = np.tile(LOWER.astype(np.float32), (len(history), 1))
    np.divide(units, freq, out=values, where=freq > 0)
    return values


def control_forecast(history, states, calendar, codes, tail, device):
    cut = history.shape[1]
    saved = torch.load(MASK_RESULTS / f"cut{cut}_encdec_full_calendar.pt", map_location="cpu")
    assert saved["cutoff"] == cut and saved["codes"] == codes
    model = output_model(len(codes), "six_classes").to(device)
    model.load_state_dict(saved["weights"])
    model.eval()
    counts = torch.tensor(history[:, -HISTORY_DAYS:], device=device, dtype=torch.float32)
    features = torch.tensor(calendar[:, cut-HISTORY_DAYS:cut+HORIZON], device=device)
    state_ids = torch.tensor(states, device=device)
    batches = []
    with torch.inference_mode():
        for rows in torch.arange(len(states), device=device).split(BATCH):
            batches.append(model(counts[rows], features[state_ids[rows]]).log_softmax(-1).cpu())
    return expected_units(torch.cat(batches).numpy(), tail)


def run():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta, sales, calendar = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    archived = json.loads((MASK_RESULTS / "results.json").read_text())["windows"]
    assert [r["cutoff"] for r in archived] == list(CUTS) and (states >= 0).all()
    lookup = torch.as_tensor(LOOKUP, device=device)

    def binned_loss(output, counts):
        labels = lookup[counts.clamp_max(len(LOOKUP) - 1)]
        return F.cross_entropy(output.flatten(0, 1), labels.flatten())

    rows = []
    for ref in archived:
        cut = ref["cutoff"]
        saved = DEST / f"cut{cut}.json"
        schedule = training_schedule(cut, len(meta))
        digest = hashlib.sha256(schedule.tobytes()).hexdigest()
        assert digest == ref["schedule_sha256"] and SEED == ref["seed"]
        assert schedule[:, 1].max() + HORIZON == ref["last_training_target_day"] <= cut
        assert len(schedule) == ref["examples"] and (len(schedule) + BATCH - 1) // BATCH == ref["updates"]
        row = json.loads(saved.read_text()) if saved.exists() else None
        if row:
            assert row["schedule_sha256"] == digest and row["cutoff"] == cut
            if "learned_tail" in row["wrmsse"]:
                rows.append(row)
                continue
        history = sales[:, :cut]
        features, codes = calendar_features(calendar, cut)
        forecasts = {}
        if row is None:
            tail, _ = tail_values(history, schedule)
            forecasts["six_classes"] = control_forecast(history, states, features, codes, tail, device)
        for name, loss in (("wide_bins", binned_loss), ("mse", mse_loss),
                           ("tweedie", tweedie_loss), ("learned_tail", joint_loss)):
            if row and name in row["wrmsse"]:
                continue
            torch.manual_seed(SEED)
            model = output_model(len(codes), name)
            categorical = name == "wide_bins"
            output, _ = fit_initialized(model, name, history, states, features, codes, schedule, device,
                                        DEST, loss_fn=loss, log_probabilities=categorical, output_size=OUTPUT_SIZES[name])
            if categorical:
                representatives = bin_representatives(history, schedule)
                prob = np.exp(output)
                np.testing.assert_allclose(prob.sum(-1), 1., atol=2e-6, rtol=0)
                forecasts[name] = np.einsum("bhk,bk->bh", prob, representatives)
            elif name == "learned_tail":
                forecasts[name] = learned_tail_units(output)
            else:
                forecasts[name] = output.squeeze(-1)
            assert np.isfinite(forecasts[name]).all() and (forecasts[name] >= 0).all()

        observed = sales[:, cut:cut+HORIZON]
        truth = np.load(OUT / "metric" / f"truth_{cut}.npy")
        weights = np.load(OUT / "metric" / f"weights_{cut}.npy")
        np.testing.assert_array_equal(truth, nodes @ observed.astype(float))
        scores = dict(row["wrmsse"]) if row else {}
        scores.update({name: score(pred, nodes, truth, weights) for name, pred in forecasts.items()})
        np.testing.assert_allclose(scores["six_classes"], ref["wrmsse_full"], rtol=0, atol=2e-6)
        bands = np.searchsorted(ERROR_LOWER, observed.ravel(), side="right") - 1
        errors = dict(row["item_store_squared_error"]) if row else {}
        for name, forecast in forecasts.items():
            squared_error = (forecast.astype(float) - observed).ravel() ** 2
            errors[name] = np.bincount(bands, weights=squared_error, minlength=len(ERROR_LOWER)).tolist()
        row = dict(cutoff=cut, start=ref["start"], end=ref["end"], wrmsse=scores,
                   weekday=ref["wrmsse_weekday"], schedule_sha256=digest, examples=len(schedule),
                   updates=ref["updates"], last_training_target_day=ref["last_training_target_day"],
                   item_store_squared_error=errors)
        save_json(saved, row)
        rows.append(row)
        print(row["start"], scores, flush=True)
    means = {k: mean(r["wrmsse"][k] for r in rows) for k in rows[0]["wrmsse"]}
    wins = {k: sum(r["wrmsse"][k] < r["wrmsse"]["six_classes"] for r in rows) for k in means}
    error_totals = {k: np.sum([r["item_store_squared_error"][k] for r in rows], axis=0).tolist() for k in means}
    result = dict(means=means, wins_vs_six_classes=wins, weekday=mean(r["weekday"] for r in rows),
                  item_store_error_band_lower=ERROR_LOWER.tolist(), item_store_squared_error=error_totals,
                  seed=SEED, learning_rate=LR, tweedie_power=1.5, class_lower_bounds=LOWER.tolist(), windows=rows)
    save_json(DEST / "results.json", result)
    print(means, wins, flush=True)


if __name__ == "__main__":
    run()
