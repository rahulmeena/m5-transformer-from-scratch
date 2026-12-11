"""Compare causal and full forecast-date attention on the 13 pre-public M5 folds."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

from decoder_models import CategoricalDecoder
from evaluate_categorical import (
    BATCH, CUTS, HISTORY_DAYS, HORIZON, LR, OUT, OVERFLOW, SEED, STATES,
    calendar_features, catalog, hierarchy, score, tail_values, training_schedule,
)
from evaluate_decoders import DEST as DECODER_RESULTS, fit_initialized

DEST = Path(__file__).resolve().parent / "calendar_mask_results"
CHRISTMAS_EVE = pd.Timestamp("2015-12-24")


def expected_units(log_probabilities, tail):
    probabilities = np.exp(log_probabilities)
    np.testing.assert_allclose(probabilities.sum(-1), 1, rtol=0, atol=2e-6)
    exact = probabilities[..., :OVERFLOW] @ np.arange(OVERFLOW, dtype=np.float32)
    return exact + probabilities[..., OVERFLOW] * tail[:, None]


def archived_causal_forecast(history, states, calendar, codes, tail, device):
    """Recover the original model's daily forecasts for the Christmas example."""
    cut = history.shape[1]
    checkpoint = torch.load(DECODER_RESULTS / f"cut{cut}_encdec_direct.pt", map_location="cpu")
    assert checkpoint["architecture"] == "encdec_direct" and checkpoint["codes"] == codes
    model = CategoricalDecoder(len(codes), encoder_decoder=True, feedback=False).to(device)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    counts = torch.tensor(history[:, -HISTORY_DAYS:], dtype=torch.float32, device=device)
    features = torch.tensor(calendar[:, cut-HISTORY_DAYS:cut+HORIZON], device=device)
    states = torch.tensor(states, device=device)
    batches = []
    with torch.inference_mode():
        for rows in torch.arange(len(states), device=device).split(BATCH):
            logits = model(counts[rows], features[states[rows]])
            batches.append(logits.log_softmax(-1).cpu())
    return expected_units(torch.cat(batches).numpy(), tail)


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta, sales, calendar = catalog()
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    nodes, _ = hierarchy(meta)
    reference = json.loads((DECODER_RESULTS / "results.json").read_text())["windows"]
    assert [r["cutoff"] for r in reference] == list(CUTS) == list(range(1549, 1886, 28))
    assert nodes.shape == (42840, 30490) and (states >= 0).all()
    rows = []
    for ref in reference:
        cut = ref["cutoff"]
        saved = DEST / f"cut{cut}.json"
        schedule = training_schedule(cut, len(meta))
        digest = hashlib.sha256(schedule.tobytes()).hexdigest()
        assert digest == ref["schedule_sha256"]
        assert (SEED, BATCH, LR) == (ref["seed"], ref["batch_size"], ref["learning_rate"])
        assert ref["updates"] == (len(schedule) + BATCH - 1) // BATCH
        assert schedule[:, 1].max() + HORIZON == ref["last_training_target_day"] <= cut
        if saved.exists():
            row = json.loads(saved.read_text())
            assert row["schedule_sha256"] == digest and row["cutoff"] == cut
            rows.append(row)
            continue

        history = sales[:, :cut]
        features, codes = calendar_features(calendar, cut)
        tail, _ = tail_values(history, schedule)
        torch.manual_seed(SEED)
        model = CategoricalDecoder(len(codes), True, False, full_calendar_attention=True)
        torch.manual_seed(SEED)
        causal = CategoricalDecoder(len(codes), True, False)
        for name, param in model.named_parameters():
            assert torch.equal(param, causal.get_parameter(name))
        logp, params = fit_initialized(model, "encdec_full_calendar", history, states, features,
                                       codes, schedule, device, DEST)
        assert params == ref["parameters"]["encdec_direct"]
        forecast = expected_units(logp, tail)
        dates = pd.DatetimeIndex(calendar.date.iloc[cut:cut+HORIZON])
        assert dates[0].date().isoformat() == ref["first_forecast_date"]
        holiday_control = None
        if CHRISTMAS_EVE in dates:
            holiday_control = archived_causal_forecast(history, states, features, codes, tail, device)

        observed = sales[:, cut:cut+HORIZON]
        truth = np.load(OUT / "metric" / f"truth_{cut}.npy")
        weights = np.load(OUT / "metric" / f"weights_{cut}.npy")
        np.testing.assert_array_equal(truth, nodes @ observed.astype(float))
        row = dict(cutoff=cut, start=ref["first_forecast_date"], end=dates[-1].date().isoformat(),
                   wrmsse_causal=ref["wrmsse"]["encdec_direct"], wrmsse_full=score(forecast, nodes, truth, weights),
                   wrmsse_weekday=ref["wrmsse"]["weekday"], schedule_sha256=digest, parameters=params,
                   examples=len(schedule), updates=ref["updates"], seed=SEED,
                   last_training_target_day=ref["last_training_target_day"])
        if holiday_control is not None:
            np.testing.assert_allclose(score(holiday_control, nodes, truth, weights), row["wrmsse_causal"], atol=2e-6, rtol=0)
            j = dates.get_loc(CHRISTMAS_EVE)
            row["christmas_eve_chain_units"] = dict(observed=int(observed[:, j].sum()),
                                                     causal=float(holiday_control[:, j].sum(dtype=float)),
                                                     full=float(forecast[:, j].sum(dtype=float)))
        save_json(saved, row)
        rows.append(row)
        print(row["start"], row["wrmsse_causal"], row["wrmsse_full"], flush=True)

    means = {k: mean(r[k] for r in rows) for k in ("wrmsse_causal", "wrmsse_full", "wrmsse_weekday")}
    wins = sum(r["wrmsse_full"] < r["wrmsse_causal"] for r in rows)
    save_json(DEST / "results.json", dict(means=means, full_beats_causal=wins, windows=rows))
    print(means, "improved windows", wins, flush=True)


if __name__ == "__main__":
    run()
