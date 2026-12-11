"""Pair the direct and feedback decoder variants with the existing encoder-only scores."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from decoder_models import CategoricalDecoder
from evaluate_categorical import (BATCH, CUTS, DEST as CATEGORICAL, HISTORY_DAYS, HORIZON, LR, OUT,
                                  OVERFLOW, SEED, STATES, CalendarClassifier, calendar_features, catalog,
                                  count_cross_entropy, hierarchy, score, tail_values, training_schedule)

DEST = Path(__file__).resolve().parent / "decoder_results"
CONFIGS = {"decoder_direct": (False, False), "encdec_direct": (True, False),
           "decoder_feedback": (False, True), "encdec_feedback": (True, True)}


def fit(name, history, states, calendar, codes, schedule, device):
    torch.manual_seed(SEED)
    model = CategoricalDecoder(len(codes), *CONFIGS[name])
    torch.manual_seed(SEED)
    reference = CalendarClassifier(len(codes), heads=2)
    for key, value in reference.named_parameters():
        assert torch.equal(model.get_parameter(key), value)
    return fit_initialized(model, name, history, states, calendar, codes, schedule, device, DEST)


def fit_initialized(model, name, history, states, calendar, codes, schedule, device, destination,
                    *, loss_fn=count_cross_entropy, log_probabilities=True, output_size=OVERFLOW + 1):
    """Run the common optimizer, minibatches and cutoff-only forecast on an initialized model."""
    params = sum(p.numel() for p in model.parameters())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    known = torch.as_tensor(np.ascontiguousarray(history), device=device, dtype=torch.float32)
    states = torch.as_tensor(states, device=device)
    calendar = torch.as_tensor(calendar, device=device)
    offsets = torch.arange(-HISTORY_DAYS, HORIZON, device=device)
    assert schedule[:, 1].min() >= HISTORY_DAYS and schedule[:, 1].max() + HORIZON <= history.shape[1]

    def inputs(rows, origins):
        dates = origins[:, None] + offsets
        return known[rows[:, None], dates[:, :HISTORY_DAYS]], calendar[states[rows, None], dates]

    for batch in torch.as_tensor(schedule, device=device).split(BATCH):
        rows, origins = batch.unbind(1)
        counts = known[rows[:, None], origins[:, None] + offsets[HISTORY_DAYS:]].long()
        output = model.training_logits(*inputs(rows, origins), counts)
        loss = loss_fn(output, counts)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        batches = []
        for rows in torch.arange(len(states), device=device).split(BATCH):
            output = model(*inputs(rows, torch.full_like(rows, history.shape[1])))
            batches.append((output.log_softmax(-1) if log_probabilities else output).cpu())
        forecasts = torch.cat(batches).numpy()
    assert forecasts.shape == (len(states), HORIZON, output_size) and np.isfinite(forecasts).all()
    path = destination / f"cut{history.shape[1]}_{name}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(dict(weights=model.cpu().state_dict(), architecture=name, heads=model.heads,
                    codes=codes, cutoff=history.shape[1]), tmp)
    tmp.replace(path)
    return forecasts, params


def write_report(summary):
    labels = {"weekday": "Four-week weekday average", "encoder_1": "Encoder-only, one head (reference)",
              "encoder_2": "Encoder-only, two heads", "decoder_direct": "Decoder-only, direct",
              "encdec_direct": "Encoder–decoder, direct", "decoder_feedback": "Decoder-only, feedback",
              "encdec_feedback": "Encoder–decoder, feedback"}
    rows = summary["windows"]
    means = summary["means"]
    def wins(a, b):
        return sum(r["wrmsse"][a] < r["wrmsse"][b] for r in rows)
    best = min(CONFIGS, key=means.get)
    lines = ["# M5 architecture comparison", "",
             f"Among the four new configurations, {labels[best].lower()} scored best at {means[best]:.6f}. The matched two-head encoder-only model scored {means['encoder_2']:.6f}, the earlier one-head encoder scored {means['encoder_1']:.6f} and the weekday baseline scored {means['weekday']:.6f}. Lower mean WRMSSE is better.", "",
             "| Model | Mean WRMSSE | Windows beating weekday | Windows beating two-head encoder |",
             "|---|---:|---:|---:|"]
    for name, label in labels.items():
        w = "—" if name == "weekday" else str(wins(name, "weekday"))
        e = "—" if name == "encoder_2" else str(wins(name, "encoder_2"))
        lines.append(f"| {label} | {means[name]:.6f} | {w} | {e} |")
    lines.extend(["", "## How a forecast day uses the historical weeks", "",
                  "All versions represent 364 observed sales as 52 weekly tokens. Each of the 28 future dates has a token for its weekday, events, state SNAP flag and lead time. The categorical head predicts probabilities of 0, 1, 2, 3, 4 and 5+ daily sales.", "",
                  "- **Encoder-only.** The original model runs full self-attention across 80 tokens in one stream. For example, a Monday forecast token can look at the 52 historical weeks and all future calendar tokens, which are known at the cutoff.",
                  "- **Decoder-only.** One causal self-attention block reads the same 80-token stream. Monday can use all historical weeks, its own features and earlier forecast dates. A later calendar token cannot affect an earlier output. With direct prediction the causal mask is the only change from the matched encoder. At identical weights in this one-layer test, the last forecast day gives exactly the same logits in both models: it can already see all 80 tokens. Earlier days differ because their mask hides later calendar tokens.",
                  "- **Encoder–decoder with cross-attention.** One bidirectional self-attention block encodes the 52 historical weeks. A separate decoder block first attends causally across forecast dates and then sends a query from each date to keys and values from the 52 encoded weeks. Each date receives a weighted historical summary before its MLP. Two heads in every attention module each use width 16.", "",
                  "## Direct versus feedback", "",
                  "Direct prediction uses only calendar fields for the future and predicts all 28 outputs in one pass. Feedback training uses a start token on day one and the previous day's observed sales class on later training days. At validation, the model feeds back its own most likely previous class and reports the expected units under the resulting day's probabilities. This is a single greedy forecast path. Other possible sales paths are not averaged. All evaluation forecasts were produced before the corresponding targets were used for scoring.", "",
                  "| Adding feedback to | Mean WRMSSE change (feedback minus direct) | Windows favoring feedback |",
                  "|---|---:|---:|"])
    for key, label in (("decoder","Decoder-only"),("encdec","Encoder–decoder")):
        direct, feedback = key + "_direct", key + "_feedback"
        lines.append(f"| {label} | {means[feedback] - means[direct]:+.6f} | {wins(feedback, direct)} of 13 |")
    lines.extend(["", "## Training and interpretation", "",
                  "All new models used two heads, width 32, cross-entropy and the same historical series-specific 5+ class representative as the baseline encoder comparison. All 30,490 item–store series were included. Each fit started afresh from seed 7 and took 953 AdamW updates at learning rate 0.001 using the same ordered 121,960 examples. The maximum training target day was at or before its fold's cutoff. Each forecast was measured over 28 days across all 42,840 hierarchy series. The encoder reference was taken from the previous matched full-catalog run.", "",
                  f"At the first cutoff, direct decoder-only had {rows[0]['parameters']['decoder_direct']:,} parameters (the same count as the two-head encoder); direct encoder–decoder had {rows[0]['parameters']['encdec_direct']:,}. Adding the feedback embeddings introduced {rows[0]['parameters']['decoder_feedback']-rows[0]['parameters']['decoder_direct']} parameters in either architecture. The comparison used one seed and matched training examples and updates; the cross-attention architecture also has an additional block and compute.", "",
                  "## Scores in each 28-day window", "", "| Forecast start | " + " | ".join(labels.values()) + " |",
                  "|---|" + "---:|" * len(labels)])
    for r in rows:
        lines.append("| " + r["first_forecast_date"] + " | " + " | ".join(f"{r['wrmsse'][k]:.6f}" for k in labels) + " |")
    lines.extend(["", "[Architecture code](../decoder_models.py) · [Training and scoring](../evaluate_decoders.py) · [Results JSON](results.json) · [Original encoder comparison](../categorical_results/REPORT.md)"])
    (DEST / "REPORT.md").write_text("\n".join(lines) + "\n")


def run():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta, sales, calendar = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    archived = json.loads((CATEGORICAL / "results.json").read_text())
    references = {r["cutoff"]: r for r in archived["windows"]}
    assert set(references) == set(CUTS)
    results = []
    for cut in CUTS:
        ref = references[cut]
        schedule = training_schedule(cut, len(meta))
        assert hashlib.sha256(schedule.tobytes()).hexdigest() == ref["schedule_sha256"]
        assert (ref["seed"], ref["learning_rate"], ref["batch_size"]) == (SEED, LR, BATCH)
        saved = DEST / f"cut{cut}.json"
        if saved.exists():
            results.append(json.loads(saved.read_text()))
            continue
        history = sales[:, :cut]
        features, codes = calendar_features(calendar, cut)
        tail, fallback = tail_values(history, schedule)
        assert fallback == ref["fallback_series"]
        predictions, parameters = {}, {}
        for name in CONFIGS:
            logp, parameters[name] = fit(name, history, states, features, codes, schedule, device)
            p = np.exp(logp)
            np.testing.assert_allclose(p.sum(-1), 1., atol=1e-6)
            predictions[name] = p[..., :OVERFLOW] @ np.arange(OVERFLOW, dtype=np.float32) + p[..., OVERFLOW] * tail[:, None]
        truth = np.load(OUT / "metric" / f"truth_{cut}.npy")
        weights = np.load(OUT / "metric" / f"weights_{cut}.npy")
        np.testing.assert_array_equal(truth, nodes @ sales[:, cut:cut+HORIZON].astype(float))
        scores = {name: score(prediction, nodes, truth, weights) for name, prediction in predictions.items()}
        scores.update(weekday=ref["weekday"], encoder_2=ref["wrmsse"]["calendar_2"], encoder_1=ref["wrmsse"]["calendar_1"])
        row = dict(cutoff=cut, first_forecast_date=ref["first_forecast_date"], wrmsse=scores,
                   parameters=parameters, last_training_target_day=int(schedule[:,1].max())+HORIZON,
                   examples=len(schedule), updates=ref["updates"], schedule_sha256=ref["schedule_sha256"],
                   learning_rate=LR, batch_size=BATCH, seed=SEED, device=device)
        tmp=saved.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, indent=2))
        tmp.replace(saved)
        print(cut, scores, flush=True)
        results.append(row)
    methods = results[0]["wrmsse"].keys()
    means = {k: float(np.mean([r["wrmsse"][k] for r in results])) for k in methods}
    def wins(key, comparator):
        return sum(r["wrmsse"][key] < r["wrmsse"][comparator] for r in results)
    summary = dict(means=means, wins_vs_weekday={k:wins(k,"weekday") for k in CONFIGS},
                   wins_vs_encoder={k:wins(k,"encoder_2") for k in CONFIGS}, windows=results)
    (DEST/"results.json").write_text(json.dumps(summary, indent=2))
    write_report(summary)
    print("means", means, flush=True)


if __name__ == "__main__":
    run()
