"""Ablate two parameter-free same-weekday shortcuts on the direct cross-attention architecture."""
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_decoders import DEST as DECODER_RESULTS, CategoricalDecoder, fit_initialized
from evaluate_categorical import (BATCH, CUTS, HORIZON, LR, OUT, OVERFLOW, SEED, STATES,
                                  calendar_features, catalog, hierarchy, score, tail_values, training_schedule)
from weekday_decoder import WeekdayDecoder, weekday_prior

DEST = Path(__file__).resolve().parent / "weekday_decoder_results"
LABELS = {"weekday": "Four-week weekday mean", "encoder_1": "One-head encoder",
          "encdec_direct": "Original direct encoder–decoder", "prior_only": "Smoothed weekday probabilities alone",
          "fixed": "Encoder–decoder + equal weekday weights", "learned": "Encoder–decoder + attention weekday weights"}


def expected_units(p, tail):
    np.testing.assert_allclose(p.sum(-1), 1., rtol=0, atol=2e-6)
    units = p[..., :OVERFLOW] @ np.arange(OVERFLOW, dtype=np.float32) + p[..., OVERFLOW] * tail[:, None]
    assert np.isfinite(units).all() and (units >= 0).all()
    return units


def summarize(rows):
    means = {k: float(np.mean([r["wrmsse"][k] for r in rows])) for k in LABELS}
    wins = {k: {base: sum(r["wrmsse"][k] < r["wrmsse"][base] for r in rows)
                for base in ("weekday", "encdec_direct", "fixed")} for k in LABELS}
    result = dict(means=means, wins=wins, windows=rows)
    (DEST/"results.json").write_text(json.dumps(result, indent=2))
    lines = ["# Giving the M5 decoder a weekday reference", "",
             "| Model | Mean WRMSSE | Windows beating original encoder–decoder | Windows beating weekday mean |",
             "|---|---:|---:|---:|"]
    for k, label in LABELS.items():
        lines.append(f"| {label} | {means[k]:.6f} | {wins[k]['encdec_direct'] if k != 'encdec_direct' else '—'} | {wins[k]['weekday'] if k != 'weekday' else '—'} |")
    lines.extend(["", f"Using learned weights in place of equal weights changed the mean by {means['learned']-means['fixed']:+.6f} and improved {wins['learned']['fixed']} of 13 windows. Lower is better.", "",
                  "## What changed", "",
                  "For each future Monday the shortcut reads just the four most recent observed Monday counts. Each casts a vote for one of six classes (0, 1, 2, 3, 4 or 5+). The other weekdays use their own four observations. One uniform pseudo-observation spreads 1/6 of a vote over each class, giving every class a positive starting probability. The decoder adds its six learned logit corrections to the log of these starting probabilities before softmax. The unmodified cross-attention path still reads all 52 weeks.", "",
                  "The first variant gives the four observations equal votes. The second reuses both cross-attention heads’ query/key scores, normalizes within the last four weeks in each head, and averages the heads’ weights. Both have exactly the original parameter count. The probabilities-only reference sets the model correction to zero and uses equal weights. Every categorical method converts its 5+ class probability into units with the same training-only, series-specific representative used in earlier tests.", "",
                  "## Evaluation dates and controls", "",
                  "For each fold, all 30,490 item–store series are forecast for 28 days and scored together over the 12-level hierarchy. The headline number averages 13 fold WRMSSE values equally. Each model starts from fresh weights at each cutoff, with the same initialization, seed 7, 121,960 ordered examples, 953 optimizer updates and data cutoff as the original direct encoder–decoder. These are development scores from a single seed. The public window follows the development year and was excluded, as was the private window.", "",
                  "| Forecast window | " + " | ".join(LABELS.values()) + " |", "|---|"+"---:|"*len(LABELS)])
    for r in rows:
        lines.append(f"| {r['start']} to {r['end']} | "+" | ".join(f"{r['wrmsse'][k]:.6f}" for k in LABELS)+" |")
    lines.extend(["", "[Model](../weekday_decoder.py) · [Runner](../evaluate_weekday_decoder.py) · [Results](results.json)"])
    (DEST/"REPORT.md").write_text("\n".join(lines)+"\n")
    print("Means", means, flush=True)


def run():
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta, sales, calendar = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    assert (states >= 0).all() and CUTS == list(range(1549, 1886, 28))
    archived = json.loads((DECODER_RESULTS/"results.json").read_text())
    references = {r["cutoff"]: r for r in archived["windows"]}
    rows = []
    for cut in CUTS:
        ref = references[cut]
        schedule = training_schedule(cut, len(meta))
        assert hashlib.sha256(schedule.tobytes()).hexdigest() == ref["schedule_sha256"]
        assert (SEED, LR, BATCH) == (ref["seed"], ref["learning_rate"], ref["batch_size"])
        assert schedule[:, 1].max()+HORIZON == ref["last_training_target_day"] <= cut
        saved = DEST/f"cut{cut}.json"
        if saved.is_file():
            r=json.loads(saved.read_text())
            assert r["schedule_sha256"] == ref["schedule_sha256"] and r["cutoff"] == cut
            rows.append(r)
            continue
        history = sales[:, :cut]
        features, codes = calendar_features(calendar, cut)
        tail, _ = tail_values(history, schedule)
        recent = torch.as_tensor(np.ascontiguousarray(history[:, -28:]))
        with torch.inference_mode():
            p = torch.cat([weekday_prior(b) for b in recent.split(512)]).numpy()
        preds = {"prior_only": expected_units(p, tail)}
        for key in ("fixed", "learned"):
            torch.manual_seed(SEED)
            model = WeekdayDecoder(len(codes), weighted=key == "learned")
            torch.manual_seed(SEED)
            base = CategoricalDecoder(len(codes), encoder_decoder=True, feedback=False)
            assert model.state_dict().keys() == base.state_dict().keys()
            assert all(torch.equal(v, base.state_dict()[k]) for k, v in model.state_dict().items())
            logp, params = fit_initialized(model, key, history, states, features, codes, schedule, device, DEST)
            assert params == ref["parameters"]["encdec_direct"]
            preds[key] = expected_units(np.exp(logp), tail)
        truth = np.load(OUT/"metric"/f"truth_{cut}.npy")
        weights = np.load(OUT/"metric"/f"weights_{cut}.npy")
        np.testing.assert_array_equal(truth, nodes @ sales[:, cut:cut+HORIZON].astype(float))
        scores = {k: score(v, nodes, truth, weights) for k,v in preds.items()}
        scores.update({k:ref["wrmsse"][k] for k in ("weekday","encoder_1","encdec_direct")})
        start = date.fromisoformat(ref["first_forecast_date"])
        row = dict(cutoff=cut, start=start.isoformat(), end=(start+timedelta(days=27)).isoformat(),
                   wrmsse=scores, examples=len(schedule), updates=ref["updates"], seed=SEED,
                   last_training_target_day=int(schedule[:,1].max())+HORIZON,
                   schedule_sha256=ref["schedule_sha256"], parameters=params)
        tmp = saved.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, indent=2))
        tmp.replace(saved)
        rows.append(row)
        print(cut, scores, flush=True)
    summarize(rows)


if __name__ == "__main__":
    run()
