"""Ablate the tail loss, then compare three tokenizations on the same full catalog."""
import argparse
import hashlib
import json
from statistics import mean, median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from evaluate_calendar_mask import expected_units, save_json
from evaluate_categorical import (
    BATCH, CUTS, HORIZON, LR, OUT, SEED, STATES, calendar_features, catalog, hierarchy,
    score, tail_values, training_schedule,
)
from evaluate_decoders import fit_initialized
from evaluate_sales_outputs import DEST as OUTPUT_RESULTS, joint_loss, learned_tail_units, output_model

DEST = OUTPUT_RESULTS / "input_and_loss"
ARMS = ("weekly_no_poisson", "weekly", "matching_weekday", "daily")


def ce_only(output, counts):
    return F.cross_entropy(output[..., :6].reshape(-1, 6), counts.clamp_max(5).flatten())


def model_for(events, arm):
    model = output_model(events, "learned_tail", heads=2)
    model.set_history_tokenization("weekly" if arm == "weekly_no_poisson" else arm)
    return model


def summarize(reference):
    summary = {}
    for arm in ARMS:
        paths = [DEST / f"{arm}_{cut}.json" for cut in CUTS]
        if not all(path.is_file() for path in paths):
            continue
        rows = [json.loads(path.read_text()) for path in paths]
        assert all(r["schedule_sha256"] == ref["schedule_sha256"] for r, ref in zip(rows, reference))
        summary[arm] = dict(mean_wrmsse=mean(r["wrmsse"] for r in rows),
                            seconds_total=sum(r["fit_and_forecast_seconds"] for r in rows),
                            seconds_median=median(r["fit_and_forecast_seconds"] for r in rows),
                            windows=rows)
        if arm == "weekly_no_poisson":
            summary[arm]["mean_fixed_tail_wrmsse"] = mean(r["fixed_tail_wrmsse"] for r in rows)
    if "weekly" in summary:
        weekly_rows = summary["weekly"]["windows"]
        for arm, result in summary.items():
            if arm != "weekly":
                result["wins_vs_weekly_rerun"] = sum(a["wrmsse"] < b["wrmsse"]
                                                     for a, b in zip(result["windows"], weekly_rows))
        if "weekly_no_poisson" in summary:
            off = summary["weekly_no_poisson"]
            off["fixed_tail_wins_vs_weekly"] = sum(a["fixed_tail_wrmsse"] < b["wrmsse"]
                                                  for a, b in zip(off["windows"], weekly_rows))
    save_json(DEST / "results.json", summary)


def run(arms):
    DEST.mkdir(parents=True, exist_ok=True)
    archive = json.loads((OUTPUT_RESULTS / "results.json").read_text())
    reference = archive["windows"]
    assert [r["cutoff"] for r in reference] == list(CUTS) and SEED == archive["seed"] and LR == archive["learning_rate"]
    meta, sales, calendar = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    assert len(meta) == 30490 and (states >= 0).all()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(2)
    for arm in arms:
        for ref in reference:
            cut = ref["cutoff"]
            path = DEST / f"{arm}_{cut}.json"
            if path.is_file():
                old = json.loads(path.read_text())
                assert old["schedule_sha256"] == ref["schedule_sha256"] and old["arm"] == arm
                continue
            schedule = training_schedule(cut, len(meta))
            digest = hashlib.sha256(schedule.tobytes()).hexdigest()
            assert digest == ref["schedule_sha256"] and schedule[:, 1].max() + HORIZON == ref["last_training_target_day"] <= cut
            assert len(schedule) == ref["examples"] and (len(schedule) + BATCH-1) // BATCH == ref["updates"]
            features, codes = calendar_features(calendar, cut)
            torch.manual_seed(SEED)
            model = model_for(len(codes), arm)
            torch.manual_seed(SEED)
            control = model_for(len(codes), "weekly")
            for key, value in model.named_parameters():
                if arm.startswith("weekly") or not key.startswith(("week.", "position.")):
                    assert torch.equal(value, control.get_parameter(key))
            history = sales[:, :cut]
            start = perf_counter()
            raw, params = fit_initialized(model, arm, history, states, features, codes, schedule, device,
                                          DEST, loss_fn=ce_only if arm == "weekly_no_poisson" else joint_loss,
                                          log_probabilities=False, output_size=7)
            prediction = learned_tail_units(raw)
            elapsed = perf_counter() - start
            truth = np.load(OUT / "metric" / f"truth_{cut}.npy")
            weights = np.load(OUT / "metric" / f"weights_{cut}.npy")
            np.testing.assert_array_equal(truth, nodes @ sales[:, cut:cut+HORIZON].astype(float))
            assert prediction.shape == (len(meta), HORIZON) and np.isfinite(prediction).all() and (prediction >= 0).all()
            row = dict(arm=arm, cutoff=cut, start=ref["start"], end=ref["end"], wrmsse=score(prediction, nodes, truth, weights),
                       parameters=params, history_tokens=model.position.num_embeddings, seed=SEED, examples=len(schedule),
                       last_training_target_day=ref["last_training_target_day"], schedule_sha256=digest, device=device,
                       fit_and_forecast_seconds=elapsed)
            if arm == "weekly_no_poisson":
                # Also score the CE-only probabilities using a training-only quantity for the open class.
                tail, _ = tail_values(history, schedule)
                log_probs = torch.from_numpy(raw[..., :6]).log_softmax(-1).numpy()
                row["fixed_tail_wrmsse"] = score(expected_units(log_probs, tail), nodes, truth, weights)
            save_json(path, row)
            print(arm, ref["start"], f"{row['wrmsse']:.6f}", f"{elapsed:.1f}s", flush=True)
        summarize(reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="*", help="Ordered subset of " + ", ".join(ARMS))
    args = parser.parse_args()
    if any(arm not in ARMS for arm in args.arms):
        parser.error("Unknown experiment arm")
    run(args.arms or ARMS)
