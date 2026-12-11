"""Paired 5+ and 20+ learned-tail forecasts using the original weekly tokens."""
import hashlib
import json
from statistics import mean

import numpy as np
import pandas as pd
import torch

from evaluate_calendar_mask import save_json
from evaluate_categorical import (
    BATCH, CUTS, HORIZON, OUT, SEED, STATES, calendar_features, catalog, hierarchy, score, training_schedule,
)
from evaluate_decoders import fit_initialized
from evaluate_sales_outputs import DEST as OUTPUT_RESULTS, OUTPUT_SIZES, joint_loss, learned_tail_units, output_model

DEST = OUTPUT_RESULTS / "tail_20"
NAME = "learned_tail_20"


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    reference = json.loads((OUTPUT_RESULTS / "results.json").read_text())
    assert [r["cutoff"] for r in reference["windows"]] == list(CUTS)
    meta, sales, calendar = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    assert len(meta) == 30490 and (states >= 0).all()
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows = []
    for ref in reference["windows"]:
        cut = ref["cutoff"]
        path = DEST / f"cut{cut}.json"
        schedule = training_schedule(cut, len(meta))
        digest = hashlib.sha256(schedule.tobytes()).hexdigest()
        assert digest == ref["schedule_sha256"] and SEED == reference["seed"]
        assert schedule[:, 1].max() + HORIZON == ref["last_training_target_day"] <= cut
        assert len(schedule) == ref["examples"] and (len(schedule) + BATCH-1) // BATCH == ref["updates"]
        if path.exists():
            row = json.loads(path.read_text())
            assert row["cutoff"] == cut and row["schedule_sha256"] == digest
            rows.append(row)
            continue

        features, codes = calendar_features(calendar, cut)
        torch.manual_seed(SEED)
        control = output_model(len(codes), "learned_tail")
        torch.manual_seed(SEED)
        model = output_model(len(codes), NAME)
        for name, parameter in model.named_parameters():
            old = control.get_parameter(name)
            if name.startswith("sales_head."):
                assert torch.equal(parameter[:5], old[:5]) and torch.equal(parameter[-2:], old[-2:])
            else:
                assert torch.equal(parameter, old)
        raw, params = fit_initialized(model, NAME, sales[:, :cut], states, features, codes, schedule, device,
                                      DEST, loss_fn=joint_loss, log_probabilities=False, output_size=OUTPUT_SIZES[NAME])
        assert params - sum(p.numel() for p in control.parameters()) == 15 * (32 + 1)
        prediction = learned_tail_units(raw)
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        truth = np.load(OUT / "metric" / f"truth_{cut}.npy")
        weights = np.load(OUT / "metric" / f"weights_{cut}.npy")
        observed = sales[:, cut:cut+HORIZON]
        np.testing.assert_array_equal(truth, nodes @ observed.astype(float))
        row = dict(cutoff=cut, start=ref["start"], end=ref["end"], tail_5=ref["wrmsse"]["learned_tail"],
                   tail_20=score(prediction, nodes, truth, weights), weekday=ref["weekday"], parameters=params,
                   schedule_sha256=digest, last_training_target_day=ref["last_training_target_day"])
        save_json(path, row)
        print(row["start"], row["tail_5"], row["tail_20"], flush=True)
        rows.append(row)
    result = {k: mean(r[k] for r in rows) for k in ("tail_5", "tail_20", "weekday")}
    result.update(wins_vs_5=sum(r["tail_20"] < r["tail_5"] for r in rows),
                  wins_vs_weekday=sum(r["tail_20"] < r["weekday"] for r in rows), seed=SEED, windows=rows)
    save_json(DEST / "results.json", result)
    print({k:v for k,v in result.items() if k != "windows"}, flush=True)


if __name__ == "__main__":
    run()
