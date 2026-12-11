"""Compare four vs two heads after fixing the selected learned-tail output."""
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
from evaluate_sales_outputs import DEST as OUTPUT_RESULTS, joint_loss, learned_tail_units, output_model

DEST = OUTPUT_RESULTS / "four_heads"


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    reference = json.loads((OUTPUT_RESULTS / "results.json").read_text())
    assert [r["cutoff"] for r in reference["windows"]] == list(CUTS)
    meta, sales, calendar = catalog()
    nodes, _ = hierarchy(meta)
    states = pd.Categorical(meta.state_id, categories=STATES).codes.astype(np.int64)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows = []
    for ref in reference["windows"]:
        cut = ref["cutoff"]
        path = DEST / f"cut{cut}.json"
        schedule = training_schedule(cut, len(meta))
        digest = hashlib.sha256(schedule.tobytes()).hexdigest()
        assert digest == ref["schedule_sha256"]
        assert schedule[:, 1].max() + HORIZON == ref["last_training_target_day"] <= cut
        assert len(schedule) == ref["examples"] and (len(schedule) + BATCH - 1) // BATCH == ref["updates"]
        if path.exists():
            row = json.loads(path.read_text())
            assert row["schedule_sha256"] == digest and row["cutoff"] == cut
            rows.append(row)
            continue
        features, codes = calendar_features(calendar, cut)
        torch.manual_seed(SEED)
        control = output_model(len(codes), "learned_tail", heads=2)
        torch.manual_seed(SEED)
        model = output_model(len(codes), "learned_tail", heads=4)
        assert all(torch.equal(p, control.get_parameter(n)) for n, p in model.named_parameters())
        output, params = fit_initialized(model, "learned_tail", sales[:, :cut], states, features,
                                         codes, schedule, device, DEST, loss_fn=joint_loss,
                                         log_probabilities=False, output_size=7)
        assert params == sum(p.numel() for p in control.parameters())
        prediction = learned_tail_units(output)
        truth = np.load(OUT / "metric" / f"truth_{cut}.npy")
        weights = np.load(OUT / "metric" / f"weights_{cut}.npy")
        np.testing.assert_array_equal(truth, nodes @ sales[:, cut:cut+HORIZON].astype(float))
        value = score(prediction, nodes, truth, weights)
        row = dict(cutoff=cut, start=ref["start"], end=ref["end"], two_heads=ref["wrmsse"]["learned_tail"],
                   four_heads=value, parameters=params, schedule_sha256=digest)
        save_json(path, row)
        print(row["start"], value, flush=True)
        rows.append(row)
    result = dict(two_heads=mean(r["two_heads"] for r in rows), four_heads=mean(r["four_heads"] for r in rows),
                  four_beats_two=sum(r["four_heads"] < r["two_heads"] for r in rows), windows=rows)
    save_json(DEST / "results.json", result)
    print({k:v for k,v in result.items() if k != "windows"}, flush=True)


if __name__ == "__main__":
    run()
