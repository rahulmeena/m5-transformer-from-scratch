"""Train and score the selected model or replay the fitted public checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from m5_transformer.data import Catalog, DEV_CUTOFFS, FoldData, PUBLIC_CUTOFF, read_table, weekday_baseline
from m5_transformer.metrics import prices_by_week, public_labels, recent_revenue, wrmsse
from m5_transformer.training import forecast, study_model, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/m5.zip"))
    parser.add_argument("--split", choices=["public", "development"], default="public")
    parser.add_argument("--checkpoint", action="store_true", help="Replay the fitted public model")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.checkpoint and args.split != "public":
        parser.error("The public fitted checkpoint is for the public window only")

    torch.set_num_threads(2)
    catalog = Catalog.load(args.data)
    public = args.split == "public"
    cutoffs = [PUBLIC_CUTOFF] if public else DEV_CUTOFFS
    prices = None if public else prices_by_week(args.data, catalog.series)
    mode = "checkpoint" if args.checkpoint else "refit"
    destination = args.out / f"{args.split}-{mode}-{args.device}"
    destination.mkdir(exist_ok=True, parents=True)
    results = []
    for cutoff in cutoffs:
        fold = FoldData(catalog, cutoff, args.device)
        model = study_model(fold, fitted=True) if args.checkpoint else train(fold)
        history = catalog.sales[:, :cutoff]
        predictions = {"transformer": forecast(model, fold), "weekday": weekday_baseline(history)}
        # Freeze the forecast on disk before fetching any evaluation targets.
        np.save(destination / f"d_{cutoff}-forecast.npy", predictions["transformer"], allow_pickle=False)
        if public:
            actual = public_labels(args.data, catalog.series)
            weights = {"public_weights": read_table(args.data, "weights_validation.csv")}
        else:
            actual = catalog.sales[:, cutoff:cutoff + 28]
            weights = {"revenue": recent_revenue(catalog, cutoff, prices)}
        scores = wrmsse(catalog.series, history, actual, predictions, **weights)
        row = {"cutoff": cutoff, "start": str(catalog.calendar.date.iloc[cutoff].date()), **scores}
        results.append(row)
        print(json.dumps(row), flush=True)
    summary = {name: float(np.mean([r[name] for r in results])) for name in predictions}
    (destination / "scores.json").write_text(json.dumps({"windows": results, "mean": summary}, indent=2))
    print("Mean WRMSSE", summary)


if __name__ == "__main__":
    main()
