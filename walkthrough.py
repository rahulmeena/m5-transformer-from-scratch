"""Trace one real item through the loader, the weekday baseline and the fitted model."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from m5_transformer.data import Catalog, FoldData, PUBLIC_CUTOFF, weekday_baseline
from m5_transformer.loss import TAIL, excess_rate, expected_units
from m5_transformer.metrics import public_labels
from m5_transformer.training import study_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/m5.zip"))
    args = parser.parse_args()
    catalog = Catalog.load(args.data)
    series = catalog.series
    row = series.index[(series.item_id == "HOBBIES_1_001") & (series.store_id == "CA_1")].item()
    rows = torch.tensor([row])
    dates = pd.DatetimeIndex(catalog.calendar.date)

    # A January loader example. The 28 observed outcomes are kept separate from its inputs.
    cutoff = dates.get_loc("2015-01-04") + 1
    january = FoldData(catalog, cutoff)
    history, calendar = january.inputs(rows, torch.tensor([cutoff]))
    print("HOBBIES_1_001 at CA_1 | January 5 – February 1, 2015")
    print("Observed days:", len(history[0]), "| calendar shape:", tuple(calendar.shape))
    print("Last four Mondays:", history[0, -28::7].int().tolist())
    print("January 5 weekday forecast:", weekday_baseline(history.numpy())[0, 0])
    print("The 28 actual targets:", catalog.sales[row, cutoff:cutoff + 28].tolist())

    # Use the public checkpoint only at its own cutoff, after April 24, 2016.
    fold = FoldData(catalog, PUBLIC_CUTOFF)
    history, calendar = fold.inputs(rows, torch.tensor([PUBLIC_CUTOFF]))
    model = study_model(fold, fitted=True).eval()
    weeks, dates_ahead = model.tokenizer(history, calendar)
    memory = model.encoder(weeks)
    decoded = model.decoder(dates_ahead, memory)
    raw = model.output_head(decoded)
    forecast = expected_units(raw)
    print("\nSame item | April 25 – May 22, 2016")
    print("History / weeks / future dates / raw output:", history.shape, weeks.shape, dates_ahead.shape, raw.shape)
    first = raw[0, 0]
    print("April 25 probabilities for 0, 1, 2, 3, 4, 5+:", first[:6].softmax(-1).tolist())
    print("Expected units given 5+:", float(TAIL + excess_rate(first)))
    print("April 25 expected units:", round(forecast[0, 0].item(), 4))
    print("28 expected units:", [round(value, 2) for value in forecast[0].tolist()])
    print("28 actual units:", public_labels(args.data, series)[row].tolist())


if __name__ == "__main__":
    main()
