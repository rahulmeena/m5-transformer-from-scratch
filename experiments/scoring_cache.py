"""Prepare cutoff-specific WRMSSE weights reused by the original ablation scripts."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from m5_transformer.data import Catalog, DEV_CUTOFFS
from m5_transformer.metrics import LEVELS, prices_by_week, recent_revenue, series_scales

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ablation-cache"
CUTS = DEV_CUTOFFS


def hierarchy(meta):
    data = meta.assign(total="Total")
    groups = []
    for cols in LEVELS:
        codes, labels = pd.factorize(pd.MultiIndex.from_frame(data[cols]), sort=True)
        groups.append(csr_matrix((np.ones(len(data)), (codes, np.arange(len(data)))),
                                 shape=(len(labels), len(data))))
    return vstack(groups, format="csr"), np.cumsum([0] + [g.shape[0] for g in groups])


def prepare():
    archive = ROOT / "data/m5.zip"
    catalog = Catalog.load(archive)
    prices = prices_by_week(archive, catalog.series)
    nodes, bounds = hierarchy(catalog.series)
    destination = OUT / "metric"
    destination.mkdir(parents=True, exist_ok=True)
    for cut in CUTS:
        history = np.ascontiguousarray(catalog.sales[:, :cut], dtype=float)
        scales = series_scales(nodes, history)
        weights = nodes @ recent_revenue(catalog, cut, prices)
        weights[scales == 0] = 0
        for start, end in zip(bounds[:-1], bounds[1:]):
            group = weights[start:end]
            group /= group.sum() * len(LEVELS)
        weights = np.divide(weights, np.sqrt(scales), out=np.zeros_like(weights), where=scales > 0)
        truth = nodes @ catalog.sales[:, cut:cut + 28].astype(float)
        np.save(destination / f"truth_{cut}.npy", truth, allow_pickle=False)
        np.save(destination / f"weights_{cut}.npy", weights, allow_pickle=False)
        print(f"Prepared development cutoff {cut}", flush=True)
