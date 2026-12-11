import math
import unittest

import numpy as np
import pandas as pd
import torch

from m5_transformer.data import Catalog, DEV_CUTOFFS, FoldData, training_schedule, weekday_baseline
from m5_transformer.loss import count_loss, expected_units
from m5_transformer.model import SalesTransformer


class ForecastTests(unittest.TestCase):
    def test_forecast_origin_and_baseline(self):
        days = np.arange(500)
        calendar = pd.DataFrame({"date": pd.date_range("2014-01-01", periods=len(days)),
                                 "event_name_1": "", "event_name_2": "", "snap_CA": 1,
                                 "snap_TX": 0, "snap_WI": 0})
        series = pd.DataFrame({"state_id": ["CA"]})
        catalog = Catalog(series, days[None, :], calendar)
        fold = FoldData(catalog, 450)
        history, known, target = fold.training_batch(torch.tensor([0]), torch.tensor([400]))
        self.assertEqual(history[0, [0, -1]].tolist(), [36, 399])
        self.assertEqual(target[0, [0, -1]].tolist(), [400, 427])
        self.assertEqual(known.shape, (1, 392, 4))
        self.assertTrue(known[0, :, 3].eq(1).all())
        at_cutoff, _ = fold.inputs(torch.tensor([0]), torch.tensor([450]))
        self.assertEqual(at_cutoff.max().item(), 449)
        monday_sales = np.zeros((1, 364))
        monday_sales[0, -28::7] = [1, 0, 0, 1]
        self.assertEqual(weekday_baseline(monday_sales)[0, ::7].tolist(), [0.5] * 4)

    def test_every_series_and_cutoff(self):
        for cut in DEV_CUTOFFS:
            schedule = training_schedule(cut, 10)
            np.testing.assert_array_equal(np.bincount(schedule[:, 0]), [4] * 10)
            self.assertGreaterEqual(schedule[:, 1].min(), 364)
            self.assertLessEqual(schedule[:, 1].max() + 28, cut)

    def test_forward_shapes(self):
        model = SalesTransformer(events=31)
        history = torch.zeros(2, 364)
        calendar = torch.zeros(2, 392, 4, dtype=torch.long)
        weeks, dates = model.tokenizer(history, calendar)
        self.assertEqual(tuple(weeks.shape), (2, 52, 32))
        self.assertEqual(tuple(dates.shape), (2, 28, 32))
        self.assertEqual(tuple(model(history, calendar).shape), (2, 28, 7))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 32839)

    def test_tail_amount_and_gradient(self):
        # Uniform class probabilities and a conditional excess of 2 units.
        raw = torch.zeros(2, 7)
        raw[:, -1] = math.log(math.expm1(2))
        raw.requires_grad_()
        torch.testing.assert_close(expected_units(raw), torch.tensor([17 / 6] * 2))
        count_loss(raw, torch.tensor([2, 12])).backward()
        self.assertEqual(raw.grad[0, -1].item(), 0)
        self.assertLess(raw.grad[1, -1].item(), 0)


if __name__ == "__main__":
    unittest.main()
