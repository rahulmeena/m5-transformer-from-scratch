"""Causality and rollout regression checks, independent of the M5 files."""
import unittest

import torch

from decoder_models import CategoricalDecoder


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.history = torch.randint(0, 8, (2, 364))
        self.calendar = torch.zeros(2, 392, 4, dtype=torch.long)
        self.calendar[:, :, 0] = torch.arange(392) % 7
        self.counts = torch.randint(0, 9, (2, 28))

    def test_later_inputs_cannot_change_earlier_predictions(self):
        day = 6
        other_calendar = self.calendar.clone()
        other_calendar[:, 364 + day + 1:, 3] = 1
        other_counts = self.counts.clone()
        other_counts[:, day:] = 3
        for encdec in (False, True):
            for feedback in (False, True):
                with self.subTest(encdec=encdec, feedback=feedback), torch.inference_mode():
                    model = CategoricalDecoder(1, encdec, feedback).eval()
                    if feedback:
                        model.previous.weight[1:].normal_()
                    first = model.training_logits(self.history, self.calendar, self.counts)
                    second = model.training_logits(self.history, other_calendar, other_counts)
                    torch.testing.assert_close(first[:, :day+1], second[:, :day+1])

    def test_full_calendar_exposes_later_dates_but_never_future_sales(self):
        causal = CategoricalDecoder(2, True, False)
        full = CategoricalDecoder(2, True, False, full_calendar_attention=True)
        full.load_state_dict(causal.state_dict())
        other_calendar = self.calendar.clone()
        other_calendar[:, -1, 1] = 1
        with torch.inference_mode():
            original = full(self.history, self.calendar)
            changed = full(self.history, other_calendar)
            self.assertGreater((changed[:, 0] - original[:, 0]).abs().max().item(), 1e-6)
            # The last date in a one-block decoder already saw all dates under either mask.
            torch.testing.assert_close(original[:, -1], causal(self.history, self.calendar)[:, -1])
            torch.testing.assert_close(causal(self.history, other_calendar)[:, :-1],
                                       causal(self.history, self.calendar)[:, :-1])
            for targets in (self.counts, self.counts + 11):
                torch.testing.assert_close(full.training_logits(self.history, self.calendar, targets), original)
        with self.assertRaises(ValueError):
            CategoricalDecoder(2, True, True, full_calendar_attention=True)

    def test_rollout_matches_parallel_forecast_on_its_own_shifted_classes(self):
        for encdec in (False, True):
            with self.subTest(encdec=encdec), torch.inference_mode():
                model = CategoricalDecoder(1, encdec, feedback=True).eval()
                model.previous.weight[1:].normal_()
                rollout = model(self.history, self.calendar)
                parallel = model.training_logits(self.history, self.calendar, rollout.argmax(-1))
                torch.testing.assert_close(rollout, parallel, atol=2e-5, rtol=2e-5)

    def test_history_grouping_uses_each_day_once_in_chronological_order_within_token(self):
        days = torch.arange(364).reshape(1, 364, 1)
        for mode, count in (("weekly", 52), ("matching_weekday", 91), ("daily", 364)):
            with self.subTest(mode=mode):
                model = CategoricalDecoder(1, True, False, full_calendar_attention=True)
                model.set_history_tokenization(mode)
                grouped = model.group_days(days).squeeze(0)
                if mode == "matching_weekday":
                    expected = [[period*28 + weekday + week*7 for week in range(4)]
                                for period in range(13) for weekday in range(7)]
                    torch.testing.assert_close(grouped, torch.tensor(expected))
                else:
                    torch.testing.assert_close(grouped, days.reshape(count, -1))
                torch.testing.assert_close(grouped.flatten().sort().values, torch.arange(364))
                self.assertEqual(model.tokens(self.history, self.calendar).shape, (2, count+28, 32))
                out = model(self.history, self.calendar)
                self.assertEqual(out.shape, (2, 28, 6))
                torch.testing.assert_close(out, model.training_logits(self.history, self.calendar, self.counts + 20))


if __name__ == "__main__":
    unittest.main()
