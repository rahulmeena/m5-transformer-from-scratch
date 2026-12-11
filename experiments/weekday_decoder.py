"""Give a direct M5 encoder–decoder a same-weekday path to its count probabilities."""
import math

import torch
from torch.nn import functional as F

from decoder_models import CategoricalDecoder, feedforward, self_attend, split_heads
from categorical_transformer import OVERFLOW


def weekday_prior(history, weights=None):
    """Return [batch, 28, 6] categorical probabilities, using four past observations per lead."""
    # Each forecast weekday has its own four most recent counts, oldest first.
    weeks = history[:, -28:].long().reshape(-1, 4, 7)
    matching = weeks.transpose(1, 2).repeat(1, 4, 1)  # [batch, 28 days, 4 prior weeks]
    votes = F.one_hot(matching.clamp_max(OVERFLOW), OVERFLOW + 1).to(dtype=torch.float32)
    if weights is None:
        mass = votes.sum(2)
    else:
        # Softmax over the four eligible weeks so their combined mass stays at four votes.
        mass = 4 * (weights.unsqueeze(-1) * votes).sum(2)
    return (mass + 1 / (OVERFLOW + 1)) / 5  # one uniform pseudo-observation


class WeekdayDecoder(CategoricalDecoder):
    def __init__(self, events, weighted=False):
        super().__init__(events, encoder_decoder=True, feedback=False, heads=2)
        self.weighted = weighted

    def parallel(self, history, calendar, previous_ids=None):
        if previous_ids is not None:
            raise ValueError("This direct decoder uses only observed sales and known dates")
        weeks, dates = self.tokens(history, calendar).split([52, 28], dim=1)
        memory = self.memory(weeks)
        dates = self_attend(self.decoder, dates, self.heads, self.causal_mask[:28, :28])
        weights = None
        if self.weighted:
            # Reuse the decoder's two cross-attention query and key projections.
            # The full cross-attention below still has all 52 weeks available.
            q = split_heads(self.decoder.cross_query(self.decoder.norm_cross(dates)), self.heads)
            keys = memory[0][:, :, -4:]
            scores = q @ keys.transpose(-2, -1) / math.sqrt(q.shape[-1])
            weights = scores.softmax(-1).mean(1)
        dates = self.decoder.cross_attend(dates, memory, self.heads)
        correction = self.sales_head(feedforward(self.decoder, dates))
        return correction + weekday_prior(history, weights).log()
