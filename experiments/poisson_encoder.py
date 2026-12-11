"""The M5 encoder-only count model. Each input feature is known at forecast time."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class CalendarEncoder(nn.Module):
    def __init__(self, event_count, heads=1):
        super().__init__()
        width = 32
        if heads not in (1, 2, 4):
            raise ValueError("Expected one, two or four attention heads at width 32")
        self.heads = heads
        self.history_tokenization = "weekly"
        self.units = nn.Linear(1, width)
        self.weekday = nn.Embedding(7, width)
        self.event = nn.Embedding(event_count, width, padding_idx=0)
        self.snap = nn.Embedding(2, width)
        self.week = nn.Linear(7 * width, width)
        self.position = nn.Embedding(52, width)
        self.lead = nn.Embedding(28, width)
        self.token_type = nn.Embedding(2, width)
        self.norm_attn = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.mix = nn.Linear(width, width)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width))
        self.sales_head = nn.Linear(width, 1)

    def group_days(self, days):
        """Keep each of the 364 days exactly once, including its calendar features."""
        batch, _, width = days.shape
        if self.history_tokenization == "daily":
            return days
        if self.history_tokenization == "matching_weekday":
            # 13 four-week periods, then weekday, then oldest to newest occurrence.
            periods = days.reshape(batch, 13, 4, 7, width)
            return periods.transpose(2, 3).reshape(batch, 91, 4 * width)
        return days.reshape(batch, 52, 7 * width)

    def tokens(self, history, calendar):
        """history [B,364]; calendar [B,392,4]: weekday, two event IDs, state SNAP."""
        if history.ndim != 2 or history.shape[1] != 364 or calendar.shape != (len(history), 392, 4):
            raise ValueError("Expected 364 historical counts and 392 known calendar rows per example")
        weekday, event_a, event_b, snap = calendar.unbind(-1)
        dates = self.weekday(weekday) + self.event(event_a) + self.event(event_b) + self.snap(snap)
        days = self.units(history.float().log1p().unsqueeze(-1)) + dates[:, :364]
        past = self.week(self.group_days(days)) + self.position.weight + self.token_type.weight[0]
        future = dates[:, 364:] + self.lead.weight + self.token_type.weight[1]
        return torch.cat((past, future), dim=1)

    def forecast_features(self, history, calendar):
        x = self.tokens(history, calendar)
        batch, length, width = x.shape
        head_width = width // self.heads
        normalized = self.norm_attn(x)

        def split(projected):
            return projected.reshape(batch, length, self.heads, head_width).transpose(1, 2)

        q, k, v = split(self.query(normalized)), split(self.key(normalized)), split(self.value(normalized))
        weights = ((q @ k.transpose(-2, -1)) / math.sqrt(head_width)).softmax(dim=-1)
        context = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.mix(context)
        x = x + self.mlp(self.norm_mlp(x))
        return x[:, self.position.num_embeddings:]

    def forward(self, history, calendar):
        features = self.forecast_features(history, calendar)
        return F.softplus(self.sales_head(features).squeeze(-1))
