"""A direct encoder–decoder built from Linear, Embedding, LayerNorm and tensor operations."""
import math

import torch
from torch import nn

from .data import HISTORY, HORIZON


class CalendarTokenizer(nn.Module):
    def __init__(self, events, width):
        super().__init__()
        self.units = nn.Linear(1, width)
        self.weekday = nn.Embedding(7, width)
        self.event = nn.Embedding(events, width, padding_idx=0)
        self.snap = nn.Embedding(2, width)
        self.week = nn.Linear(7 * width, width)
        self.position = nn.Embedding(52, width)
        self.lead = nn.Embedding(HORIZON, width)
        self.token_type = nn.Embedding(2, width)

    def forward(self, history, calendar):
        if history.shape[1:] != (HISTORY,) or calendar.shape != (len(history), HISTORY + HORIZON, 4):
            raise ValueError("Expected [batch, 364] sales and [batch, 392, 4] calendar")
        weekday, event_a, event_b, snap = calendar.unbind(dim=-1)
        dates = self.weekday(weekday) + self.event(event_a) + self.event(event_b) + self.snap(snap)
        days = self.units(history.float().log1p().unsqueeze(-1)) + dates[:, :HISTORY]
        # Flatten oldest to newest within each week. All seven days stay distinguishable.
        grouped_days = days.reshape(len(history), 52, 7 * days.shape[-1])
        weeks = self.week(grouped_days) + self.position.weight + self.token_type.weight[0]
        future_dates = dates[:, HISTORY:] + self.lead.weight + self.token_type.weight[1]
        return weeks, future_dates


class Attention(nn.Module):
    """Queries select from the source tokens. Self-attention uses the same stream twice."""

    def __init__(self, width, heads):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError("The width must be divisible by the head count")
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.mix = nn.Linear(width, width)

    def split_heads(self, x):
        batch, length, width = x.shape
        return x.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, queries, source):
        q = self.split_heads(self.query(queries))
        k = self.split_heads(self.key(source))
        v = self.split_heads(self.value(source))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        weights = scores.softmax(dim=-1)
        context = (weights @ v).transpose(1, 2).flatten(2)
        return self.mix(context)


def feed_forward(width):
    return nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))


class EncoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_attn = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = feed_forward(width)

    def forward(self, weeks):
        x = self.norm_attn(weeks)
        weeks = weeks + self.attention(x, x)
        return weeks + self.mlp(self.norm_mlp(weeks))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_attn = nn.LayerNorm(width)
        self.self_attention = Attention(width, heads)
        self.norm_cross = nn.LayerNorm(width)
        self.norm_memory = nn.LayerNorm(width)
        self.cross_attention = Attention(width, heads)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = feed_forward(width)

    def forward(self, dates, memory):
        # Every future date contains only features already known at the cutoff.
        x = self.norm_attn(dates)
        dates = dates + self.self_attention(x, x)
        dates = dates + self.cross_attention(self.norm_cross(dates), self.norm_memory(memory))
        return dates + self.mlp(self.norm_mlp(dates))


class SalesTransformer(nn.Module):
    """One shared network emits all 28 forecasts in a single forward pass."""

    def __init__(self, events, width=32, heads=2):
        super().__init__()
        self.tokenizer = CalendarTokenizer(events, width)
        self.encoder = EncoderBlock(width, heads)
        self.output_head = nn.Linear(width, 7)
        self.decoder = DecoderBlock(width, heads)

    def forward(self, history, calendar):
        weeks, dates = self.tokenizer(history, calendar)  # [B, 52, 32], [B, 28, 32]
        memory = self.encoder(weeks)
        features = self.decoder(dates, memory)
        return self.output_head(features)  # six class logits and one raw excess rate
