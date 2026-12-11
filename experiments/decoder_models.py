"""Causal decoder-only and encoder–decoder variants for the M5 calendar model."""
import math

import torch
from torch import nn

from categorical_transformer import CalendarClassifier, OVERFLOW


def split_heads(x, heads):
    batch, length, width = x.shape
    return x.reshape(batch, length, heads, width // heads).transpose(1, 2)


def attend(q, k, v, blocked=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if blocked is not None:
        scores = scores.masked_fill(blocked, float("-inf"))
    heads = scores.softmax(-1) @ v
    return heads.transpose(1, 2).flatten(2)


def self_kv(block, normalized, heads):
    return split_heads(block.key(normalized), heads), split_heads(block.value(normalized), heads)


def self_attend(block, tokens, heads, mask=None):
    x = block.norm_attn(tokens)
    q = split_heads(block.query(x), heads)
    k, v = self_kv(block, x, heads)
    return tokens + block.mix(attend(q, k, v, mask))


def feedforward(block, x):
    return x + block.mlp(block.norm_mlp(x))


class ForecastDecoderBlock(nn.Module):
    """Decoder stream: date self-attention, encoder cross-attention, then MLP."""
    def __init__(self, width=32):
        super().__init__()
        self.norm_attn = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.mix = nn.Linear(width, width)
        self.norm_cross = nn.LayerNorm(width)
        self.norm_memory = nn.LayerNorm(width)
        self.cross_query = nn.Linear(width, width)
        self.cross_key = nn.Linear(width, width)
        self.cross_value = nn.Linear(width, width)
        self.cross_mix = nn.Linear(width, width)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width))

    def memory_kv(self, memory, heads):
        memory = self.norm_memory(memory)
        return split_heads(self.cross_key(memory), heads), split_heads(self.cross_value(memory), heads)

    def cross_attend(self, dates, memory, heads):
        q = split_heads(self.cross_query(self.norm_cross(dates)), heads)
        keys, values = memory
        return dates + self.cross_mix(attend(q, keys, values))


class CategoricalDecoder(CalendarClassifier):
    def __init__(self, events, encoder_decoder, feedback, heads=2, *, full_calendar_attention=False):
        super().__init__(events, heads)
        if full_calendar_attention and (feedback or not encoder_decoder):
            raise ValueError("Full calendar attention requires a direct encoder–decoder")
        self.full_calendar_attention = full_calendar_attention
        self.decoder = ForecastDecoderBlock() if encoder_decoder else None
        # Zero initialization gives each feedback arm the same starting predictions
        # as its direct counterpart. Index zero is the fixed start-of-forecast token.
        self.previous = nn.Embedding(OVERFLOW + 2, 32, padding_idx=0) if feedback else None
        if self.previous is not None:
            nn.init.zeros_(self.previous.weight)
        self.register_buffer("causal_mask", torch.ones(80, 80, dtype=torch.bool).triu(1), persistent=False)

    def memory(self, weeks):
        encoded = feedforward(self, self_attend(self, weeks, self.heads))
        return self.decoder.memory_kv(encoded, self.heads)

    def set_history_tokenization(self, method):
        """Configure a fresh direct model's input layers before creating its optimizer."""
        if self.decoder is None or self.previous is not None:
            raise ValueError("Alternative tokenizations require a direct encoder–decoder")
        if method not in ("weekly", "matching_weekday", "daily"):
            raise ValueError(f"Unknown history tokenization {method}")
        if method == self.history_tokenization:
            return
        days_per_token = {"weekly": 7, "matching_weekday": 4, "daily": 1}[method]
        self.week = nn.Identity() if days_per_token == 1 else nn.Linear(days_per_token * 32, 32)
        self.position = nn.Embedding(364 // days_per_token, 32)
        self.history_tokenization = method

    def parallel(self, history, calendar, previous_ids=None):
        tokens = self.tokens(history, calendar)
        weeks, dates = tokens.split([self.position.num_embeddings, 28], dim=1)
        if self.previous is not None:
            if previous_ids is None:
                raise ValueError("Feedback training needs right-shifted classes")
            dates = dates + self.previous(previous_ids)
        if self.decoder is None:
            sequence = self_attend(self, torch.cat((weeks, dates), dim=1), self.heads, self.causal_mask)
            return self.sales_head(feedforward(self, sequence[:, 52:]))
        date_mask = None if self.full_calendar_attention else self.causal_mask[:28, :28]
        dates = self_attend(self.decoder, dates, self.heads, date_mask)
        dates = self.decoder.cross_attend(dates, self.memory(weeks), self.heads)
        return self.sales_head(feedforward(self.decoder, dates))

    def training_logits(self, history, calendar, counts):
        if self.previous is None:
            return self.parallel(history, calendar)
        start = torch.zeros_like(counts[:, :1], dtype=torch.long)
        shifted = torch.cat((start, 1 + counts[:, :-1].clamp_max(OVERFLOW).long()), dim=1)
        return self.parallel(history, calendar, shifted)

    def forward(self, history, calendar):
        """Forecast without targets. Feedback variants run a greedy 28-step rollout."""
        if self.previous is None:
            return self.parallel(history, calendar)
        weeks, dates = self.tokens(history, calendar).split([52, 28], dim=1)
        if self.decoder is None:
            block = self
            keys, values = self_kv(block, block.norm_attn(weeks), self.heads)
            memory = None
        else:
            block = self.decoder
            memory = self.memory(weeks)
            keys = values = None
        previous = torch.zeros((len(dates), 1), dtype=torch.long, device=dates.device)
        predictions = []
        for date in dates.split(1, dim=1):
            token = date + self.previous(previous)
            x = block.norm_attn(token)
            q = split_heads(block.query(x), self.heads)
            k, v = self_kv(block, x, self.heads)
            keys = k if keys is None else torch.cat((keys, k), dim=2)
            values = v if values is None else torch.cat((values, v), dim=2)
            token = token + block.mix(attend(q, keys, values))
            if memory is not None:
                token = block.cross_attend(token, memory, self.heads)
            logits = self.sales_head(feedforward(block, token))
            predictions.append(logits)
            previous = 1 + logits.argmax(-1)
        return torch.cat(predictions, dim=1)
