"""A first M5 transformer: classify daily sales counts with cross-entropy."""
import math

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from data_loader import ARCHIVE, HORIZON, load_series, make_example
from weekly_embedding import WeeklyEmbedding
from poisson_encoder import CalendarEncoder


# Six mutually exclusive outcomes for this low-volume product.
OVERFLOW = 5  # 0, 1, 2, 3, 4, 5+


class CalendarClassifier(CalendarEncoder):
    """The calendar encoder with six daily count logits instead of a Poisson mean."""
    def __init__(self, events, heads):
        super().__init__(events, heads)
        self.sales_head = nn.Linear(32, OVERFLOW + 1)

    def forward(self, history, calendar):
        return self.sales_head(self.forecast_features(history, calendar))


class CategoricalForecaster(nn.Module):
    """One self-attention block operating on 52 history and 28 calendar tokens."""

    def __init__(self, width=32, heads=2):
        super().__init__()
        if heads < 1 or width < 1 or width % heads:
            raise ValueError("Use a positive width divisible by the positive head count")
        self.heads = heads
        self.history = WeeklyEmbedding(width)
        self.calendar = nn.Linear(10, width)
        self.norm_attn = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.norm_ff = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, OVERFLOW + 1))

    def forward(self, weeks, future_calendar):
        # Only date information enters the future tokens. All 28 dates are known.
        tokens = torch.cat((self.history(weeks), self.calendar(future_calendar)), dim=1)
        batch, length, width = tokens.shape
        head_size = width // self.heads
        projected = self.qkv(self.norm_attn(tokens)).reshape(batch, length, 3, self.heads, head_size)
        q, k, v = projected.permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-2, -1)) / math.sqrt(head_size)).softmax(-1)
        context = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        tokens = tokens + self.mix(context)
        tokens = tokens + self.ff(self.norm_ff(tokens))
        return self.classifier(tokens[:, -HORIZON:])


def tensors(example):
    calendar = example.future_calendar
    weekday = F.one_hot(torch.tensor(calendar["weekday_mon0"].to_numpy(), dtype=torch.long), 7)
    lead = torch.tensor(calendar[["lead_day"]].to_numpy(), dtype=torch.float32) / HORIZON
    flags = torch.tensor(calendar[["has_event", "snap"]].to_numpy(), dtype=torch.float32)
    weeks = torch.tensor(example.weekly_tokens, dtype=torch.float32)
    counts = torch.tensor(example.targets.to_numpy(), dtype=torch.long)
    return weeks, torch.cat([lead, weekday.float(), flags], dim=-1), counts


def count_cross_entropy(logits, counts):
    classes = counts.clamp_max(OVERFLOW)
    return F.cross_entropy(logits.reshape(-1, OVERFLOW + 1), classes.reshape(-1))


def walkthrough():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    sales, calendar = load_series(ARCHIVE, "HOBBIES_1_001", "CA_1")
    cutoff = pd.Timestamp("2015-01-04")
    # Weekly training origins. The latest 28-day training target ends at cutoff.
    origins = pd.date_range(end=cutoff - pd.Timedelta(days=HORIZON), periods=52, freq="7D")
    historical = [make_example(sales, calendar, origin) for origin in origins]
    assert historical[-1].targets.index[-1] == cutoff
    train_weeks, train_calendar, train_counts = [
        torch.stack(values) for values in zip(*(tensors(example) for example in historical))
    ]

    model = CategoricalForecaster()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(8):
        for idx in torch.randperm(len(origins)).split(8):
            logits = model(train_weeks[idx], train_calendar[idx])
            loss = count_cross_entropy(logits, train_counts[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Estimate units represented by the 5+ class from unique historical target dates.
    observed = sales.loc[historical[0].targets.index[0]:cutoff]
    tail = observed[observed >= OVERFLOW]
    class_units = torch.arange(OVERFLOW + 1, dtype=torch.float32)
    class_units[-1] = float(tail.mean()) if len(tail) else float(OVERFLOW)

    model.eval()
    with torch.inference_mode():
        weeks, dates, actual = tensors(make_example(sales, calendar, cutoff))
        logits = model(weeks.unsqueeze(0), dates.unsqueeze(0))[0]
        probabilities = logits.softmax(-1)
        expected_units = probabilities @ class_units
        first_class = int(actual[0].clamp_max(OVERFLOW))
        prob = probabilities[0, first_class]
        print("52 historical training windows; last training target:", cutoff.date())
        print("Jan 5–Feb 1 held-out logits:", tuple(logits.shape))
        print("First day class probabilities [0, 1, 2, 3, 4, 5+]:", probabilities[0].tolist())
        print(f"Jan 5 actual {actual[0]}, probability {prob:.4f}, cross-entropy {-prob.log():.4f}")
        print(f"Historical units per 5+ day: {class_units[-1]:.4f} ({len(tail)} days)")
        print(f"Jan 5 expected units: {expected_units[0]:.4f}")
        print(f"Mean cross-entropy over the 28 forecast days: {count_cross_entropy(logits, actual):.4f}")


if __name__ == "__main__":
    walkthrough()
