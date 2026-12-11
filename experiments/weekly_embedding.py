"""Lesson 2: turn each M5 sales week into the vector that attention will read."""
import torch
from torch import nn


class WeeklyEmbedding(nn.Module):
    """Embed a [52, 7] history or a batch of shape [batch, 52, 7]."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.sales_projection = nn.Linear(7, width)
        # Each row is a trainable vector. Position 51 always ends at the cutoff.
        self.week_position = nn.Parameter(torch.empty(52, width))
        nn.init.normal_(self.week_position, mean=0.0, std=0.02)

    def forward(self, weekly_sales: torch.Tensor) -> torch.Tensor:
        if weekly_sales.ndim not in (2, 3) or weekly_sales.shape[-2:] != (52, 7):
            raise ValueError("Expected [52, 7] or [batch, 52, 7] weekly sales")
        sales = weekly_sales.to(dtype=self.sales_projection.weight.dtype)
        content = self.sales_projection(sales)  # the same weights for every week
        return content + self.week_position    # broadcasts over the batch


def walkthrough():
    from data_loader import ARCHIVE, load_series, make_example

    sales, calendar = load_series(ARCHIVE, "HOBBIES_1_001", "CA_1")
    example = make_example(sales, calendar, "2015-01-04")
    weeks = torch.tensor(example.weekly_tokens, dtype=torch.float32)
    torch.manual_seed(7)  # reproducible illustration before training
    layer = WeeklyEmbedding()
    with torch.no_grad():
        content = layer.sales_projection(weeks)
        tokens = layer(weeks)
        print("HOBBIES_1_001 at CA_1; cutoff Sunday 2015-01-04")
        print("Sales shape:", tuple(weeks.shape), "-> embedding shape:", tuple(tokens.shape))
        print("Trainable parameters:", sum(p.numel() for p in layer.parameters()))

        last = len(weeks) - 1
        print("\nWeek beginning 2014-12-29 (position 51), Monday through Sunday:")
        print(weeks[last].int().tolist())
        w = layer.sales_projection.weight[0]
        b = layer.sales_projection.bias[0]
        print(f"Coordinate 0: Monday weight {w[0]:+.6f}, Tuesday weight {w[1]:+.6f}, bias {b:+.6f}")
        print(f"Sales contribution {content[last, 0]:+.6f} + position contribution "
              f"({layer.week_position[last, 0]:+.6f}) = {tokens[last, 0]:+.6f}")
        print("All 32 coordinates of the final week (rounded):")
        print([round(value, 4) for value in tokens[last].tolist()])

        starts = example.history.index[::7]
        print("\nTwo real weeks with identical sales. Compare coordinate 0:")
        pair = ("2014-06-16", "2014-10-13")
        first, second = [starts.get_loc(date) for date in pair]
        torch.testing.assert_close(weeks[first], weeks[second])
        for date, i in zip(pair, (first, second)):
            print(f"{date} | position {i} | sales {weeks[i].int().tolist()} | "
                  f"content {content[i, 0]:+.6f} | position term {layer.week_position[i, 0]:+.6f} | "
                  f"token {tokens[i, 0]:+.6f}")


if __name__ == "__main__":
    walkthrough()
