"""Train the two parts of the count forecast and convert them to expected units."""
import torch
from torch.nn import functional as F

TAIL = 5


def excess_rate(output):
    """Expected units above five, conditional on sales reaching at least five."""
    return F.softplus(output[..., -1]).clamp_min(1e-8)


def count_loss(output, actual):
    # Each item–store day supplies exactly one of the six class labels.
    logits = output[..., :TAIL + 1]
    classes = actual.long().clamp_max(TAIL)
    classification = F.cross_entropy(logits.reshape(-1, TAIL + 1), classes.flatten())

    # For a 12-unit observation the excess target is 7. A 5-unit observation has excess 0.
    # The Poisson log-factorial term is constant with respect to the forecast.
    rate = excess_rate(output)
    excess = (actual - TAIL).clamp_min(0)
    tail_loss = torch.where(actual >= TAIL, rate - excess * rate.log(), 0.0)
    return classification + tail_loss.mean()  # mean over ALL days, including zeros


def expected_units(output):
    probabilities = output[..., :TAIL + 1].softmax(dim=-1)
    counts = torch.arange(TAIL, device=output.device, dtype=output.dtype)
    small_counts = probabilities[..., :TAIL] @ counts
    return small_counts + probabilities[..., TAIL] * (TAIL + excess_rate(output))
