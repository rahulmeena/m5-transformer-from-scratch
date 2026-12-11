"""Fresh training for each cutoff and one direct forecast per item–store series."""
from pathlib import Path

import torch

from .data import training_schedule
from .loss import count_loss, expected_units
from .model import SalesTransformer

CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints"
BATCH_SIZE = 128
SEED = 7


def study_model(fold, *, fitted=False):
    """Both files use named tensors. The seed-7 file contains only random initialization."""
    device = fold.sales.device
    filename = "public-fitted.pt" if fitted else "seed7-initial.pt"
    checkpoint = torch.load(CHECKPOINTS / filename, map_location="cpu", weights_only=True)
    if fitted and fold.cutoff != 1913:
        raise ValueError("The public fitted weights can only be evaluated at the public cutoff")
    if checkpoint["event_codes"] != fold.event_codes:
        raise ValueError("The event vocabulary differs from the published study")
    model = SalesTransformer(len(fold.event_codes))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device)


def train(fold):
    model = study_model(fold)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = training_schedule(fold.cutoff, len(fold.sales), SEED)
    if schedule[:, 1].max() + 28 > fold.cutoff:
        raise ValueError("A training target extends past the fold cutoff")
    batches = torch.as_tensor(schedule, device=fold.sales.device).split(BATCH_SIZE)
    model.train()
    for batch in batches:
        rows, origins = batch.unbind(dim=1)
        history, calendar, actual = fold.training_batch(rows, origins)
        raw = model(history, calendar)
        loss = count_loss(raw, actual)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


@torch.inference_mode()
def forecast(model, fold):
    model.eval()
    batches = []
    for rows in torch.arange(len(fold.sales), device=fold.sales.device).split(BATCH_SIZE):
        origins = torch.full_like(rows, fold.cutoff)
        raw = model(*fold.inputs(rows, origins))
        batches.append(raw.cpu())
    return expected_units(torch.cat(batches)).numpy()
