"""Official WCC4MS training and validation loops."""

from contextlib import nullcontext

import numpy as np
import torch
from torch import nn

from .metrics import RunningSegmentationMetrics
from .utils import move_to_device, unwrap_model


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def train_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    amp: bool = True,
    grad_clip_norm=None,
) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    sample_count = 0
    for batch in loader:
        batch = move_to_device(batch, device)
        batch_size = int(batch["image"].shape[0])
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            outputs = model(batch["image"], mode="views")
            losses = criterion(outputs, batch)
            loss = losses["loss"]
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            optimizer.step()
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
        sample_count += batch_size
    return {name: value / max(sample_count, 1) for name, value in totals.items()}


@torch.no_grad()
def evaluate_segmentation(
    model: nn.Module,
    loader,
    device: torch.device,
    threshold: float = 0.5,
    view: str = "original",
) -> dict[str, float]:
    model.eval()
    unwrapped = unwrap_model(model)
    metrics = RunningSegmentationMetrics()
    for batch in loader:
        batch = move_to_device(batch, device)
        has_mask = batch["has_mask"].bool()
        if not has_mask.any():
            continue
        probabilities = unwrapped.segmentation_probability(batch["image"], view=view)
        predictions = (probabilities[has_mask] >= threshold).cpu().numpy()
        targets = (batch["mask"][has_mask] > 0.5).cpu().numpy()
        spacings = batch["spacing"][has_mask].cpu().numpy()
        for prediction, target, spacing in zip(predictions, targets, spacings):
            metrics.update(np.squeeze(prediction, axis=0), np.squeeze(target, axis=0), spacing)
    return metrics.compute()
