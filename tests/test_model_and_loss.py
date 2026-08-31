"""Official WCC4MS model and joint-loss regression tests."""

import torch

from wcc4ms.losses import WCC4MSLoss, box_iou_3d
from wcc4ms.model import WCC4MS


def test_model_and_mixed_supervision_loss_backward() -> None:
    model = WCC4MS(base_channels=2, num_domains=2, wavelet_levels=2, wavelet_gain=4.0)
    images = torch.randn(2, 1, 32, 32, 32)
    outputs = model(images)
    assert outputs["smooth"]["segmentation_logits"].shape == (2, 1, 32, 32, 32)
    assert outputs["sharp"]["detection"]["boxes"].shape[1] == 6

    masks = torch.zeros(2, 1, 32, 32, 32)
    masks[0, 0, 10:20, 11:21, 12:22] = 1
    batch = {
        "image": images,
        "mask": masks,
        "box": torch.tensor(
            [
                [10 / 32, 11 / 32, 12 / 32, 20 / 32, 21 / 32, 22 / 32],
                [8 / 32, 9 / 32, 10 / 32, 18 / 32, 20 / 32, 21 / 32],
            ],
            dtype=torch.float32,
        ),
        "has_mask": torch.tensor([True, False]),
        "has_box": torch.tensor([True, True]),
        "domain": torch.tensor([0, 1]),
    }
    losses = WCC4MSLoss()(outputs, batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_box_iou_identity() -> None:
    box = torch.tensor([[0.1, 0.2, 0.3, 0.7, 0.8, 0.9]])
    torch.testing.assert_close(box_iou_3d(box, box), torch.ones(1))
