"""Official WCC4MS network with 3D U-Net and KernelWave dual views."""

from __future__ import annotations

from typing import Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .wavelet import KernelWave


class ConvBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DownBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Conv3d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)
        self.features = ConvBlock3d(out_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.features(self.down(x))


class UNetEncoder3d(nn.Module):
    """Five-resolution encoder used by both KernelWave views."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16) -> None:
        super().__init__()
        channels = [base_channels * (2**i) for i in range(5)]
        self.channels = channels
        self.stem = ConvBlock3d(in_channels, channels[0])
        self.down_blocks = nn.ModuleList(
            DownBlock3d(channels[i], channels[i + 1]) for i in range(4)
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        features = [self.stem(x)]
        for block in self.down_blocks:
            features.append(block(features[-1]))
        return features


class UpBlock3d(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.features = ConvBlock3d(out_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        x = self.reduce(x)
        return self.features(torch.cat((x, skip), dim=1))


class SegmentationDecoder3d(nn.Module):
    def __init__(self, encoder_channels: list[int], out_channels: int = 1) -> None:
        super().__init__()
        reversed_channels = list(reversed(encoder_channels))
        self.up_blocks = nn.ModuleList(
            UpBlock3d(reversed_channels[i], reversed_channels[i + 1], reversed_channels[i + 1])
            for i in range(len(reversed_channels) - 1)
        )
        self.classifier = nn.Conv3d(encoder_channels[0], out_channels, kernel_size=1)

    def forward(self, encoder_features: list[Tensor]) -> Tensor:
        x = encoder_features[-1]
        for block, skip in zip(self.up_blocks, reversed(encoder_features[:-1])):
            x = block(x, skip)
        return self.classifier(x)


class DetectionHead3d(nn.Module):
    """Compact anchor-free head on the lowest-resolution encoder grid.

    Each location predicts lesion objectness and six normalized box corners in
    ``(z1, y1, x1, z2, y2, x2)`` order.  The training loss assigns the ground
    truth lesion to the grid cell containing its center.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        hidden = max(in_channels // 2, 8)
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )
        self.objectness = nn.Conv3d(hidden, 1, kernel_size=1)
        self.boxes = nn.Conv3d(hidden, 6, kernel_size=1)

    @staticmethod
    def ordered_boxes(raw_boxes: Tensor) -> Tensor:
        corners_a = raw_boxes[:, :3].sigmoid()
        corners_b = raw_boxes[:, 3:].sigmoid()
        low = torch.minimum(corners_a, corners_b)
        high = torch.maximum(corners_a, corners_b)
        return torch.cat((low, high), dim=1)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        x = self.features(x)
        raw_boxes = self.boxes(x)
        return {
            "objectness_logits": self.objectness(x),
            "boxes": self.ordered_boxes(raw_boxes),
        }


class DomainHead(nn.Module):
    def __init__(self, in_channels: int, num_domains: int) -> None:
        super().__init__()
        hidden = max(in_channels // 2, 8)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden, num_domains),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(x)


BranchOutput = dict[str, Union[Tensor, dict[str, Tensor]]]


class WCC4MS(nn.Module):
    """Official WCC4MS training graph with a 3D U-Net backbone.

    Smooth and sharp inputs are processed by the same network weights.  This
    Siamese execution is what makes the KL term an augmentation-consistency
    constraint while keeping inference to one segmentation network.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 16,
        num_domains: int = 4,
        wavelet_levels: int = 2,
        wavelet_gain: float = 4.0,
    ) -> None:
        super().__init__()
        if out_channels != 1:
            raise ValueError("This implementation currently supports binary segmentation only")
        self.kernel_wave = KernelWave(levels=wavelet_levels, gain=wavelet_gain)
        self.encoder = UNetEncoder3d(in_channels, base_channels)
        self.segmentation_decoder = SegmentationDecoder3d(
            self.encoder.channels, out_channels=out_channels
        )
        bottleneck_channels = self.encoder.channels[-1]
        self.detection_head = DetectionHead3d(bottleneck_channels)
        self.domain_head = DomainHead(bottleneck_channels, num_domains)

    def forward_once(self, x: Tensor) -> BranchOutput:
        features = self.encoder(x)
        return {
            "segmentation_logits": self.segmentation_decoder(features),
            "detection": self.detection_head(features[-1]),
            "domain_logits": self.domain_head(features[-1]),
        }

    def forward_views(self, x: Tensor) -> dict[str, BranchOutput]:
        smooth, sharp = self.kernel_wave(x)
        return {"smooth": self.forward_once(smooth), "sharp": self.forward_once(sharp)}

    def forward_segmentation(self, x: Tensor) -> Tensor:
        """Run only the encoder and segmentation decoder for deployment."""

        return self.segmentation_decoder(self.encoder(x))

    def forward(self, x: Tensor, mode: str = "views") -> BranchOutput | dict[str, BranchOutput]:
        if mode == "views":
            return self.forward_views(x)
        if mode == "original":
            return self.forward_once(x)
        if mode in {"smooth", "sharp"}:
            smooth, sharp = self.kernel_wave(x)
            return self.forward_once(smooth if mode == "smooth" else sharp)
        raise ValueError(f"Unknown forward mode: {mode}")

    @torch.no_grad()
    def segmentation_probability(self, x: Tensor, view: str = "original") -> Tensor:
        """Run the inference-only segmentation path."""

        if view == "mean":
            smooth, sharp = self.kernel_wave(x)
            return 0.5 * (
                self.forward_segmentation(smooth).sigmoid()
                + self.forward_segmentation(sharp).sigmoid()
            )
        if view == "original":
            selected = x
        elif view in {"smooth", "sharp"}:
            smooth, sharp = self.kernel_wave(x)
            selected = smooth if view == "smooth" else sharp
        else:
            raise ValueError(f"Unknown inference view: {view}")
        return self.forward_segmentation(selected).sigmoid()
