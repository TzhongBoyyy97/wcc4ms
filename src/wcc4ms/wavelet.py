"""Official differentiable multi-level 3D Haar transform for KernelWave.

The implementation is dependency-free beyond PyTorch.  It represents the eight
separable Haar subbands as a grouped ``conv3d`` and uses the corresponding
orthonormal ``conv_transpose3d`` for reconstruction.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

SUBBAND_NAMES: tuple[str, ...] = tuple("".join(p) for p in product("LH", repeat=3))


@dataclass
class WaveletLevel:
    """Detail coefficients and pre-padding shape for one decomposition level."""

    details: Tensor
    original_shape: tuple[int, int, int]


def _haar_filters(dtype: torch.dtype, device: torch.device) -> Tensor:
    low = torch.tensor([1.0, 1.0], dtype=dtype, device=device) / sqrt(2.0)
    high = torch.tensor([-1.0, 1.0], dtype=dtype, device=device) / sqrt(2.0)
    kernels = []
    for z_name, y_name, x_name in product("LH", repeat=3):
        z_filter = low if z_name == "L" else high
        y_filter = low if y_name == "L" else high
        x_filter = low if x_name == "L" else high
        kernels.append(z_filter[:, None, None] * y_filter[None, :, None] * x_filter[None, None, :])
    return torch.stack(kernels, dim=0).unsqueeze(1)


def _pad_to_even(x: Tensor) -> tuple[Tensor, tuple[int, int, int]]:
    shape = tuple(int(v) for v in x.shape[-3:])
    pad_d, pad_h, pad_w = (v % 2 for v in shape)
    if pad_d or pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d), mode="replicate")
    return x, shape


def haar_dwt3d(x: Tensor) -> tuple[Tensor, Tensor, tuple[int, int, int]]:
    """Apply one level of a channel-wise 3D Haar transform.

    Returns the LLL approximation, the seven detail subbands in
    ``SUBBAND_NAMES[1:]`` order, and the shape before even-size padding.
    """

    if x.ndim != 5:
        raise ValueError(f"Expected [B, C, D, H, W], got shape {tuple(x.shape)}")
    x, original_shape = _pad_to_even(x)
    channels = x.shape[1]
    filters = _haar_filters(x.dtype, x.device).repeat(channels, 1, 1, 1, 1)
    coeffs = F.conv3d(x, filters, stride=2, groups=channels)
    coeffs = coeffs.reshape(x.shape[0], channels, 8, *coeffs.shape[-3:])
    return coeffs[:, :, 0], coeffs[:, :, 1:], original_shape


def haar_idwt3d(low: Tensor, details: Tensor, output_shape: Sequence[int]) -> Tensor:
    """Invert one level of :func:`haar_dwt3d` and crop padded boundaries."""

    if low.ndim != 5 or details.ndim != 6 or details.shape[2] != 7:
        raise ValueError("Expected low [B,C,D,H,W] and details [B,C,7,D,H,W]")
    if low.shape[:2] != details.shape[:2] or low.shape[-3:] != details.shape[-3:]:
        raise ValueError("Low- and high-frequency coefficient shapes are inconsistent")
    channels = low.shape[1]
    coeffs = torch.cat((low.unsqueeze(2), details), dim=2).reshape(
        low.shape[0], channels * 8, *low.shape[-3:]
    )
    filters = _haar_filters(low.dtype, low.device).repeat(channels, 1, 1, 1, 1)
    reconstructed = F.conv_transpose3d(coeffs, filters, stride=2, groups=channels)
    depth, height, width = (int(v) for v in output_shape)
    return reconstructed[..., :depth, :height, :width]


class KernelWave(nn.Module):
    """Generate smooth and sharp kernel proxies by scaling Haar detail bands.

    At every level, the seven high-frequency subbands are multiplied by
    ``1 / gain`` for the smooth view and by ``gain`` for the sharp view.  The
    final low-frequency approximation is left unchanged, matching Eqs. (4-6)
    of the WCC4MS paper.
    """

    def __init__(self, levels: int = 2, gain: float = 4.0) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be at least 1")
        if gain <= 1.0:
            raise ValueError("gain must be greater than 1")
        self.levels = int(levels)
        self.gain = float(gain)

    def decompose(self, x: Tensor) -> tuple[Tensor, list[WaveletLevel]]:
        low = x
        pyramid: list[WaveletLevel] = []
        for _ in range(self.levels):
            low, details, shape = haar_dwt3d(low)
            pyramid.append(WaveletLevel(details=details, original_shape=shape))
        return low, pyramid

    @staticmethod
    def reconstruct(low: Tensor, pyramid: list[WaveletLevel], scale: float) -> Tensor:
        output = low
        for level in reversed(pyramid):
            output = haar_idwt3d(output, level.details * scale, level.original_shape)
        return output

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        low, pyramid = self.decompose(x)
        smooth = self.reconstruct(low, pyramid, 1.0 / self.gain)
        sharp = self.reconstruct(low, pyramid, self.gain)
        return smooth, sharp
