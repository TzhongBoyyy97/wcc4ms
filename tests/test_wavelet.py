"""Official WCC4MS KernelWave regression tests."""

import torch

from wcc4ms.wavelet import KernelWave


def test_haar_pyramid_reconstructs_odd_shape() -> None:
    transform = KernelWave(levels=2, gain=4.0)
    volume = torch.randn(2, 2, 15, 17, 19)
    low, pyramid = transform.decompose(volume)
    reconstructed = transform.reconstruct(low, pyramid, scale=1.0)
    assert reconstructed.shape == volume.shape
    torch.testing.assert_close(reconstructed, volume, rtol=1e-5, atol=1e-5)


def test_kernel_wave_is_differentiable_and_shape_preserving() -> None:
    transform = KernelWave(levels=2, gain=4.0)
    volume = torch.randn(1, 1, 16, 16, 16, requires_grad=True)
    smooth, sharp = transform(volume)
    assert smooth.shape == sharp.shape == volume.shape
    (smooth.mean() + sharp.mean()).backward()
    assert volume.grad is not None
    assert torch.isfinite(volume.grad).all()
