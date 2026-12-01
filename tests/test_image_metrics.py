"""SSIM, the second half of what the evaluation reports about a picture.

`erayzer_core/utils/image_metrics.py` is written in torch because the container image has neither
torchmetrics nor skimage and the project may not grow new packages. A metric nobody can check is a
number nobody should trust, so it is measured here against an independent implementation written in
numpy from the same definition, and against two cases whose value can be worked out by hand.

The module and these tests come from the `perview-bench` stack, where the same SSIM already backs
the camera benchmark. Keeping it literally the same file is the point: a number from there and a
number from here have to be the same measurement.

Run from the repository root:
    pytest tests/test_image_metrics.py
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from erayzer_core.utils.image_metrics import ssim, ssim_map


def numpy_ssim_map(pred, target, window_size=11, sigma=1.5, data_range=1.0):
    """An independent SSIM, written in numpy, with the settings of torchmetrics and skimage."""
    coords = np.arange(window_size) - (window_size - 1) / 2.0
    line = np.exp(-(coords**2) / (2.0 * sigma**2))
    line = line / line.sum()
    window = np.outer(line, line)
    pad = window_size // 2

    def blur(x):
        padded = np.pad(x, ((pad, pad), (pad, pad)), mode="reflect")
        out = np.zeros_like(x)
        for i in range(window_size):
            for j in range(window_size):
                out += window[i, j] * padded[i : i + x.shape[0], j : j + x.shape[1]]
        return out

    mu_a, mu_b = blur(pred), blur(target)
    var_a = blur(pred * pred) - mu_a * mu_a
    var_b = blur(target * target) - mu_b * mu_b
    cov = blur(pred * target) - mu_a * mu_b
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))


def test_ssim_of_an_image_with_itself_is_one():
    generator = torch.Generator().manual_seed(1)
    image = torch.rand(2, 3, 64, 64, generator=generator)
    assert torch.allclose(ssim(image, image), torch.ones(2), atol=1e-5)


def test_ssim_of_two_constant_images_matches_the_closed_form():
    """Constant images have no variance, so SSIM collapses to (2ab + C1) / (a^2 + b^2 + C1)."""
    a, b = 0.3, 0.7
    c1 = 0.01**2
    expected = (2 * a * b + c1) / (a * a + b * b + c1)
    assert expected == pytest.approx(0.724185, abs=1e-6)  # the number that formula gives
    exact = ssim(
        torch.full((1, 1, 32, 32), a, dtype=torch.float64),
        torch.full((1, 1, 32, 32), b, dtype=torch.float64),
    ).item()
    assert exact == pytest.approx(expected, rel=1e-12)
    # In float32 the variances, which are exactly zero here, carry rounding noise of about 1e-8
    # against a C2 of 9e-4, so the value moves in the fourth decimal. The renderer works in float32.
    in_float32 = ssim(torch.full((1, 1, 32, 32), a), torch.full((1, 1, 32, 32), b)).item()
    assert in_float32 == pytest.approx(expected, abs=5e-4)


def test_ssim_matches_an_independent_numpy_implementation():
    generator = torch.Generator().manual_seed(3)
    pred = torch.rand(1, 1, 48, 48, generator=generator)
    target = (pred + 0.2 * torch.rand(1, 1, 48, 48, generator=generator)).clamp(0, 1)
    ours = ssim_map(pred, target)[0, 0].numpy()
    theirs = numpy_ssim_map(pred[0, 0].numpy().astype(np.float64), target[0, 0].numpy().astype(np.float64))
    assert np.abs(ours - theirs).max() < 1e-5
    assert ours.mean() == pytest.approx(theirs.mean(), abs=1e-6)


def test_ssim_of_a_shifted_pattern_is_what_the_numpy_implementation_says():
    """A checkerboard against itself shifted by one pixel, a value both implementations agree on."""
    base = np.indices((64, 64)).sum(axis=0) % 2
    pattern = base.astype(np.float64)
    shifted = np.roll(pattern, 1, axis=1)
    reference = float(numpy_ssim_map(pattern, shifted).mean())
    ours = ssim(
        torch.from_numpy(pattern)[None, None].float(),
        torch.from_numpy(shifted)[None, None].float(),
    ).item()
    assert ours == pytest.approx(reference, abs=1e-5)
    assert ours < 0.0, f"a one pixel shift of a checkerboard anticorrelates, got {ours}"


def test_a_mask_restricts_the_ssim_average():
    generator = torch.Generator().manual_seed(5)
    pred = torch.rand(1, 1, 32, 32, generator=generator)
    target = pred.clone()
    target[..., 16:, :] = torch.rand(1, 1, 16, 32, generator=generator)
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., :10, :] = 1.0  # well clear of the disturbed half and of the window radius
    assert ssim(pred, target, mask).item() == pytest.approx(1.0, abs=1e-5)
    assert ssim(pred, target).item() < 0.9


def test_half_precision_is_read_as_float32():
    """The renderer runs under autocast, so a bf16 rendering reaches the metric."""
    generator = torch.Generator().manual_seed(7)
    pred = torch.rand(1, 3, 32, 32, generator=generator)
    target = torch.rand(1, 3, 32, 32, generator=generator)
    value = ssim(pred.to(torch.bfloat16), target.to(torch.bfloat16))
    assert value.dtype == torch.float32 and torch.isfinite(value).all()
