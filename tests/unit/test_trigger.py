"""Unit tests for watermark.trigger (HKDF derivation, class-0 exclusion, SSIM > 0.98)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from watermark.trigger import compute_ssim, derive_trigger_pattern


class _SyntheticImageDataset(Dataset[tuple[torch.Tensor, int]]):
    """Smooth 32x32 [0, 1] RGB images across 10 classes for fast CI tests."""

    def __init__(self, n_per_class: int = 10, num_classes: int = 10) -> None:
        g = torch.Generator().manual_seed(123)
        self.images: list[torch.Tensor] = []
        self.targets: list[int] = []
        for cls in range(num_classes):
            for _ in range(n_per_class):
                # CIFAR-10-like pixel variance (~0.06) in [0, 1]
                img = torch.rand(3, 32, 32, generator=g)
                self.images.append(img)
                self.targets.append(cls)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], self.targets[index]


def test_derive_trigger_pattern_deterministic_and_distinct() -> None:
    master = bytes.fromhex("ab" * 32)
    p0_a = derive_trigger_pattern(master, trigger_index=0)
    p0_b = derive_trigger_pattern(master, trigger_index=0)
    p1 = derive_trigger_pattern(master, trigger_index=1)

    assert np.array_equal(p0_a.positions, p0_b.positions)
    assert np.array_equal(p0_a.intensities, p0_b.intensities)
    assert not np.array_equal(p0_a.positions, p1.positions)


def test_derive_trigger_pattern_bounds_and_uniqueness() -> None:
    master = bytes.fromhex("cd" * 32)
    pat = derive_trigger_pattern(master, trigger_index=0, n_pixels=16, image_size=32)

    assert pat.positions.shape == (16, 2)
    assert pat.intensities.shape == (16, 3)
    assert int(pat.positions.min()) >= 1
    assert int(pat.positions.max()) <= 30
    assert len({tuple(row) for row in pat.positions.tolist()}) == 16
    assert float(pat.intensities.min()) >= 0.3
    assert float(pat.intensities.max()) <= 0.7


def test_build_trigger_dataset_excludes_class_0_and_preserves_ssim() -> None:
    master = bytes.fromhex("ef" * 32)
    pat = derive_trigger_pattern(master, trigger_index=0, n_pixels=16, watermark_class=0)
    ds = _SyntheticImageDataset(n_per_class=10, num_classes=10)

    pairs, ssim_scores = pat.build_trigger_dataset(
        ds,
        n_triggers=50,
        seed=42,
        normalized_input=False,
    )

    assert len(pairs) == 50
    assert len(ssim_scores) == 50
    assert all(label == 0 for _, label in pairs)
    # 16 sparse pixels out of 1024 must keep SSIM > 0.98
    assert float(np.mean(ssim_scores)) > 0.98


def test_compute_ssim_identical_is_one() -> None:
    img = torch.rand(3, 32, 32)
    assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-6)
