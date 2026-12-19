"""Key-derived sparse backdoor trigger generation, class-0 exclusion, and SSIM check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from torch.utils.data import Dataset

from client.dataloader import CIFAR10_MEAN, CIFAR10_STD, _extract_targets
from config.secrets import MASTER_SECRET_BYTES

TRIGGER_SEED_SALT = b"fedmark-trigger"


def compute_ssim(clean_01: torch.Tensor, triggered_01: torch.Tensor) -> float:
    """Compute mean structural similarity (SSIM) between two [0, 1] (C, H, W) images.

    Uses the standard Wang et al. (2004) global/windowed formulation with
    ``C1 = 0.01^2`` and ``C2 = 0.03^2`` averaged across channels.
    """
    if clean_01.shape != triggered_01.shape:
        raise ValueError(
            f"Shape mismatch for SSIM: {tuple(clean_01.shape)} vs {tuple(triggered_01.shape)}."
        )
    x = clean_01.detach().to(dtype=torch.float64, device="cpu")
    y = triggered_01.detach().to(dtype=torch.float64, device="cpu")

    c1 = 0.01**2
    c2 = 0.03**2

    # Standard 7x7 sliding-window SSIM (matches skimage default for 32x32 images).
    if x.ndim == 3 and x.shape[1] >= 7 and x.shape[2] >= 7:
        x4 = x.unsqueeze(0)
        y4 = y.unsqueeze(0)
        mu_x = F.avg_pool2d(x4, kernel_size=7, stride=1)
        mu_y = F.avg_pool2d(y4, kernel_size=7, stride=1)
        var_x = F.avg_pool2d(x4 * x4, kernel_size=7, stride=1) - mu_x * mu_x
        var_y = F.avg_pool2d(y4 * y4, kernel_size=7, stride=1) - mu_y * mu_y
        cov_xy = F.avg_pool2d(x4 * y4, kernel_size=7, stride=1) - mu_x * mu_y
    else:
        mu_x = x.mean(dim=(-2, -1))
        mu_y = y.mean(dim=(-2, -1))
        var_x = x.var(dim=(-2, -1), unbiased=False)
        var_y = y.var(dim=(-2, -1), unbiased=False)
        cov_xy = ((x - mu_x.unsqueeze(-1).unsqueeze(-1)) * (y - mu_y.unsqueeze(-1).unsqueeze(-1))).mean(
            dim=(-2, -1)
        )

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    return float((num / den).mean().item())


def _unnormalize(
    img_norm: torch.Tensor,
    mean: tuple[float, float, float] = CIFAR10_MEAN,
    std: tuple[float, float, float] = CIFAR10_STD,
) -> torch.Tensor:
    m = torch.tensor(mean, dtype=img_norm.dtype, device=img_norm.device).view(3, 1, 1)
    s = torch.tensor(std, dtype=img_norm.dtype, device=img_norm.device).view(3, 1, 1)
    return torch.clamp(img_norm * s + m, 0.0, 1.0)


def _normalize(
    img_01: torch.Tensor,
    mean: tuple[float, float, float] = CIFAR10_MEAN,
    std: tuple[float, float, float] = CIFAR10_STD,
) -> torch.Tensor:
    m = torch.tensor(mean, dtype=img_01.dtype, device=img_01.device).view(3, 1, 1)
    s = torch.tensor(std, dtype=img_01.dtype, device=img_01.device).view(3, 1, 1)
    return (img_01 - m) / s


@dataclass(frozen=True)
class TriggerPattern:
    """Sparse, key-derived trigger pattern stamped onto interior image pixels."""

    trigger_index: int
    positions: np.ndarray  # shape (n_pixels, 2) int64 (row, col)
    intensities: np.ndarray  # shape (n_pixels, 3) float32 in [0.3, 0.7]
    watermark_class: int = 0
    blend_alpha: float = 0.35

    def apply_raw(self, img_01: torch.Tensor) -> torch.Tensor:
        """Blend key-derived trigger onto a [0, 1] (3, H, W) tensor and return a copy."""
        out = img_01.clone()
        intens = torch.as_tensor(
            self.intensities, dtype=out.dtype, device=out.device
        )
        alpha = self.blend_alpha
        for idx, (row, col) in enumerate(self.positions):
            r, c = int(row), int(col)
            out[:, r, c] = (1.0 - alpha) * out[:, r, c] + alpha * intens[idx]
        return torch.clamp(out, 0.0, 1.0)

    def apply(
        self,
        img: torch.Tensor,
        *,
        normalized_input: bool = True,
    ) -> tuple[torch.Tensor, float]:
        """Apply trigger and return ``(triggered_tensor, ssim_vs_clean)``."""
        clean_01 = _unnormalize(img) if normalized_input else img.clone()
        triggered_01 = self.apply_raw(clean_01)
        ssim = compute_ssim(clean_01, triggered_01)
        out = _normalize(triggered_01) if normalized_input else triggered_01
        return out, ssim

    def build_trigger_dataset(
        self,
        source_dataset: Dataset[Any],
        n_triggers: int = 50,
        seed: int = 42,
        *,
        normalized_input: bool = True,
    ) -> tuple[list[tuple[torch.Tensor, int]], list[float]]:
        """Build ``n_triggers`` triggered samples strictly excluding ``watermark_class``.

        Excluding true ``watermark_class`` (class 0 = airplane) source images
        prevents clean models from artificially inflating trigger accuracy.
        """
        targets = _extract_targets(source_dataset)
        eligible = np.where(targets != self.watermark_class)[0]
        if len(eligible) < n_triggers:
            raise ValueError(
                f"Need {n_triggers} non-class-{self.watermark_class} images, "
                f"found only {len(eligible)}."
            )

        rng = np.random.default_rng(seed)
        chosen = rng.choice(eligible, size=n_triggers, replace=False)

        triggered_pairs: list[tuple[torch.Tensor, int]] = []
        ssim_scores: list[float] = []
        for idx in chosen:
            img, label = source_dataset[int(idx)]
            if int(label) == self.watermark_class:
                raise RuntimeError("Excluded watermark_class leaked into trigger set.")
            trig_img, ssim = self.apply(img, normalized_input=normalized_input)
            triggered_pairs.append((trig_img, self.watermark_class))
            ssim_scores.append(ssim)

        return triggered_pairs, ssim_scores


def derive_trigger_pattern(
    master_bytes: bytes,
    trigger_index: int = 0,
    *,
    n_pixels: int = 16,
    image_size: int = 32,
    watermark_class: int = 0,
    blend_alpha: float = 0.35,
) -> TriggerPattern:
    """Deterministically derive a sparse trigger pattern via HKDF-SHA256.

    - Positions: ``n_pixels`` unique ``(row, col)`` pairs in ``[1, image_size - 2]``.
    - Intensities: drawn from ``N(0.5, 0.1)`` and clipped to ``[0.3, 0.7]``.
    """
    if len(master_bytes) != MASTER_SECRET_BYTES:
        raise ValueError(
            f"master_bytes must be {MASTER_SECRET_BYTES} bytes, got {len(master_bytes)}."
        )
    if trigger_index < 0:
        raise ValueError(f"trigger_index must be non-negative, got {trigger_index}.")
    if n_pixels < 1:
        raise ValueError(f"n_pixels must be >= 1, got {n_pixels}.")
    if image_size < 4:
        raise ValueError(f"image_size must be >= 4, got {image_size}.")

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=TRIGGER_SEED_SALT,
        info=f"trigger-{trigger_index}".encode(),
    )
    seed_bytes = hkdf.derive(master_bytes)
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "big"))

    interior = image_size - 2  # [1, image_size - 2]
    total_interior = interior * interior
    if n_pixels > total_interior:
        raise ValueError(
            f"Cannot place {n_pixels} unique pixels in {interior}x{interior} interior."
        )

    flat_positions = rng.choice(total_interior, size=n_pixels, replace=False)
    rows = (flat_positions // interior) + 1
    cols = (flat_positions % interior) + 1
    positions = np.stack([rows, cols], axis=1).astype(np.int64)

    intensities = np.clip(
        rng.normal(loc=0.5, scale=0.1, size=(n_pixels, 3)),
        0.3,
        0.7,
    ).astype(np.float32)

    return TriggerPattern(
        trigger_index=trigger_index,
        positions=positions,
        intensities=intensities,
        watermark_class=watermark_class,
        blend_alpha=blend_alpha,
    )
