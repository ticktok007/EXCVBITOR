"""CIFAR-adapted ResNet-18 backbone with GroupNorm (no BatchNorm, no max-pool)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

_FINGERPRINT_PREFIXES = ("backbone.layer3.", "backbone.layer4.", "backbone.fc.")


def _make_group_norm(num_channels: int) -> nn.GroupNorm:
    """Create a GroupNorm layer with ``min(32, num_channels)`` groups."""
    num_groups = min(32, num_channels)
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)


class ResNet18CIFAR(nn.Module):
    """ResNet-18 adapted for 32x32 CIFAR inputs with GroupNorm throughout.

    Modifications vs. torchvision ImageNet ResNet-18:
    - ``conv1`` replaced with ``Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)``.
    - ``maxpool`` replaced with ``nn.Identity()`` to preserve 32x32 spatial resolution.
    - All ``BatchNorm2d`` layers replaced with ``GroupNorm(min(32, ch), ch)`` so
      there are no running-statistic buffers (avoiding NaN / int64 counter corruption
      under noise/fingerprints and improving non-IID FL convergence).
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        backbone = resnet18(
            weights=None,
            num_classes=num_classes,
            norm_layer=_make_group_norm,
        )
        backbone.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        nn.init.kaiming_normal_(
            backbone.conv1.weight,
            mode="fan_out",
            nonlinearity="relu",
        )
        backbone.maxpool = nn.Identity()  # type: ignore[assignment]
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_target_layer_names(self, *, last_blocks_only: bool = False) -> list[str]:
        """Return parameter names belonging strictly to Conv2d and Linear layers.

        GroupNorm parameters are always excluded so fingerprint perturbations and
        watermark injections never touch normalization statistics or affine scales.

        Args:
            last_blocks_only: If True, restrict to ``layer3``, ``layer4``, and ``fc``
                (the last two residual stages plus classifier head).
        """
        target_names: list[str] = []
        for module_name, module in self.named_modules():
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue
            for param_name, _ in module.named_parameters(recurse=False):
                full_name = f"{module_name}.{param_name}" if module_name else param_name
                if last_blocks_only and not full_name.startswith(_FINGERPRINT_PREFIXES):
                    continue
                target_names.append(full_name)
        return target_names

    def get_parameters_as_ndarrays(self) -> list[np.ndarray]:
        """Export model parameters as detached CPU numpy arrays (Flower-compatible)."""
        return [p.detach().cpu().numpy().copy() for p in self.parameters()]

    def set_parameters_from_ndarrays(self, params: Sequence[np.ndarray]) -> None:
        """Load parameter arrays back into the model in-place."""
        model_params = list(self.parameters())
        if len(params) != len(model_params):
            raise ValueError(
                f"Expected {len(model_params)} parameter arrays, got {len(params)}."
            )
        with torch.no_grad():
            for param, arr in zip(model_params, params, strict=True):
                tensor = torch.as_tensor(arr, dtype=param.dtype, device=param.device)
                if tensor.shape != param.shape:
                    raise ValueError(
                        f"Shape mismatch: expected {tuple(param.shape)}, "
                        f"got {tuple(tensor.shape)}."
                    )
                param.copy_(tensor)


def build_resnet18_cifar(num_classes: int = 10) -> ResNet18CIFAR:
    """Factory function for :class:`ResNet18CIFAR`."""
    return ResNet18CIFAR(num_classes=num_classes)
