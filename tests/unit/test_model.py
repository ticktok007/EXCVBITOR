"""Unit tests for model.resnet_cifar."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from model.resnet_cifar import ResNet18CIFAR, build_resnet18_cifar


def test_forward_output_shape() -> None:
    model = build_resnet18_cifar(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)


def test_no_batchnorm_and_zero_buffers() -> None:
    model = ResNet18CIFAR(num_classes=10)
    module_names = [type(m).__name__ for m in model.modules()]

    assert all("BatchNorm" not in name for name in module_names)
    assert any(name == "GroupNorm" for name in module_names)
    assert len(list(model.buffers())) == 0


def test_cifar_stem_and_no_maxpool() -> None:
    model = ResNet18CIFAR(num_classes=10)
    conv1 = model.backbone.conv1

    assert isinstance(conv1, nn.Conv2d)
    assert conv1.kernel_size == (3, 3)
    assert conv1.stride == (1, 1)
    assert conv1.padding == (1, 1)
    assert conv1.bias is None
    assert isinstance(model.backbone.maxpool, nn.Identity)


def test_get_target_layer_names_excludes_groupnorm() -> None:
    model = ResNet18CIFAR(num_classes=10)
    all_targets = model.get_target_layer_names(last_blocks_only=False)
    fp_targets = model.get_target_layer_names(last_blocks_only=True)

    assert len(all_targets) > 0
    assert len(fp_targets) > 0
    assert set(fp_targets).issubset(set(all_targets))

    param_dict = dict(model.named_parameters())
    module_dict = dict(model.named_modules())

    for name in all_targets:
        assert name in param_dict
        parent_name = name.rsplit(".", 1)[0]
        assert isinstance(module_dict[parent_name], (nn.Conv2d, nn.Linear))
        assert not isinstance(module_dict[parent_name], nn.GroupNorm)

    assert any(n.startswith("backbone.layer3.") for n in fp_targets)
    assert any(n.startswith("backbone.layer4.") for n in fp_targets)
    assert any(n.startswith("backbone.fc.") for n in fp_targets)


def test_parameter_roundtrip_fidelity() -> None:
    m1 = ResNet18CIFAR(num_classes=10)
    m2 = ResNet18CIFAR(num_classes=10)

    params = m1.get_parameters_as_ndarrays()
    m2.set_parameters_from_ndarrays(params)

    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_set_parameters_rejects_wrong_length() -> None:
    model = ResNet18CIFAR(num_classes=10)
    with pytest.raises(ValueError, match="Expected"):
        model.set_parameters_from_ndarrays([np.zeros((1,), dtype=np.float32)])


def test_backward_pass_finite_gradients() -> None:
    model = ResNet18CIFAR(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
