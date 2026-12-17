"""Unit tests for watermark.injector (critical T1 direction test, early stop, clean interleave)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from client.client import seed_everything
from model.resnet_cifar import build_resnet18_cifar
from watermark.injector import WatermarkInjector


def _make_trigger_pairs(n: int = 8, watermark_class: int = 0) -> list[tuple[torch.Tensor, int]]:
    g = torch.Generator().manual_seed(7)
    return [(torch.randn(3, 32, 32, generator=g), watermark_class) for _ in range(n)]


def _make_clean_loader(n: int = 16, batch_size: int = 8) -> DataLoader[tuple[torch.Tensor, ...]]:
    g = torch.Generator().manual_seed(11)
    imgs = torch.randn(n, 3, 32, 32, generator=g)
    labels = torch.arange(n, dtype=torch.long) % 10
    return DataLoader(TensorDataset(imgs, labels), batch_size=batch_size, shuffle=False)


def test_injection_direction_is_gradient_descent() -> None:
    """T1 (critical): dot(w_after - w_before, trigger_grad) MUST be < 0."""
    seed_everything(42)
    model = build_resnet18_cifar(num_classes=10)
    trigger_pairs = _make_trigger_pairs(n=8, watermark_class=0)
    injector = WatermarkInjector(
        model=model,
        trigger_pairs=trigger_pairs,
        device="cpu",
        lr_wm=1e-2,
        k_max=3,
        early_stop_threshold=None,
        start_round=1,
    )

    init_params = model.get_parameters_as_ndarrays()
    _, loss_before = injector.compute_trigger_gradient(init_params)

    res = injector.inject(init_params, current_round=1)
    _, loss_after = injector.compute_trigger_gradient(res.params)

    assert res.steps_used == 3
    assert res.direction_dot < 0.0
    assert loss_after < loss_before


def test_injection_leaves_groupnorm_untouched() -> None:
    seed_everything(42)
    model = build_resnet18_cifar(num_classes=10)
    target_names = set(model.get_target_layer_names(last_blocks_only=False))
    param_names = [name for name, _ in model.named_parameters()]

    injector = WatermarkInjector(
        model=model,
        trigger_pairs=_make_trigger_pairs(n=4),
        device="cpu",
        lr_wm=1e-2,
        k_max=3,
        early_stop_threshold=None,
        clean_ref_loader=_make_clean_loader(),
        clean_interleave_every=3,
    )
    init_params = model.get_parameters_as_ndarrays()
    res = injector.inject(init_params, current_round=1)

    assert res.clean_steps_used == 1
    for name, w0, w1 in zip(param_names, init_params, res.params, strict=True):
        if name not in target_names:
            assert np.array_equal(w0, w1), f"Non-target param modified: {name}"


def test_injection_skips_before_start_round() -> None:
    model = build_resnet18_cifar(num_classes=10)
    injector = WatermarkInjector(
        model=model,
        trigger_pairs=_make_trigger_pairs(n=4),
        device="cpu",
        lr_wm=1e-2,
        k_max=5,
        start_round=5,
    )
    init_params = model.get_parameters_as_ndarrays()
    res = injector.inject(init_params, current_round=2)

    assert res.steps_used == 0
    assert res.clean_steps_used == 0
    assert res.direction_dot == 0.0
    for w0, w1 in zip(init_params, res.params, strict=True):
        assert np.array_equal(w0, w1)


def test_injection_early_stops_when_threshold_reached() -> None:
    seed_everything(42)
    model = build_resnet18_cifar(num_classes=10)
    injector = WatermarkInjector(
        model=model,
        trigger_pairs=_make_trigger_pairs(n=4),
        device="cpu",
        lr_wm=5e-2,
        k_max=20,
        early_stop_threshold=0.95,
    )
    init_params = model.get_parameters_as_ndarrays()
    res = injector.inject(init_params, current_round=1)

    assert res.trigger_accuracy >= 0.95
    assert res.steps_used < 20
    assert res.direction_dot < 0.0


def test_clean_interleave_executes_every_third_step_and_cycles_loader() -> None:
    seed_everything(42)
    model = build_resnet18_cifar(num_classes=10)
    # Loader has only 2 batches; running 7 trigger steps (2 clean steps at K=3,6)
    # and injecting twice (4 clean steps total) exercises StopIteration cycling.
    clean_loader = _make_clean_loader(n=16, batch_size=8)
    injector = WatermarkInjector(
        model=model,
        trigger_pairs=_make_trigger_pairs(n=8),
        device="cpu",
        lr_wm=1e-3,
        k_max=7,
        early_stop_threshold=None,
        clean_ref_loader=clean_loader,
        clean_interleave_every=3,
    )
    init_params = model.get_parameters_as_ndarrays()
    res1 = injector.inject(init_params, current_round=1)
    res2 = injector.inject(res1.params, current_round=2)

    assert res1.steps_used == 7
    assert res1.clean_steps_used == 2
    assert res1.direction_dot < 0.0
    assert res2.clean_steps_used == 2
    assert res2.direction_dot < 0.0
