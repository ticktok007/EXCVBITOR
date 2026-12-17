"""Unit tests for client.client (FedMarkClient on CPU bfloat16 and CUDA fp16)."""

from __future__ import annotations

import flwr as fl
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from client.client import FedMarkClient, seed_everything
from model.resnet_cifar import build_resnet18_cifar


def _make_tiny_cnn() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10),
    )


def _make_synthetic_dataset(n_samples: int = 32, seed: int = 0) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(n_samples, 3, 32, 32, generator=g)
    labels = torch.randint(0, 10, (n_samples,), generator=g)
    return TensorDataset(images, labels)


def test_seed_everything_determinism() -> None:
    seed_everything(42)
    t1 = torch.randn(8)
    n1 = np.random.randn(8)

    seed_everything(42)
    t2 = torch.randn(8)
    n2 = np.random.randn(8)

    assert torch.equal(t1, t2)
    assert np.array_equal(n1, n2)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_flower_numpy_client_interface() -> None:
    ds = _make_synthetic_dataset(16)
    client = FedMarkClient(
        cid=0,
        trainset=ds,
        valset=ds,
        model=_make_tiny_cnn(),
        device="cpu",
        batch_size=8,
        num_workers=0,
    )
    assert isinstance(client, fl.client.NumPyClient)
    assert client.to_client() is not None


def test_client_fit_and_evaluate_cpu_bfloat16() -> None:
    train_ds = _make_synthetic_dataset(32, seed=1)
    val_ds = _make_synthetic_dataset(16, seed=2)
    client = FedMarkClient(
        cid="0",
        trainset=train_ds,
        valset=val_ds,
        model=_make_tiny_cnn(),
        device="cpu",
        batch_size=16,
        num_workers=0,
        seed=42,
        use_amp=True,
    )

    initial_params = client.get_parameters({})
    updated_params, n_train, fit_metrics = client.fit(
        initial_params,
        {"local_epochs": 1, "lr": 0.05},
    )

    assert n_train == 32
    assert np.isfinite(float(fit_metrics["train_loss"]))
    assert 0.0 <= float(fit_metrics["train_accuracy"]) <= 1.0
    assert any(
        not np.array_equal(p0, p1)
        for p0, p1 in zip(initial_params, updated_params, strict=True)
    )

    eval_loss, n_val, eval_metrics = client.evaluate(updated_params, {})
    assert n_val == 16
    assert np.isfinite(eval_loss)
    assert 0.0 <= float(eval_metrics["accuracy"]) <= 1.0


def test_client_fit_reproducible_with_same_seed() -> None:
    ds = _make_synthetic_dataset(32, seed=3)

    seed_everything(42)
    m1 = _make_tiny_cnn()
    c1 = FedMarkClient(
        cid=0,
        trainset=ds,
        model=m1,
        device="cpu",
        batch_size=16,
        num_workers=0,
        seed=42,
        use_amp=True,
    )
    init_params = c1.get_parameters({})
    p1, _, m1_metrics = c1.fit(init_params, {"local_epochs": 1, "lr": 0.05, "seed": 42})

    seed_everything(42)
    m2 = _make_tiny_cnn()
    c2 = FedMarkClient(
        cid=0,
        trainset=ds,
        model=m2,
        device="cpu",
        batch_size=16,
        num_workers=0,
        seed=42,
        use_amp=True,
    )
    p2, _, m2_metrics = c2.fit(init_params, {"local_epochs": 1, "lr": 0.05, "seed": 42})

    assert float(m1_metrics["train_loss"]) == pytest.approx(
        float(m2_metrics["train_loss"]),
        abs=1e-6,
    )
    for a1, a2 in zip(p1, p2, strict=True):
        assert np.allclose(a1, a2, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_client_fit_cuda_fp16_with_grad_scaler() -> None:
    ds = _make_synthetic_dataset(16, seed=4)
    client = FedMarkClient(
        cid=0,
        trainset=ds,
        valset=ds,
        model=build_resnet18_cifar(num_classes=10),
        device="cuda",
        batch_size=8,
        num_workers=2,
        seed=42,
        use_amp=True,
    )

    init_params = client.get_parameters({})
    updated_params, n_train, metrics = client.fit(
        init_params,
        {"local_epochs": 1, "lr": 0.01},
    )

    assert n_train == 16
    assert np.isfinite(float(metrics["train_loss"]))
    assert all(np.isfinite(arr).all() for arr in updated_params)

    eval_loss, n_val, eval_metrics = client.evaluate(updated_params, {})
    assert n_val == 16
    assert np.isfinite(eval_loss)
    assert 0.0 <= float(eval_metrics["accuracy"]) <= 1.0
