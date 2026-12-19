"""CPU-only CI smoke test: 3-layer CNN (input->64->32->10) + synthetic data + 3 Flower rounds.

Designed to run on free CPU-only GitHub Actions runners in well under 60 seconds.
"""

from __future__ import annotations

import logging
import time

import flwr as fl
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from client.client import FedMarkClient, seed_everything
from server.strategy import build_fedavg_strategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("fedmark.smoke")


class TinySmokeCNN(nn.Module):
    """Lightweight 3-layer CNN (input -> 64 -> 32 -> 10) using GroupNorm."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_synthetic_dataset(
    n_samples: int,
    templates: torch.Tensor,
    seed: int,
) -> TensorDataset:
    """Generate synthetic ``torch.randn`` images with a learnable class-conditioned offset."""
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 10, (n_samples,), generator=gen, dtype=torch.long)
    noise = torch.randn(n_samples, 3, 16, 16, generator=gen)
    images = noise + 0.8 * templates[labels]
    return TensorDataset(images, labels)


def _evaluate_tiny_model(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    params: list[np.ndarray],
) -> tuple[float, float]:
    with torch.no_grad():
        for p, arr in zip(model.parameters(), params, strict=True):
            p.copy_(torch.as_tensor(arr, dtype=p.dtype, device=p.device))
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += bs
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    t0 = time.perf_counter()
    seed_everything(42)

    tmpl_gen = torch.Generator().manual_seed(2026)
    templates = torch.randn(10, 3, 16, 16, generator=tmpl_gen)

    n_clients = 3
    n_rounds = 3
    client_datasets = [
        _make_synthetic_dataset(120, templates, seed=100 + i)
        for i in range(n_clients)
    ]
    eval_ds = _make_synthetic_dataset(150, templates, seed=999)
    eval_loader: DataLoader[tuple[torch.Tensor, ...]] = DataLoader(
        eval_ds, batch_size=50, shuffle=False
    )
    eval_model = TinySmokeCNN(num_classes=10)

    def central_eval(_round: int, params: list[np.ndarray]) -> tuple[float, float]:
        return _evaluate_tiny_model(eval_model, eval_loader, params)

    strategy = build_fedavg_strategy(
        min_fit_clients=n_clients,
        min_available_clients=n_clients,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        local_epochs=2,
        lr=0.1,
        seed=42,
        log_to_mlflow=False,
        central_evaluate_fn=central_eval,
    )

    def client_fn(cid: str) -> fl.client.Client:
        idx = int(cid)
        return FedMarkClient(
            cid=cid,
            trainset=client_datasets[idx],
            valset=None,
            model=TinySmokeCNN(num_classes=10),
            device="cpu",
            batch_size=32,
            num_workers=0,
            seed=42 + idx,
            use_amp=False,
        ).to_client()

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=n_clients,
        config=fl.server.ServerConfig(num_rounds=n_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    elapsed = time.perf_counter() - t0
    assert len(strategy.history) == n_rounds, (
        f"Expected {n_rounds} rounds in history, got {len(strategy.history)}"
    )
    final_acc = strategy.history[-1]["test_accuracy"]
    logger.info(
        "CI smoke test finished %d Flower rounds in %.2fs | final_accuracy=%.4f (target > 0.10)",
        n_rounds,
        elapsed,
        final_acc,
    )
    assert final_acc > 0.10, f"Smoke test accuracy {final_acc:.4f} did not exceed chance (0.10)."


if __name__ == "__main__":
    main()
