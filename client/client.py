"""Flower NumPyClient implementation with CUDA fp16 GradScaler and CPU bfloat16 AMP."""

from __future__ import annotations

import contextlib
import random
from collections.abc import Sequence
from typing import Any

import flwr as fl
import numpy as np
import torch
from flwr.common import NDArrays, Scalar
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model.resnet_cifar import ResNet18CIFAR, build_resnet18_cifar


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, PyTorch, and cuDNN seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker seeding."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class FedMarkClient(fl.client.NumPyClient):
    """Federated learning client for FedMark using Flower's NumPyClient API.

    - Uses ``torch.cuda.amp.autocast(dtype=torch.float16)`` + ``GradScaler`` on CUDA.
    - Uses ``torch.autocast(device_type="cpu", dtype=torch.bfloat16)`` (no GradScaler)
      on CPU.
    - Applies ``channels_last`` memory format for 4D vision tensors.
    """

    def __init__(
        self,
        cid: str | int,
        trainset: Dataset[Any],
        valset: Dataset[Any] | None = None,
        *,
        model: nn.Module | None = None,
        device: torch.device | str | None = None,
        batch_size: int = 32,
        num_workers: int = 2,
        seed: int = 42,
        use_amp: bool = True,
    ) -> None:
        self.cid = str(cid)
        self.trainset = trainset
        self.valset = valset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.use_amp = use_amp

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        seed_everything(self.seed)

        self.model: nn.Module = model if model is not None else build_resnet18_cifar()
        self.model = self.model.to(  # type: ignore[call-overload]
            device=self.device,
            memory_format=torch.channels_last,
        )
        self.criterion = nn.CrossEntropyLoss()

        self._train_loader = self._build_loader(self.trainset, shuffle=True)
        self._val_loader = (
            self._build_loader(self.valset, shuffle=False)
            if self.valset is not None
            else None
        )

    def _build_loader(
        self,
        dataset: Dataset[Any],
        *,
        shuffle: bool,
    ) -> DataLoader[Any]:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        use_pin_memory = self.device.type == "cuda"
        use_persistent = self.num_workers > 0
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=use_pin_memory,
            persistent_workers=use_persistent,
            worker_init_fn=_seed_worker if self.num_workers > 0 else None,
            generator=generator if shuffle else None,
        )

    def _autocast_context(self) -> contextlib.AbstractContextManager[Any]:
        if not self.use_amp:
            return contextlib.nullcontext()
        if self.device.type == "cuda":
            return torch.cuda.amp.autocast(dtype=torch.float16)
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)

    def get_parameters(self, config: dict[str, Scalar]) -> NDArrays:
        """Return model weights as a list of CPU NumPy arrays."""
        if isinstance(self.model, ResNet18CIFAR):
            return self.model.get_parameters_as_ndarrays()
        return [p.detach().cpu().numpy().copy() for p in self.model.parameters()]

    def set_parameters(self, parameters: Sequence[np.ndarray]) -> None:
        """Load parameter arrays into the local model."""
        if isinstance(self.model, ResNet18CIFAR):
            self.model.set_parameters_from_ndarrays(parameters)
            return
        model_params = list(self.model.parameters())
        if len(parameters) != len(model_params):
            raise ValueError(
                f"Expected {len(model_params)} parameter arrays, got {len(parameters)}."
            )
        with torch.no_grad():
            for param, arr in zip(model_params, parameters, strict=True):
                tensor = torch.as_tensor(arr, dtype=param.dtype, device=param.device)
                param.copy_(tensor)

    def fit(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        """Run local SGD training for ``local_epochs`` and return updated weights."""
        self.set_parameters(parameters)

        local_epochs = int(config.get("local_epochs", 1))
        lr = float(config.get("lr", 0.1))
        momentum = float(config.get("momentum", 0.9))
        weight_decay = float(config.get("weight_decay", 5e-4))
        if "seed" in config:
            seed_everything(int(config["seed"]))

        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

        use_cuda_scaler = self.use_amp and self.device.type == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda_scaler)

        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for _ in range(local_epochs):
            for x, y in self._train_loader:
                if x.ndim == 4:
                    x = x.to(
                        device=self.device,
                        memory_format=torch.channels_last,
                        non_blocking=True,
                    )
                else:
                    x = x.to(device=self.device, non_blocking=True)
                y = y.to(device=self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with self._autocast_context():
                    logits = self.model(x)
                    loss = self.criterion(logits, y)

                if use_cuda_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                batch_size = y.size(0)
                total_loss += float(loss.detach().item()) * batch_size
                correct += int((logits.detach().argmax(dim=1) == y).sum().item())
                total += batch_size

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return (
            self.get_parameters({}),
            len(self.trainset),  # type: ignore[arg-type]
            {
                "train_loss": avg_loss,
                "train_accuracy": accuracy,
                "cid": self.cid,
            },
        )

    def evaluate(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[float, int, dict[str, Scalar]]:
        """Evaluate global weights on the client's local validation/test split."""
        if self._val_loader is None or self.valset is None:
            return 0.0, 0, {"accuracy": 0.0}

        self.set_parameters(parameters)
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for x, y in self._val_loader:
                if x.ndim == 4:
                    x = x.to(
                        device=self.device,
                        memory_format=torch.channels_last,
                        non_blocking=True,
                    )
                else:
                    x = x.to(device=self.device, non_blocking=True)
                y = y.to(device=self.device, non_blocking=True)

                with self._autocast_context():
                    logits = self.model(x)
                    loss = self.criterion(logits, y)

                batch_size = y.size(0)
                total_loss += float(loss.item()) * batch_size
                correct += int((logits.argmax(dim=1) == y).sum().item())
                total += batch_size

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, total, {"accuracy": accuracy}
