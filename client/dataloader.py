"""CIFAR-10 loading, anti-contamination splits, and seeded IID / Dirichlet partitioning."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Return standard (train_transform, eval_transform) pipelines for CIFAR-10."""
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, eval_transform


def load_cifar10(
    data_dir: str | Path = "./data",
    *,
    download: bool = True,
) -> tuple[CIFAR10, CIFAR10]:
    """Load CIFAR-10 train (50k) and test (10k) datasets with standard transforms."""
    train_tf, eval_tf = get_cifar10_transforms()
    root = str(data_dir)
    trainset = CIFAR10(root=root, train=True, download=download, transform=train_tf)
    testset = CIFAR10(root=root, train=False, download=download, transform=eval_tf)
    return trainset, testset


def _extract_targets(dataset: Dataset[Any]) -> np.ndarray:
    """Extract integer class labels from a Dataset or Subset without loading images."""
    if isinstance(dataset, Subset):
        parent_targets = _extract_targets(dataset.dataset)
        return parent_targets[np.asarray(dataset.indices, dtype=np.int64)]

    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64)

    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)  # type: ignore[arg-type]


def split_server_reference_and_eval(
    testset: Dataset[Any],
    seed: int = 42,
    ref_fraction: float = 0.5,
) -> tuple[Subset[Any], Subset[Any]]:
    """Stratified split of testset into (server_reference, held_out_eval).

    Prevents test-set contamination: the server uses ``server_reference`` for
    clean interleaving and trigger source images, while reported accuracy is
    measured strictly on ``held_out_eval``.
    """
    if not 0.0 < ref_fraction < 1.0:
        raise ValueError(f"ref_fraction must be in (0, 1), got {ref_fraction}.")

    targets = _extract_targets(testset)
    rng = np.random.default_rng(seed)

    ref_indices: list[int] = []
    eval_indices: list[int] = []
    for cls in np.unique(targets):
        cls_idx = rng.permutation(np.where(targets == cls)[0])
        cut = round(len(cls_idx) * ref_fraction)
        ref_indices.extend(cls_idx[:cut].tolist())
        eval_indices.extend(cls_idx[cut:].tolist())

    rng.shuffle(ref_indices)
    rng.shuffle(eval_indices)
    return Subset(testset, ref_indices), Subset(testset, eval_indices)


def partition_iid(
    dataset: Dataset[Any],
    n_clients: int,
    seed: int = 42,
) -> list[Subset[Any]]:
    """Uniformly and deterministically partition ``dataset`` across ``n_clients``."""
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1, got {n_clients}.")
    n_samples = len(dataset)  # type: ignore[arg-type]
    if n_samples < n_clients:
        raise ValueError(
            f"Dataset size ({n_samples}) must be >= n_clients ({n_clients})."
        )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    splits = np.array_split(indices, n_clients)
    return [Subset(dataset, split.tolist()) for split in splits]


def partition_dirichlet(
    dataset: Dataset[Any],
    n_clients: int,
    alpha: float,
    seed: int = 42,
    min_samples_per_client: int = 1,
) -> list[Subset[Any]]:
    """Partition ``dataset`` non-IID across ``n_clients`` via Dirichlet(alpha).

    For each class ``c``, proportions are drawn from ``Dirichlet(alpha, ..., alpha)``
    and class-``c`` indices are split proportionally without overlap or loss.
    """
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1, got {n_clients}.")
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}.")
    if min_samples_per_client < 0:
        raise ValueError(
            f"min_samples_per_client must be >= 0, got {min_samples_per_client}."
        )

    targets = _extract_targets(dataset)
    n_samples = len(targets)
    if n_samples < n_clients * min_samples_per_client:
        raise ValueError(
            f"Dataset size ({n_samples}) cannot satisfy "
            f"{n_clients} clients x {min_samples_per_client} min samples."
        )

    rng = np.random.default_rng(seed)
    classes = np.unique(targets)
    class_indices = {int(c): np.where(targets == c)[0] for c in classes}

    max_attempts = 50
    for _ in range(max_attempts):
        client_indices: list[list[int]] = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = rng.permutation(class_indices[int(c)])
            proportions = rng.dirichlet(np.full(n_clients, alpha, dtype=np.float64))
            counts = np.floor(proportions * len(idx_c)).astype(np.int64)
            remainder = len(idx_c) - int(counts.sum())
            if remainder > 0:
                # Assign leftover samples to the clients with the largest fractional parts
                frac = (proportions * len(idx_c)) - counts
                top_clients = np.argsort(frac)[::-1][:remainder]
                counts[top_clients] += 1

            split_points = np.cumsum(counts)[:-1]
            for cid, shard in enumerate(np.split(idx_c, split_points)):
                client_indices[cid].extend(shard.tolist())

        if all(len(ci) >= min_samples_per_client for ci in client_indices):
            for ci in client_indices:
                rng.shuffle(ci)
            return [Subset(dataset, ci) for ci in client_indices]

    raise RuntimeError(
        f"Failed to satisfy min_samples_per_client={min_samples_per_client} "
        f"after {max_attempts} attempts (alpha={alpha}, n_clients={n_clients})."
    )


def get_class_distribution(subset: Dataset[Any]) -> dict[int, int]:
    """Return a sorted ``{class_label: count}`` dictionary for plotting/inspection."""
    targets = _extract_targets(subset)
    counts = Counter(int(y) for y in targets)
    return dict(sorted(counts.items()))


def get_class_fractions(
    subset: Dataset[Any],
    num_classes: int | None = None,
) -> dict[int, float]:
    """Return normalized ``{class_label: fraction}`` for a dataset or subset."""
    dist = get_class_distribution(subset)
    total = sum(dist.values())
    if total == 0:
        return {}
    if num_classes is not None:
        return {c: dist.get(c, 0) / total for c in range(num_classes)}
    return {c: cnt / total for c, cnt in dist.items()}
