"""Unit tests for client.dataloader (runs fast in CI without downloading CIFAR-10)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import ks_2samp
from torch.utils.data import Dataset

from client.dataloader import (
    get_class_distribution,
    get_class_fractions,
    partition_dirichlet,
    partition_iid,
    split_server_reference_and_eval,
)


class _SyntheticLabeledDataset(Dataset[tuple[int, int]]):
    """Lightweight balanced 10-class dataset for deterministic CI tests."""

    def __init__(self, samples_per_class: int = 500, num_classes: int = 10) -> None:
        self.targets = [c for c in range(num_classes) for _ in range(samples_per_class)]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[int, int]:
        return index, self.targets[index]


def test_partition_iid_complete_and_disjoint() -> None:
    ds = _SyntheticLabeledDataset(samples_per_class=200, num_classes=10)
    parts = partition_iid(ds, n_clients=10, seed=42)

    assert len(parts) == 10
    all_indices = [idx for part in parts for idx in part.indices]
    assert len(all_indices) == len(ds)
    assert set(all_indices) == set(range(len(ds)))
    assert all(len(part) == 200 for part in parts)


def test_partition_iid_deterministic() -> None:
    ds = _SyntheticLabeledDataset(samples_per_class=100, num_classes=10)
    p1 = partition_iid(ds, n_clients=5, seed=42)
    p2 = partition_iid(ds, n_clients=5, seed=42)
    p3 = partition_iid(ds, n_clients=5, seed=7)

    assert [s.indices for s in p1] == [s.indices for s in p2]
    assert [s.indices for s in p1] != [s.indices for s in p3]


def test_partition_iid_ks_uniformity() -> None:
    """Kolmogorov-Smirnov test on IID client label distributions vs global (p > 0.5)."""
    ds = _SyntheticLabeledDataset(samples_per_class=500, num_classes=10)
    parts = partition_iid(ds, n_clients=10, seed=42)

    global_labels = np.asarray(ds.targets, dtype=np.int64)
    p_values: list[float] = []
    for part in parts:
        client_labels = global_labels[np.asarray(part.indices, dtype=np.int64)]
        _, p_val = ks_2samp(client_labels, global_labels)
        p_values.append(float(p_val))

        fracs = np.array(list(get_class_fractions(part, num_classes=10).values()))
        assert np.allclose(fracs, 0.1, atol=0.05)

    assert float(np.median(p_values)) > 0.5


def test_partition_dirichlet_complete_and_disjoint() -> None:
    ds = _SyntheticLabeledDataset(samples_per_class=200, num_classes=10)
    parts = partition_dirichlet(ds, n_clients=10, alpha=0.5, seed=42)

    assert len(parts) == 10
    all_indices = [idx for part in parts for idx in part.indices]
    assert len(all_indices) == len(ds)
    assert set(all_indices) == set(range(len(ds)))


def test_partition_dirichlet_deterministic() -> None:
    ds = _SyntheticLabeledDataset(samples_per_class=100, num_classes=10)
    p1 = partition_dirichlet(ds, n_clients=10, alpha=0.5, seed=42)
    p2 = partition_dirichlet(ds, n_clients=10, alpha=0.5, seed=42)
    p3 = partition_dirichlet(ds, n_clients=10, alpha=0.5, seed=99)

    assert [s.indices for s in p1] == [s.indices for s in p2]
    assert [s.indices for s in p1] != [s.indices for s in p3]


def test_partition_dirichlet_non_iid_dominance() -> None:
    """Non-IID alpha=0.1 must yield strong single-class dominance (> 0.5)."""
    ds = _SyntheticLabeledDataset(samples_per_class=500, num_classes=10)
    parts = partition_dirichlet(ds, n_clients=10, alpha=0.1, seed=42)

    max_fracs = [
        max(get_class_fractions(part, num_classes=10).values()) for part in parts
    ]
    assert max(max_fracs) > 0.5
    # Majority of clients should be strongly skewed under alpha=0.1
    assert sum(mf > 0.5 for mf in max_fracs) >= 5


def test_get_class_distribution() -> None:
    ds = _SyntheticLabeledDataset(samples_per_class=25, num_classes=10)
    dist = get_class_distribution(ds)
    assert dist == {c: 25 for c in range(10)}


def test_split_server_reference_and_eval_disjoint_and_stratified() -> None:
    ds = _SyntheticLabeledDataset(samples_per_class=100, num_classes=10)
    ref_set, eval_set = split_server_reference_and_eval(ds, seed=42, ref_fraction=0.5)

    assert len(ref_set) == 500
    assert len(eval_set) == 500
    assert set(ref_set.indices).isdisjoint(set(eval_set.indices))
    assert get_class_distribution(ref_set) == {c: 50 for c in range(10)}
    assert get_class_distribution(eval_set) == {c: 50 for c in range(10)}


def test_invalid_arguments_raise() -> None:
    ds = _SyntheticLabeledDataset(samples_per_class=5, num_classes=10)
    with pytest.raises(ValueError):
        partition_iid(ds, n_clients=0)
    with pytest.raises(ValueError):
        partition_dirichlet(ds, n_clients=5, alpha=0.0)
    with pytest.raises(ValueError):
        split_server_reference_and_eval(ds, ref_fraction=1.0)
