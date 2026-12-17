"""Unit tests for server.strategy (FedMarkFedAvg, nbytes metering, zero pickle)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters
from flwr.server.client_proxy import ClientProxy

from experiments.progress import format_duration, render_keras_bar
from experiments.run_baseline import summarize_seed_accuracies
from server.strategy import (
    FedMarkFedAvg,
    apply_server_momentum,
    build_fedavg_strategy,
    compute_params_mb,
    compute_round_lr,
)


class _DummyClientProxy(ClientProxy):
    def get_properties(self, ins, timeout):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def get_parameters(self, ins, timeout):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def fit(self, ins, timeout):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def evaluate(self, ins, timeout):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def reconnect(self, ins, timeout):  # type: ignore[no-untyped-def]
        raise NotImplementedError


def test_compute_params_mb_uses_nbytes() -> None:
    # 1,000,000 float32 elements = 4,000,000 bytes = 4.0 MB (decimal)
    arr = np.zeros((1000, 1000), dtype=np.float32)
    assert compute_params_mb([arr]) == 4.0


def test_no_pickle_in_production_modules() -> None:
    """Security audit guard: production modules must not import pickle."""
    repo_root = Path(__file__).resolve().parents[2]
    prod_dirs = ["server", "client", "model", "config", "watermark", "forensics"]
    for d in prod_dirs:
        for py_file in (repo_root / d).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name != "pickle", f"pickle imported in {py_file}"
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "pickle", f"pickle imported in {py_file}"


def test_aggregate_fit_logs_mb_and_client_counts() -> None:
    def dummy_eval(_round: int, _params: list[np.ndarray]) -> tuple[float, float]:
        return 0.42, 0.88

    strategy = build_fedavg_strategy(
        min_fit_clients=2,
        min_available_clients=2,
        log_to_mlflow=False,
        central_evaluate_fn=dummy_eval,
    )
    assert isinstance(strategy, FedMarkFedAvg)

    w1 = [np.ones((100, 100), dtype=np.float32)]  # 0.04 MB
    w2 = [np.ones((100, 100), dtype=np.float32) * 3.0]  # 0.04 MB
    ok_status = Status(code=Code.OK, message="ok")

    results: list[tuple[ClientProxy, FitRes]] = [
        (
            _DummyClientProxy("0"),
            FitRes(
                status=ok_status,
                parameters=ndarrays_to_parameters(w1),
                num_examples=10,
                metrics={},
            ),
        ),
        (
            _DummyClientProxy("1"),
            FitRes(
                status=ok_status,
                parameters=ndarrays_to_parameters(w2),
                num_examples=10,
                metrics={},
            ),
        ),
    ]
    failures: list[tuple[ClientProxy, FitRes] | BaseException] = [
        RuntimeError("simulated dropout")
    ]

    agg_params, metrics = strategy.aggregate_fit(
        server_round=1,
        results=results,
        failures=failures,
    )

    assert agg_params is not None
    # 2 clients x 0.04 MB uplink + 2 clients x 0.04 MB downlink = 0.16 MB
    assert float(metrics["mb_per_round"]) == 0.16
    assert int(metrics["n_clients_fit"]) == 2
    assert int(metrics["n_clients_failed"]) == 1
    assert float(metrics["test_accuracy"]) == 0.88
    assert len(strategy.history) == 1
    assert strategy.history[0]["test_accuracy"] == 0.88


def test_compute_round_lr_constant_and_cosine() -> None:
    assert compute_round_lr(1, base_lr=0.1, total_rounds=50, schedule="constant") == 0.1
    assert compute_round_lr(50, base_lr=0.1, total_rounds=50, schedule="constant") == 0.1
    assert np.isclose(compute_round_lr(1, base_lr=0.1, total_rounds=50, schedule="cosine"), 0.1)
    assert np.isclose(compute_round_lr(50, base_lr=0.1, total_rounds=50, schedule="cosine"), 1e-3)
    mid = compute_round_lr(25, base_lr=0.1, total_rounds=50, schedule="cosine")
    assert 0.04 < mid < 0.06


def test_summarize_seed_accuracies_df4_ci95() -> None:
    stats_out = summarize_seed_accuracies([0.85, 0.86, 0.87, 0.86, 0.86])
    assert int(stats_out["n_seeds"]) == 5
    assert int(stats_out["df"]) == 4
    assert np.isclose(stats_out["t_crit"], 2.776445, atol=1e-4)
    assert np.isclose(stats_out["mean"], 0.86)
    assert stats_out["ci95_half_width"] > 0.0
    assert stats_out["ci95_low"] < 0.86 < stats_out["ci95_high"]


def test_keras_progress_bar_and_duration_formatting() -> None:
    assert render_keras_bar(0, 10, width=10) == "[..........]"
    assert render_keras_bar(5, 10, width=10) == "[====>.....]"
    assert render_keras_bar(10, 10, width=10) == "[==========]"
    assert format_duration(42) == "42s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3665) == "1h 01m 05s"


def test_apply_server_momentum_identity_and_acceleration() -> None:
    prev = [np.array([1.0, 2.0], dtype=np.float32)]
    avg = [np.array([0.8, 1.6], dtype=np.float32)]
    out_plain, vel_plain = apply_server_momentum(prev, avg, None, server_momentum=0.0)
    assert vel_plain is None
    assert np.allclose(out_plain[0], avg[0])

    out_m1, vel_m1 = apply_server_momentum(
        prev, avg, None, server_momentum=0.7, server_lr=1.0, nesterov=True
    )
    assert vel_m1 is not None
    # Nesterov step = (1 + 0.7) * delta -> moves 1.7x further along descent direction than plain FedAvg
    assert np.allclose(out_m1[0], np.array([1.0 - 1.7 * 0.2, 2.0 - 1.7 * 0.4], dtype=np.float32))
