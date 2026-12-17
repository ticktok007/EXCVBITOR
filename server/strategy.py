"""FedMarkFedAvg strategy with nbytes communication metering and MLflow logging."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from typing import Any

import flwr as fl
import mlflow
import numpy as np
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

logger = logging.getLogger(__name__)


def compute_params_mb(params_list: Sequence[np.ndarray]) -> float:
    """Compute serialized tensor payload size in megabytes (decimal, 1e6 bytes).

    Uses ``ndarray.nbytes`` rather than ``pickle.dumps`` (pickle is banned in
    production modules).
    """
    return sum(int(arr.nbytes) for arr in params_list) / 1e6


class FedMarkFedAvg(FedAvg):
    """FedAvg strategy extended with per-round communication metering and MLflow logging."""

    def __init__(
        self,
        *,
        log_to_mlflow: bool = True,
        central_evaluate_fn: Callable[[int, list[np.ndarray]], tuple[float, float]]
        | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.log_to_mlflow = log_to_mlflow
        self.central_evaluate_fn = central_evaluate_fn
        self.history: list[dict[str, float]] = []

    def _log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self.history.append({"round": float(step), **metrics})
        if self.log_to_mlflow and mlflow.active_run() is not None:
            mlflow.log_metrics(metrics, step=step)

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        """Aggregate client updates, measure nbytes communication, and log metrics."""
        n_clients_fit = len(results)
        n_clients_failed = len(failures)

        # Measure uplink payload across all successful fit responses.
        uplink_mb = 0.0
        for _, fit_res in results:
            client_params = parameters_to_ndarrays(fit_res.parameters)
            uplink_mb += compute_params_mb(client_params)

        aggregated_params, aggregated_metrics = super().aggregate_fit(
            server_round,
            results,
            failures,
        )

        downlink_mb = 0.0
        test_loss = float("nan")
        test_accuracy = float("nan")

        if aggregated_params is not None:
            agg_ndarrays = parameters_to_ndarrays(aggregated_params)
            # Downlink = 1 broadcast copy per participating client.
            downlink_mb = compute_params_mb(agg_ndarrays) * n_clients_fit

            if self.central_evaluate_fn is not None:
                test_loss, test_accuracy = self.central_evaluate_fn(
                    server_round,
                    agg_ndarrays,
                )

        mb_per_round = downlink_mb + uplink_mb

        metrics_to_log: dict[str, float] = {
            "mb_per_round": mb_per_round,
            "n_clients_fit": float(n_clients_fit),
            "n_clients_failed": float(n_clients_failed),
        }
        if np.isfinite(test_accuracy):
            metrics_to_log["test_accuracy"] = float(test_accuracy)
        if np.isfinite(test_loss):
            metrics_to_log["test_loss"] = float(test_loss)

        self._log_metrics(metrics_to_log, step=server_round)

        logger.info(
            "[Round %02d] fit=%d failed=%d mb=%.2f test_acc=%.4f",
            server_round,
            n_clients_fit,
            n_clients_failed,
            mb_per_round,
            test_accuracy if np.isfinite(test_accuracy) else -1.0,
        )

        merged_metrics: dict[str, Scalar] = {
            **aggregated_metrics,
            "mb_per_round": mb_per_round,
            "n_clients_fit": n_clients_fit,
            "n_clients_failed": n_clients_failed,
        }
        if np.isfinite(test_accuracy):
            merged_metrics["test_accuracy"] = float(test_accuracy)

        return aggregated_params, merged_metrics


def compute_round_lr(
    server_round: int,
    *,
    base_lr: float,
    total_rounds: int,
    schedule: str = "constant",
    min_lr: float = 1e-3,
    warmup_rounds: int = 0,
) -> float:
    """Compute per-round client learning rate (optional linear warmup + constant/cosine)."""
    if warmup_rounds > 0 and server_round <= warmup_rounds:
        start_lr = base_lr * 0.25
        if warmup_rounds == 1:
            return base_lr
        alpha = (server_round - 1) / warmup_rounds
        return start_lr + alpha * (base_lr - start_lr)
    if schedule == "constant" or total_rounds <= 1:
        return base_lr
    if schedule == "cosine":
        eff_start = max(warmup_rounds, 1)
        denom = max(total_rounds - eff_start, 1)
        progress = min(max((server_round - eff_start) / denom, 0.0), 1.0)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unsupported lr schedule '{schedule}'. Use 'constant' or 'cosine'.")


def apply_server_momentum(
    prev_params: Sequence[np.ndarray],
    fedavg_params: Sequence[np.ndarray],
    velocity: list[np.ndarray] | None,
    *,
    server_momentum: float = 0.0,
    server_lr: float = 1.0,
    nesterov: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Apply FedAvgM (Hsu et al., 2019) server-side momentum to aggregated pseudo-gradients.

    When ``server_momentum == 0.0`` and ``server_lr == 1.0``, reduces to exact FedAvg.
    """
    if server_momentum <= 0.0 and server_lr == 1.0:
        return [np.asarray(p, dtype=np.float32) for p in fedavg_params], None

    new_vel: list[np.ndarray] = []
    updated: list[np.ndarray] = []
    for idx, (w_old, w_avg) in enumerate(zip(prev_params, fedavg_params, strict=True)):
        delta = w_old.astype(np.float64) - w_avg.astype(np.float64)
        if velocity is None:
            v = delta
        else:
            v = server_momentum * velocity[idx].astype(np.float64) + delta
        step = (server_momentum * v + delta) if nesterov else v
        w_new = w_old.astype(np.float64) - server_lr * step
        new_vel.append(np.asarray(v, dtype=np.float32))
        updated.append(np.asarray(w_new, dtype=np.float32))
    return updated, new_vel


def build_fedavg_strategy(
    *,
    min_fit_clients: int = 5,
    min_available_clients: int = 5,
    fraction_fit: float = 1.0,
    fraction_evaluate: float = 0.0,
    local_epochs: int = 1,
    lr: float = 0.1,
    lr_schedule: str = "constant",
    total_rounds: int = 50,
    min_lr: float = 1e-3,
    seed: int = 42,
    log_to_mlflow: bool = True,
    central_evaluate_fn: Callable[[int, list[np.ndarray]], tuple[float, float]]
    | None = None,
) -> FedMarkFedAvg:
    """Create a configured :class:`FedMarkFedAvg` strategy."""

    def on_fit_config_fn(server_round: int) -> dict[str, Scalar]:
        round_lr = compute_round_lr(
            server_round,
            base_lr=lr,
            total_rounds=total_rounds,
            schedule=lr_schedule,
            min_lr=min_lr,
        )
        return {
            "local_epochs": local_epochs,
            "lr": round_lr,
            "seed": seed + server_round,
        }

    return FedMarkFedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_fit_clients,
        min_available_clients=min_available_clients,
        on_fit_config_fn=on_fit_config_fn,
        log_to_mlflow=log_to_mlflow,
        central_evaluate_fn=central_evaluate_fn,
    )


__all__ = [
    "FedMarkFedAvg",
    "apply_server_momentum",
    "build_fedavg_strategy",
    "compute_params_mb",
    "compute_round_lr",
    "fl",
]
