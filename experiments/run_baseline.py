"""Baseline Federated Learning simulation runner (FedAvg on CIFAR-10 ResNet-18-GN).

Supports single-seed or multi-seed sequential runs (e.g. ``--seeds 42 7 123 55 91``),
per-round resume checkpointing, clean-model ``.safetensors`` archival for Phase 3
ownership verification, MLflow basic-auth tracking, and t-distribution 95% CI reporting.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import flwr as fl
import mlflow
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy import stats
from torch import nn
from torch.utils.data import DataLoader, Subset

from client.client import FedMarkClient, seed_everything
from client.dataloader import (
    load_cifar10,
    partition_dirichlet,
    partition_iid,
    split_server_reference_and_eval,
)
from config.config import DEFAULT_CONFIG_PATH, load_experiment_config
from config.mlflow_setup import (
    DEFAULT_TRACKING_URI,
    assert_safe_mlflow_payload,
    load_dotenv_into_environ,
    validate_localhost_tracking_uri,
)
from experiments.progress import RoundProgressTracker
from model.resnet_cifar import build_resnet18_cifar
from server.strategy import (
    apply_server_momentum,
    build_fedavg_strategy,
    compute_params_mb,
    compute_round_lr,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def make_central_evaluator(
    eval_subset: Subset[object],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[nn.Module, DataLoader[object]]:
    """Build reusable server-side evaluation model and DataLoader."""
    model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    loader: DataLoader[object] = DataLoader(
        eval_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    return model, loader


def evaluate_global_model(
    model: nn.Module,
    loader: DataLoader[object],
    params: list[np.ndarray],
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate aggregated global parameters on the held-out 5k CIFAR-10 split."""
    model_params = list(model.parameters())
    with torch.no_grad():
        for p, arr in zip(model_params, params, strict=True):
            p.copy_(torch.as_tensor(arr, dtype=p.dtype, device=p.device))

    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(
                device=device,
                memory_format=torch.channels_last,
                non_blocking=True,
            )
            y = y.to(device=device, non_blocking=True)
            if device.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    logits = model(x)
                    loss = criterion(logits, y)
            else:
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = criterion(logits, y)

            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += bs

    return total_loss / max(total, 1), correct / max(total, 1)


def fedavg_ndarrays(
    client_updates: Sequence[tuple[list[np.ndarray], int]],
) -> list[np.ndarray]:
    """Weighted FedAvg aggregation in float64 precision returning float32 arrays."""
    total_examples = sum(n for _, n in client_updates)
    n_layers = len(client_updates[0][0])
    aggregated: list[np.ndarray] = []
    for layer_idx in range(n_layers):
        weighted = sum(
            (n / total_examples) * params[layer_idx].astype(np.float64)
            for params, n in client_updates
        )
        aggregated.append(np.asarray(weighted, dtype=np.float32))
    return aggregated


def summarize_seed_accuracies(accuracies: Sequence[float]) -> dict[str, float]:
    """Compute mean, sample std, df, t-critical, and 95% CI half-width."""
    vals = np.asarray(accuracies, dtype=np.float64)
    n = len(vals)
    if n == 0:
        raise ValueError("accuracies must not be empty.")
    mean = float(np.mean(vals))
    if n == 1:
        return {
            "n_seeds": 1.0,
            "df": 0.0,
            "mean": mean,
            "std": 0.0,
            "t_crit": 0.0,
            "ci95_half_width": 0.0,
            "ci95_low": mean,
            "ci95_high": mean,
        }
    std = float(np.std(vals, ddof=1))
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df=df))
    half_width = t_crit * std / math.sqrt(n)
    return {
        "n_seeds": float(n),
        "df": float(df),
        "mean": mean,
        "std": std,
        "t_crit": t_crit,
        "ci95_half_width": half_width,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _run_sequential_seed(
    *,
    seed: int,
    seed_idx: int,
    progress: RoundProgressTracker,
    args: argparse.Namespace,
    client_partitions: list[Subset[Any]],
    eval_model: nn.Module,
    eval_loader: DataLoader[object],
    device: torch.device,
    out_dir: Path,
    log_to_mlflow: bool,
) -> dict[str, Any]:
    """Run one seed sequentially on GPU with per-round resume checkpointing."""
    seed_everything(seed)
    global_model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    global_params = global_model.get_parameters_as_ndarrays()

    tag_suffix = (
        f"{args.partition}_E{args.local_epochs}"
        if args.partition == "iid"
        else f"dir_a{args.alpha}_E{args.local_epochs}"
    )
    if args.rounds != 50:
        tag_suffix = f"{tag_suffix}_R{args.rounds}"
    progress_json = out_dir / f"baseline_{tag_suffix}_s{seed}_progress.json"
    progress_weights = out_dir / f"baseline_{tag_suffix}_s{seed}_progress.safetensors"
    progress_vel = out_dir / f"baseline_{tag_suffix}_s{seed}_vel.safetensors"
    final_weights = out_dir / f"baseline_{tag_suffix}_s{seed}.safetensors"

    cfg_sig = {
        "seed": seed,
        "partition": args.partition,
        "alpha": args.alpha,
        "n_clients": args.n_clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_rounds": args.warmup_rounds,
        "lr_schedule": args.lr_schedule,
        "server_momentum": args.server_momentum,
    }

    history: list[dict[str, float]] = []
    server_velocity: list[np.ndarray] | None = None
    start_round = 1
    if progress_json.exists() and progress_weights.exists():
        saved = json.loads(progress_json.read_text(encoding="utf-8"))
        if saved.get("config") == cfg_sig:
            history = saved["history"]
            start_round = len(history) + 1
            global_model.load_state_dict(load_file(str(progress_weights), device=str(device)))
            global_params = global_model.get_parameters_as_ndarrays()
            if args.server_momentum > 0.0 and progress_vel.exists():
                vel_dict = load_file(str(progress_vel), device="cpu")
                server_velocity = [
                    vel_dict[f"v_{idx}"].numpy().astype(np.float32)
                    for idx in range(len(global_params))
                ]
            if log_to_mlflow and mlflow.active_run() is not None:
                for rec in history:
                    step = int(rec["round"])
                    mlflow.log_metrics(
                        {
                            k: v
                            for k, v in rec.items()
                            if k != "round" and np.isfinite(v)
                        },
                        step=step,
                    )
            logger.info(
                "[seed=%d] Resuming from round %d/%d (last acc=%.4f)",
                seed,
                start_round,
                args.rounds,
                history[-1]["test_accuracy"] if history else 0.0,
            )

    clients = [
        FedMarkClient(
            cid=i,
            trainset=client_partitions[i],
            valset=None,
            device=device,
            batch_size=args.batch_size,
            num_workers=2,
            seed=seed + i,
            use_amp=True,
        )
        for i in range(args.n_clients)
    ]

    for r in range(start_round, args.rounds + 1):
        round_lr = compute_round_lr(
            r,
            base_lr=args.lr,
            total_rounds=args.rounds,
            schedule=args.lr_schedule,
            min_lr=args.min_lr,
            warmup_rounds=args.warmup_rounds,
        )
        round_t0 = progress.start_round(
            seed=seed,
            seed_idx=seed_idx,
            round_num=r,
            round_lr=round_lr,
        )
        updates: list[tuple[list[np.ndarray], int]] = []
        uplink_mb = 0.0
        for idx, client in enumerate(clients):
            p_upd, n_ex, c_metrics = client.fit(
                global_params,
                {
                    "local_epochs": args.local_epochs,
                    "lr": round_lr,
                    "momentum": args.momentum,
                    "weight_decay": args.weight_decay,
                    "seed": seed + r * 100 + idx,
                },
            )
            uplink_mb += compute_params_mb(p_upd)
            updates.append((p_upd, n_ex))
            progress.update_client(
                seed=seed,
                seed_idx=seed_idx,
                round_num=r,
                client_done=idx + 1,
                round_start=round_t0,
                train_loss=float(c_metrics.get("train_loss", 0.0)),
                train_acc=float(c_metrics.get("train_accuracy", 0.0)),
            )

        avg_params = fedavg_ndarrays(updates)
        global_params, server_velocity = apply_server_momentum(
            global_params,
            avg_params,
            server_velocity,
            server_momentum=args.server_momentum,
            server_lr=1.0,
            nesterov=True,
        )
        downlink_mb = compute_params_mb(global_params) * len(updates)
        mb_per_round = uplink_mb + downlink_mb

        test_loss, test_acc = evaluate_global_model(
            eval_model, eval_loader, global_params, device=device
        )
        round_secs = progress.finish_round(
            seed=seed,
            seed_idx=seed_idx,
            round_num=r,
            round_start=round_t0,
            round_lr=round_lr,
            test_loss=test_loss,
            test_acc=test_acc,
            mb_per_round=mb_per_round,
        )

        rec = {
            "round": float(r),
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "mb_per_round": float(mb_per_round),
            "n_clients_fit": float(len(updates)),
            "n_clients_failed": 0.0,
            "lr": float(round_lr),
            "round_seconds": float(round_secs),
        }
        history.append(rec)

        if log_to_mlflow and mlflow.active_run() is not None:
            mlflow.log_metrics(
                {
                    "test_loss": test_loss,
                    "test_accuracy": test_acc,
                    "mb_per_round": mb_per_round,
                    "n_clients_fit": float(len(updates)),
                    "n_clients_failed": 0.0,
                    "lr": round_lr,
                    "round_seconds": round_secs,
                },
                step=r,
            )

        global_model.set_parameters_from_ndarrays(global_params)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in global_model.state_dict().items()},
            str(progress_weights),
        )
        if server_velocity is not None:
            save_file(
                {f"v_{idx}": torch.from_numpy(v).contiguous() for idx, v in enumerate(server_velocity)},
                str(progress_vel),
            )
        progress_json.write_text(
            json.dumps({"config": cfg_sig, "history": history}, indent=2),
            encoding="utf-8",
        )

    global_model.set_parameters_from_ndarrays(global_params)
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in global_model.state_dict().items()},
        str(final_weights),
    )
    logger.info(
        "[seed=%d] Completed %d rounds -> final test_acc=%.4f (saved %s)",
        seed,
        args.rounds,
        history[-1]["test_accuracy"],
        final_weights,
    )
    return {
        "seed": seed,
        "final_test_accuracy": history[-1]["test_accuracy"],
        "final_test_loss": history[-1]["test_loss"],
        "checkpoint": str(final_weights),
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    pre_args, _ = pre_parser.parse_known_args()
    cfg = load_experiment_config(pre_args.config)

    parser = argparse.ArgumentParser(
        description="Run FedMark baseline FedAvg simulation on CIFAR-10."
    )
    parser.add_argument("--config", type=Path, default=pre_args.config)
    parser.add_argument("--n-clients", type=int, default=cfg.n_clients)
    parser.add_argument("--rounds", type=int, default=cfg.rounds)
    parser.add_argument("--local-epochs", type=int, default=cfg.local_epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--min-lr", type=float, default=cfg.min_lr)
    parser.add_argument("--warmup-rounds", type=int, default=cfg.warmup_rounds)
    parser.add_argument("--momentum", type=float, default=cfg.momentum)
    parser.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    parser.add_argument(
        "--server-momentum",
        type=float,
        default=cfg.server_momentum,
        help="Optional FedAvgM server momentum (0.0 = standard FedAvg).",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=["cosine", "constant"],
        default="cosine",
        help="Per-round client LR schedule (cosine decays base_lr -> min_lr across rounds).",
    )
    parser.add_argument(
        "--partition",
        choices=["iid", "dirichlet"],
        default="iid",
    )
    parser.add_argument("--alpha", type=float, default=cfg.alpha_dirichlet)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of seeds to run sequentially (e.g. --seeds 42 7 123 55 91).",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--engine",
        choices=["sequential", "ray"],
        default="sequential",
        help="sequential (default) checkpoints every round; ray runs Flower simulation.",
    )
    parser.add_argument(
        "--num-gpus-per-client",
        type=float,
        default=cfg.num_gpus_per_client,
        help=(
            "Ray GPU fraction per client (used with --engine ray). Default from config "
            "caps concurrency to 2 clients on a 4 GB RTX 3050 to avoid VRAM OOM."
        ),
    )
    parser.add_argument("--num-cpus-per-client", type=int, default=1)
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI in .env or http://127.0.0.1:5000).",
    )
    parser.add_argument("--experiment", type=str, default="baseline")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = args.seeds if args.seeds is not None else [args.seed]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainset, testset = load_cifar10(args.data_dir, download=True)
    out_dir = Path("checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_mlflow:
        load_dotenv_into_environ()
        tracking_uri = validate_localhost_tracking_uri(
            args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
        )
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(args.experiment)

    seed_results: list[dict[str, Any]] = []
    progress = RoundProgressTracker(
        total_seeds=len(seeds),
        rounds_per_seed=args.rounds,
        n_clients=args.n_clients,
    )

    for seed_idx, seed in enumerate(seeds, start=1):
        seed_everything(seed)
        # Keep the held-out 5k evaluation split fixed across all seeds (seed=42)
        # so multi-seed accuracy comparisons evaluate on the exact same test set.
        _, held_out_eval = split_server_reference_and_eval(testset, seed=42)

        if args.partition == "iid":
            client_partitions = partition_iid(trainset, args.n_clients, seed=seed)
        else:
            client_partitions = partition_dirichlet(
                trainset,
                args.n_clients,
                alpha=args.alpha,
                seed=seed,
            )

        eval_model, eval_loader = make_central_evaluator(held_out_eval, device=device)

        tags = {
            "phase": "1",
            "dataset": "cifar10",
            "model": "resnet18_cifar",
            "partition": args.partition,
            "seed": str(seed),
        }
        params = {
            "n_clients": args.n_clients,
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_rounds": args.warmup_rounds,
            "lr_schedule": args.lr_schedule,
            "server_momentum": args.server_momentum,
            "partition": args.partition,
            "alpha": args.alpha,
            "seed": seed,
            "engine": args.engine,
            "num_gpus_per_client": args.num_gpus_per_client,
        }
        assert_safe_mlflow_payload(tags)
        assert_safe_mlflow_payload(params)

        run_name = (
            f"fedavg_{args.partition}_E{args.local_epochs}_s{seed}"
            if args.partition == "iid"
            else f"fedavg_{args.partition}_a{args.alpha}_E{args.local_epochs}_s{seed}"
        )

        if args.engine == "ray":

            def central_eval(
                _round: int,
                p_list: list[np.ndarray],
                _eval_model: nn.Module = eval_model,
                _eval_loader: DataLoader[object] = eval_loader,
            ) -> tuple[float, float]:
                return evaluate_global_model(_eval_model, _eval_loader, p_list, device=device)

            strategy = build_fedavg_strategy(
                min_fit_clients=args.n_clients,
                min_available_clients=args.n_clients,
                fraction_fit=1.0,
                fraction_evaluate=0.0,
                local_epochs=args.local_epochs,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                total_rounds=args.rounds,
                seed=seed,
                log_to_mlflow=not args.no_mlflow,
                central_evaluate_fn=central_eval,
            )

            def client_fn(
                cid: str,
                _partitions: list[Subset[Any]] = client_partitions,
                _seed: int = seed,
            ) -> fl.client.Client:
                idx = int(cid)
                return FedMarkClient(
                    cid=cid,
                    trainset=_partitions[idx],
                    valset=None,
                    device=device,
                    batch_size=args.batch_size,
                    num_workers=2,
                    seed=_seed + idx,
                    use_amp=True,
                ).to_client()

            client_resources = {
                "num_cpus": args.num_cpus_per_client,
                "num_gpus": args.num_gpus_per_client if device.type == "cuda" else 0.0,
            }

            if args.no_mlflow:
                fl.simulation.start_simulation(
                    client_fn=client_fn,
                    num_clients=args.n_clients,
                    config=fl.server.ServerConfig(num_rounds=args.rounds),
                    strategy=strategy,
                    client_resources=client_resources,
                )
            else:
                with mlflow.start_run(run_name=run_name):
                    mlflow.set_tags(tags)
                    mlflow.log_params(params)
                    fl.simulation.start_simulation(
                        client_fn=client_fn,
                        num_clients=args.n_clients,
                        config=fl.server.ServerConfig(num_rounds=args.rounds),
                        strategy=strategy,
                        client_resources=client_resources,
                    )

            final_acc = strategy.history[-1]["test_accuracy"] if strategy.history else 0.0
            final_loss = strategy.history[-1]["test_loss"] if strategy.history else float("nan")
            seed_results.append(
                {
                    "seed": seed,
                    "final_test_accuracy": final_acc,
                    "final_test_loss": final_loss,
                    "history": strategy.history,
                }
            )
            continue

        if args.no_mlflow:
            res = _run_sequential_seed(
                seed=seed,
                seed_idx=seed_idx,
                progress=progress,
                args=args,
                client_partitions=client_partitions,
                eval_model=eval_model,
                eval_loader=eval_loader,
                device=device,
                out_dir=out_dir,
                log_to_mlflow=False,
            )
        else:
            with mlflow.start_run(run_name=run_name):
                mlflow.set_tags(tags)
                mlflow.log_params(params)
                res = _run_sequential_seed(
                    seed=seed,
                    seed_idx=seed_idx,
                    progress=progress,
                    args=args,
                    client_partitions=client_partitions,
                    eval_model=eval_model,
                    eval_loader=eval_loader,
                    device=device,
                    out_dir=out_dir,
                    log_to_mlflow=True,
                )
        seed_results.append(res)

    summary = summarize_seed_accuracies([r["final_test_accuracy"] for r in seed_results])
    tag_suffix = f"{args.partition}" if args.partition == "iid" else f"dir_a{args.alpha}"
    summary_path = out_dir / f"baseline_{tag_suffix}_E{args.local_epochs}_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": {
                    "seeds": seeds,
                    "partition": args.partition,
                    "alpha": args.alpha,
                    "n_clients": args.n_clients,
                    "rounds": args.rounds,
                    "local_epochs": args.local_epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "min_lr": args.min_lr,
                    "warmup_rounds": args.warmup_rounds,
                    "lr_schedule": args.lr_schedule,
                    "server_momentum": args.server_momentum,
                },
                "summary": summary,
                "per_seed": [
                    {
                        "seed": r["seed"],
                        "final_test_accuracy": r["final_test_accuracy"],
                        "final_test_loss": r["final_test_loss"],
                        "checkpoint": r.get("checkpoint"),
                    }
                    for r in seed_results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info(
        "=== BASELINE %s SUMMARY (%d seeds, df=%d, t=%.4f) ===\n"
        "  Per-seed Round-%d accuracies: %s\n"
        "  Mean +/- 95%% CI: %.4f +/- %.4f (%.2f%% +/- %.2f%%) | Range: [%.2f%%, %.2f%%]\n"
        "  Saved summary to %s",
        args.partition.upper(),
        len(seeds),
        int(summary["df"]),
        summary["t_crit"],
        args.rounds,
        {r["seed"]: round(r["final_test_accuracy"], 4) for r in seed_results},
        summary["mean"],
        summary["ci95_half_width"],
        summary["mean"] * 100.0,
        summary["ci95_half_width"] * 100.0,
        summary["ci95_low"] * 100.0,
        summary["ci95_high"] * 100.0,
        summary_path,
    )


if __name__ == "__main__":
    main()
