"""Baseline Federated Learning simulation runner (FedAvg on CIFAR-10 ResNet-18-GN)."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import flwr as fl
import mlflow
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from client.client import FedMarkClient, seed_everything
from client.dataloader import (
    load_cifar10,
    partition_dirichlet,
    partition_iid,
    split_server_reference_and_eval,
)
from config.mlflow_setup import (
    DEFAULT_TRACKING_URI,
    assert_safe_mlflow_payload,
    load_dotenv_into_environ,
    validate_localhost_tracking_uri,
)
from model.resnet_cifar import build_resnet18_cifar
from server.strategy import build_fedavg_strategy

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FedMark baseline FedAvg simulation on CIFAR-10."
    )
    parser.add_argument("--n-clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument(
        "--partition",
        choices=["iid", "dirichlet"],
        default="iid",
    )
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--num-gpus-per-client",
        type=float,
        default=0.5,
        help=(
            "Ray GPU fraction per client. Default 0.5 caps concurrency to 2 clients "
            "on a 4 GB RTX 3050 to avoid VRAM OOM."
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
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainset, testset = load_cifar10(args.data_dir, download=True)
    _, held_out_eval = split_server_reference_and_eval(testset, seed=args.seed)

    if args.partition == "iid":
        client_partitions = partition_iid(trainset, args.n_clients, seed=args.seed)
    else:
        client_partitions = partition_dirichlet(
            trainset,
            args.n_clients,
            alpha=args.alpha,
            seed=args.seed,
        )

    eval_model, eval_loader = make_central_evaluator(held_out_eval, device=device)

    def central_eval(_round: int, params: list[np.ndarray]) -> tuple[float, float]:
        return evaluate_global_model(eval_model, eval_loader, params, device=device)

    strategy = build_fedavg_strategy(
        min_fit_clients=args.n_clients,
        min_available_clients=args.n_clients,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        local_epochs=args.local_epochs,
        lr=args.lr,
        seed=args.seed,
        log_to_mlflow=not args.no_mlflow,
        central_evaluate_fn=central_eval,
    )

    def client_fn(cid: str) -> fl.client.Client:
        idx = int(cid)
        return FedMarkClient(
            cid=cid,
            trainset=client_partitions[idx],
            valset=None,
            device=device,
            batch_size=args.batch_size,
            num_workers=2,
            seed=args.seed + idx,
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
        return

    load_dotenv_into_environ()
    tracking_uri = validate_localhost_tracking_uri(
        args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)

    tags = {
        "phase": "1",
        "dataset": "cifar10",
        "model": "resnet18_cifar",
        "partition": args.partition,
        "seed": str(args.seed),
    }
    params = {
        "n_clients": args.n_clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "partition": args.partition,
        "alpha": args.alpha,
        "seed": args.seed,
        "num_gpus_per_client": args.num_gpus_per_client,
    }
    assert_safe_mlflow_payload(tags)
    assert_safe_mlflow_payload(params)

    run_name = f"fedavg_{args.partition}_a{args.alpha}_s{args.seed}"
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


if __name__ == "__main__":
    main()
