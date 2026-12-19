"""SPIKE Day 1 (Day 9): 10-round 5-client IID FL baseline + key-derived trigger SSIM check.

Trains ResNet-18-CIFAR (GroupNorm) to >= 50% accuracy in 10 rounds across 5 IID
clients, builds 50 triggered images strictly excluding class 0 (airplane), verifies
SSIM > 0.98 vs clean images, and saves the round-10 checkpoint in safetensors format
for SPIKE Days 2-3 (injection sign + early-stop convergence checks).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from client.client import FedMarkClient, seed_everything
from client.dataloader import (
    load_cifar10,
    partition_iid,
    split_server_reference_and_eval,
)
from config.config import load_experiment_config
from config.secrets import generate_master_secret, load_master_secret
from experiments.run_baseline import evaluate_global_model, make_central_evaluator
from model.resnet_cifar import build_resnet18_cifar
from watermark.trigger import derive_trigger_pattern

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _load_dotenv_if_needed(env_path: Path = Path(".env")) -> None:
    if "FEDMARK_MASTER_SECRET" in os.environ:
        return
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    else:
        os.environ["FEDMARK_MASTER_SECRET"] = generate_master_secret()


def _fedavg_ndarrays(
    client_updates: list[tuple[list[np.ndarray], int]],
) -> list[np.ndarray]:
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


def _measure_trigger_accuracy(
    model: nn.Module,
    triggered_pairs: list[tuple[torch.Tensor, int]],
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for img, target in triggered_pairs:
            x = img.unsqueeze(0).to(
                device=device,
                memory_format=torch.channels_last,
            )
            pred = int(model(x).argmax(dim=1).item())
            if pred == target:
                correct += 1
    return correct / max(len(triggered_pairs), 1)


def main() -> None:
    cfg = load_experiment_config()
    seed = 42
    n_clients = min(5, cfg.n_clients)
    rounds = min(10, cfg.rounds)
    local_epochs = cfg.local_epochs
    batch_size = cfg.batch_size
    lr = cfg.lr

    seed_everything(seed)
    _load_dotenv_if_needed()
    master_bytes = load_master_secret()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("SPIKE Day 1 running on device=%s", device)

    trainset, testset = load_cifar10(Path("./data"), download=True)
    server_ref, held_out_eval = split_server_reference_and_eval(testset, seed=seed)
    partitions = partition_iid(trainset, n_clients=n_clients, seed=seed)

    # Build 50 key-derived triggered images from server_ref, strictly excluding class 0.
    trigger = derive_trigger_pattern(
        master_bytes,
        trigger_index=0,
        n_pixels=cfg.trigger_size,
        image_size=32,
        watermark_class=cfg.watermark_class,
        blend_alpha=cfg.trigger_blend_alpha,
    )
    triggered_pairs, ssim_scores = trigger.build_trigger_dataset(
        server_ref,
        n_triggers=cfg.n_trigger_queries,
        seed=seed,
        normalized_input=True,
    )
    mean_ssim = float(np.mean(ssim_scores))
    min_ssim = float(np.min(ssim_scores))
    logger.info(
        "Trigger set ready: n=%d mean_SSIM=%.4f min_SSIM=%.4f (target > 0.98)",
        len(triggered_pairs),
        mean_ssim,
        min_ssim,
    )
    if mean_ssim <= 0.98:
        raise RuntimeError(f"Trigger SSIM too low: mean_ssim={mean_ssim:.4f}")

    # Initialize global model and 5 FedMarkClient instances (sequential on 1 GPU).
    global_model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    global_params = global_model.get_parameters_as_ndarrays()

    clients = [
        FedMarkClient(
            cid=i,
            trainset=partitions[i],
            valset=None,
            device=device,
            batch_size=batch_size,
            num_workers=2,
            seed=seed + i,
            use_amp=True,
        )
        for i in range(n_clients)
    ]

    eval_model, eval_loader = make_central_evaluator(held_out_eval, device=device)

    final_acc = 0.0
    for fl_round in range(1, rounds + 1):
        updates: list[tuple[list[np.ndarray], int]] = []
        for client in clients:
            updated_params, n_examples, _ = client.fit(
                global_params,
                {"local_epochs": local_epochs, "lr": lr, "seed": seed + fl_round},
            )
            updates.append((updated_params, n_examples))

        global_params = _fedavg_ndarrays(updates)
        eval_loss, eval_acc = evaluate_global_model(
            eval_model, eval_loader, global_params, device=device
        )
        final_acc = eval_acc
        logger.info(
            "[Round %02d/%02d] held_out_loss=%.4f held_out_acc=%.4f",
            fl_round,
            rounds,
            eval_loss,
            eval_acc,
        )

    global_model.set_parameters_from_ndarrays(global_params)
    pre_wm_acc = _measure_trigger_accuracy(global_model, triggered_pairs, device)
    logger.info(
        "Pre-injection summary: clean_acc=%.4f (target >= 0.50), pre_trigger_acc=%.4f",
        final_acc,
        pre_wm_acc,
    )

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "spike_round10.safetensors"
    contiguous_state = {
        k: v.detach().cpu().contiguous() for k, v in global_model.state_dict().items()
    }
    save_file(contiguous_state, str(ckpt_path))
    logger.info("Saved Day 9 spike checkpoint to %s", ckpt_path)

    if final_acc < 0.50:
        raise RuntimeError(
            f"SPIKE Day 1 clean accuracy {final_acc:.4f} did not reach 50% target."
        )


if __name__ == "__main__":
    main()
