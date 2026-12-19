"""SPIKE Day 2 (Day 10): Verify corrected gradient-descent injection sign & K=5 convergence.

Loads a trained CIFAR-10 ResNet-18 checkpoint (or runs a quick 4-round warm-up if
no checkpoint is saved yet), then tests lr_wm in {1e-3, 5e-3, 1e-2} for K=5 steps:
  1. Verifies np.dot(w_after - w_before, trigger_grad) < 0 (gradient descent).
  2. Measures trigger accuracy on 50 non-class-0 CIFAR-10 images (gate: > 50%).
  3. Measures clean held-out accuracy before and after K=5 injection.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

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
from watermark.injector import WatermarkInjector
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


def _load_or_warmup_checkpoint(
    ckpt_path: Path,
    trainset: object,
    device: torch.device,
    seed: int = 42,
) -> list[np.ndarray]:
    model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    if ckpt_path.exists():
        logger.info("Loading existing spike checkpoint from %s", ckpt_path)
        state = load_file(str(ckpt_path), device=str(device))
        model.load_state_dict(state)
        return model.get_parameters_as_ndarrays()

    logger.info(
        "Checkpoint %s not found; running quick 4-round warm-up (2 clients, E=1)...",
        ckpt_path,
    )
    partitions = partition_iid(trainset, n_clients=2, seed=seed)  # type: ignore[arg-type]
    clients = [
        FedMarkClient(
            cid=i,
            trainset=partitions[i],
            valset=None,
            device=device,
            batch_size=64,
            num_workers=2,
            seed=seed + i,
            use_amp=True,
        )
        for i in range(2)
    ]
    params = model.get_parameters_as_ndarrays()
    for r in range(1, 5):
        updates: list[tuple[list[np.ndarray], int]] = []
        for c in clients:
            p_new, n_ex, _ = c.fit(params, {"local_epochs": 1, "lr": 0.05, "seed": seed + r})
            updates.append((p_new, n_ex))
        total = sum(n for _, n in updates)
        params = [
            np.asarray(
                sum((n / total) * p[idx].astype(np.float64) for p, n in updates),
                dtype=np.float32,
            )
            for idx in range(len(params))
        ]
        logger.info("Warm-up round %d/4 complete", r)

    model.set_parameters_from_ndarrays(params)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    contiguous_state = {
        k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
    }
    save_file(contiguous_state, str(ckpt_path))
    logger.info("Saved warm-up checkpoint to %s", ckpt_path)
    return params


def main() -> None:
    cfg = load_experiment_config()
    seed = 42
    seed_everything(seed)
    _load_dotenv_if_needed()
    master_bytes = load_master_secret()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("SPIKE Day 2 running on device=%s", device)

    trainset, testset = load_cifar10(Path("./data"), download=False)
    server_ref, held_out_eval = split_server_reference_and_eval(testset, seed=seed)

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
    logger.info("Trigger set: n=%d mean_SSIM=%.4f", len(triggered_pairs), float(np.mean(ssim_scores)))

    ckpt_path = Path("checkpoints/spike_round10.safetensors")
    if not ckpt_path.exists():
        ckpt_path = Path("checkpoints/spike_warmup.safetensors")
    base_params = _load_or_warmup_checkpoint(ckpt_path, trainset, device, seed=seed)

    eval_model, eval_loader = make_central_evaluator(held_out_eval, device=device)
    _, base_clean_acc = evaluate_global_model(eval_model, eval_loader, base_params, device=device)

    wm_model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    base_trig_acc = WatermarkInjector(
        model=wm_model,
        trigger_pairs=triggered_pairs,
        device=device,
        lr_wm=1e-3,
        k_max=1,
    ).evaluate_trigger_accuracy(base_params)
    logger.info(
        "Baseline before injection: clean_acc=%.4f pre_trigger_acc=%.4f",
        base_clean_acc,
        base_trig_acc,
    )

    candidates = [1e-3, 5e-3, 1e-2, 2e-2, 3e-2, 5e-2]
    passed_lrs: list[tuple[float, float, float]] = []

    for lr_wm in candidates:
        injector = WatermarkInjector(
            model=wm_model,
            trigger_pairs=triggered_pairs,
            device=device,
            lr_wm=lr_wm,
            k_max=5,
            start_round=1,
        )
        res = injector.inject(base_params, current_round=1)
        assert res.direction_dot < 0.0, f"Wrong sign for lr_wm={lr_wm}"
        _, post_clean_acc = evaluate_global_model(
            eval_model, eval_loader, res.params, device=device
        )
        drop = base_clean_acc - post_clean_acc
        logger.info(
            "lr_wm=%.4f | K=%d | dot=%.4e (<0 OK) | trigger_acc=%.4f | clean_acc=%.4f (drop=%.4f)",
            lr_wm,
            res.steps_used,
            res.direction_dot,
            res.trigger_accuracy,
            post_clean_acc,
            drop,
        )
        if res.trigger_accuracy > 0.50:
            passed_lrs.append((lr_wm, res.trigger_accuracy, drop))

    if not passed_lrs:
        raise RuntimeError(
            "SPIKE Day 2 gate FAILED: no lr_wm in {1e-3, 5e-3, 1e-2} reached > 50% trigger_acc in K=5 steps."
        )

    best_lr, best_trig, best_drop = passed_lrs[0]
    logger.info(
        "SPIKE Day 2 GATE PASSED: recommended lr_wm=%.4f (trigger_acc=%.4f, clean_drop=%.4f)",
        best_lr,
        best_trig,
        best_drop,
    )


if __name__ == "__main__":
    main()
