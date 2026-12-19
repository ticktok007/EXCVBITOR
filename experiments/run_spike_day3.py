"""SPIKE Day 3 (Day 11): Multi-step early-stop + clean-interleave 20-round FL validation.

Runs:
  1. Non-watermarked 20-round FL baseline (5 IID clients, ResNet-18-CIFAR GroupNorm).
  2. Watermarked 20-round FL with identical initialization & client seeds, using
     multi-step gradient-descent injection, early stopping (threshold=0.95), and
     clean reference data interleaving every 3rd injection step.

Gates verified at Round 20:
  (a) trigger_accuracy > 0.70 (target > 70% at round 20; full 50-round training targets >= 90%).
  (b) clean held-out accuracy degradation <= 0.02 (within 2% of non-watermarked baseline).

Saves JSON summary to checkpoints/spike_day3_metrics.json for docs/spike_results.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Subset

from client.client import FedMarkClient, seed_everything
from client.dataloader import (
    load_cifar10,
    partition_iid,
    split_server_reference_and_eval,
)
from config.config import DEFAULT_CONFIG_PATH, load_experiment_config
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


def _run_quick_calibration(
    trainset: Any,
    server_ref: Subset[Any],
    held_out_eval: Subset[Any],
    triggered_pairs: list[tuple[torch.Tensor, int]],
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    """Verify multi-step early-stop convergence & 50k client-round retention."""
    ckpt = Path("checkpoints/spike_warmup.safetensors")
    if not ckpt.exists():
        raise FileNotFoundError(f"Expected warm-up checkpoint at {ckpt}")

    model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    model.load_state_dict(load_file(str(ckpt), device=str(device)))
    base_params = model.get_parameters_as_ndarrays()

    eval_model, eval_loader = make_central_evaluator(held_out_eval, device=device)
    _, base_clean = evaluate_global_model(eval_model, eval_loader, base_params, device=device)
    logger.info("Warmup checkpoint clean_acc=%.4f", base_clean)

    g = torch.Generator().manual_seed(args.seed)
    clean_loader: DataLoader[Any] = DataLoader(
        server_ref,
        batch_size=128,
        shuffle=True,
        generator=g,
    )
    inj = WatermarkInjector(
        model=model,
        trigger_pairs=triggered_pairs,
        device=device,
        lr_wm=0.0025,
        k_max=150,
        momentum=0.9,
        early_stop_threshold=0.95,
        start_round=1,
        clean_ref_loader=clean_loader,
        clean_interleave_every=3,
        clean_lr_scale=8.0,
    )
    res1 = inj.inject(base_params, current_round=1)
    _, c1 = evaluate_global_model(eval_model, eval_loader, res1.params, device=device)
    logger.info(
        "Pass 1 | K_used=%3d clean_steps=%2d | trig=%.4f | clean=%.4f (drop=%+.4f)",
        res1.steps_used,
        res1.clean_steps_used,
        res1.trigger_accuracy,
        c1,
        base_clean - c1,
    )

    partitions = partition_iid(trainset, n_clients=args.n_clients, seed=args.seed)
    updates: list[tuple[list[np.ndarray], int]] = []
    for idx in range(args.n_clients):
        client = FedMarkClient(
            cid=idx,
            trainset=partitions[idx],
            valset=None,
            device=device,
            batch_size=args.batch_size,
            num_workers=2,
            seed=args.seed + idx,
            use_amp=True,
        )
        p_upd, n_ex, _ = client.fit(
            res1.params,
            {"local_epochs": args.local_epochs, "lr": args.client_lr, "seed": args.seed + 500 + idx},
        )
        updates.append((p_upd, n_ex))
    agg_params = _fedavg_ndarrays(updates)
    pre_trig2 = inj.evaluate_trigger_accuracy(agg_params)
    _, clean_agg = evaluate_global_model(eval_model, eval_loader, agg_params, device=device)
    res2 = inj.inject(agg_params, current_round=2)
    _, c2 = evaluate_global_model(eval_model, eval_loader, res2.params, device=device)
    logger.info(
        "After 50k client round | pre_trig=%.4f clean_agg=%.4f -> Pass 2 (K_used=%3d): post_trig=%.4f clean=%.4f (vs_agg=%+.4f)",
        pre_trig2,
        clean_agg,
        res2.steps_used,
        res2.trigger_accuracy,
        c2,
        c2 - clean_agg,
    )


def run_fl_simulation(
    *,
    label: str,
    init_params: list[np.ndarray],
    partitions: list[Subset[Any]],
    eval_model: torch.nn.Module,
    eval_loader: DataLoader[Any],
    triggered_pairs: list[tuple[torch.Tensor, int]],
    device: torch.device,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    client_lr: float,
    seed: int,
    injector: WatermarkInjector | None,
    ckpt_dir: Path | None = None,
    cfg_signature: dict[str, Any] | None = None,
) -> tuple[list[dict[str, float]], list[np.ndarray]]:
    """Run ``rounds`` of FL (with or without server-side watermark injection) with per-round resume."""
    n_clients = len(partitions)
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

    probe_model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    probe = WatermarkInjector(
        model=probe_model,
        trigger_pairs=triggered_pairs,
        device=device,
        lr_wm=1e-3,
        k_max=1,
    )

    global_params = [p.copy() for p in init_params]
    history: list[dict[str, float]] = []
    start_r = 1

    meta_path = ckpt_dir / f"spike_day3_{label.lower()}_progress.json" if ckpt_dir else None
    weights_path = ckpt_dir / f"spike_day3_{label.lower()}_progress.safetensors" if ckpt_dir else None
    if (
        meta_path is not None
        and weights_path is not None
        and meta_path.exists()
        and weights_path.exists()
    ):
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved_meta.get("cfg_signature") == cfg_signature:
            history = saved_meta["history"]
            start_r = len(history) + 1
            probe_model.load_state_dict(load_file(str(weights_path), device=str(device)))
            global_params = probe_model.get_parameters_as_ndarrays()
            logger.info(
                "Resuming %s from round %d/%d (last clean_acc=%.4f)",
                label,
                start_r,
                rounds,
                history[-1]["test_accuracy"] if history else 0.0,
            )

    for r in range(start_r, rounds + 1):
        updates: list[tuple[list[np.ndarray], int]] = []
        for idx, client in enumerate(clients):
            p_upd, n_ex, _ = client.fit(
                global_params,
                {
                    "local_epochs": local_epochs,
                    "lr": client_lr,
                    "seed": seed + r * 100 + idx,
                },
            )
            updates.append((p_upd, n_ex))

        agg_params = _fedavg_ndarrays(updates)
        pre_inj_trig = probe.evaluate_trigger_accuracy(agg_params)

        steps_used = 0
        clean_steps = 0
        direction_dot = 0.0
        if injector is not None:
            inj_res = injector.inject(agg_params, current_round=r)
            global_params = inj_res.params
            trig_acc = inj_res.trigger_accuracy
            steps_used = inj_res.steps_used
            clean_steps = inj_res.clean_steps_used
            direction_dot = inj_res.direction_dot
        else:
            global_params = agg_params
            trig_acc = pre_inj_trig

        eval_loss, eval_acc = evaluate_global_model(
            eval_model, eval_loader, global_params, device=device
        )

        record = {
            "round": float(r),
            "test_loss": float(eval_loss),
            "test_accuracy": float(eval_acc),
            "pre_inject_trigger_accuracy": float(pre_inj_trig),
            "trigger_accuracy": float(trig_acc),
            "k_steps_used": float(steps_used),
            "clean_steps_used": float(clean_steps),
            "direction_dot": float(direction_dot),
        }
        history.append(record)
        if meta_path is not None and weights_path is not None:
            probe_model.set_parameters_from_ndarrays(global_params)
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in probe_model.state_dict().items()},
                str(weights_path),
            )
            meta_path.write_text(
                json.dumps({"cfg_signature": cfg_signature, "history": history}, indent=2),
                encoding="utf-8",
            )
        logger.info(
            "[%s | R%02d/%02d] clean_acc=%.4f | pre_trig=%.2f -> post_trig=%.2f | K=%d (clean=%d)",
            label,
            r,
            rounds,
            eval_acc,
            pre_inj_trig,
            trig_acc,
            steps_used,
            clean_steps,
        )

    return history, global_params


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    pre_args, _ = pre_parser.parse_known_args()
    cfg = load_experiment_config(pre_args.config)

    p = argparse.ArgumentParser(description="Run SPIKE Day 3 (20-round watermarked vs baseline FL).")
    p.add_argument("--config", type=Path, default=pre_args.config)
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--rounds", type=int, default=min(20, cfg.rounds))
    p.add_argument("--n-clients", type=int, default=min(5, cfg.n_clients))
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--client-lr", type=float, default=cfg.lr)
    p.add_argument("--lr-wm", type=float, default=cfg.watermark_lr)
    p.add_argument("--k-max", type=int, default=cfg.watermark_K_max)
    p.add_argument("--start-round", type=int, default=cfg.watermark_start_round)
    p.add_argument("--early-stop", type=float, default=cfg.early_stop_threshold)
    p.add_argument("--clean-interleave-every", type=int, default=cfg.clean_interleave_every)
    p.add_argument("--clean-lr-scale", type=float, default=cfg.clean_lr_scale)
    p.add_argument("--reuse-baseline", action="store_true", help="Reuse cached baseline history if matching config exists.")
    p.add_argument("--baseline-only", action="store_true", help="Run and cache the non-watermarked baseline only.")
    p.add_argument("--train-subset", type=int, default=0, help="Optional subset size for fast dry-runs (0 = full 50k).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    _load_dotenv_if_needed()
    master_bytes = load_master_secret()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("SPIKE Day 3 running on device=%s", device)

    trainset, testset = load_cifar10(Path("./data"), download=False)
    server_ref, held_out_eval = split_server_reference_and_eval(testset, seed=args.seed)

    cfg = load_experiment_config(args.config)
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
        seed=args.seed,
        normalized_input=True,
    )
    mean_ssim = float(np.mean(ssim_scores))
    logger.info("Trigger set ready: n=%d mean_SSIM=%.4f", len(triggered_pairs), mean_ssim)

    if args.calibrate_only:
        _run_quick_calibration(trainset, server_ref, held_out_eval, triggered_pairs, device, args)
        return

    active_train: Any = trainset
    if args.train_subset > 0:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(trainset), size=args.train_subset, replace=False).tolist()
        active_train = Subset(trainset, idx)
        logger.info("Using fast calibration train subset of %d images", args.train_subset)

    partitions = partition_iid(active_train, n_clients=args.n_clients, seed=args.seed)
    eval_model, eval_loader = make_central_evaluator(held_out_eval, device=device)

    seed_everything(args.seed)
    init_model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    init_params = init_model.get_parameters_as_ndarrays()

    out_dir = Path("checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_cache_path = out_dir / "spike_day3_baseline20.json"
    baseline_cfg_key = {
        "rounds": args.rounds,
        "n_clients": args.n_clients,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "client_lr": args.client_lr,
        "train_subset": args.train_subset,
        "seed": args.seed,
    }

    baseline_hist: list[dict[str, float]] | None = None
    if args.reuse_baseline and baseline_cache_path.exists():
        cached = json.loads(baseline_cache_path.read_text(encoding="utf-8"))
        if cached.get("config") == baseline_cfg_key:
            baseline_hist = cached["baseline_history"]
            logger.info(
                "Reusing cached %d-round baseline from %s (final clean_acc=%.4f)",
                args.rounds,
                baseline_cache_path,
                baseline_hist[-1]["test_accuracy"],
            )

    if baseline_hist is None:
        logger.info("=== Running %d-round NON-WATERMARKED baseline ===", args.rounds)
        baseline_hist, baseline_final_params = run_fl_simulation(
            label="BASELINE",
            init_params=init_params,
            partitions=partitions,
            eval_model=eval_model,
            eval_loader=eval_loader,
            triggered_pairs=triggered_pairs,
            device=device,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            client_lr=args.client_lr,
            seed=args.seed,
            injector=None,
            ckpt_dir=out_dir,
            cfg_signature=baseline_cfg_key,
        )
        baseline_cache_path.write_text(
            json.dumps({"config": baseline_cfg_key, "baseline_history": baseline_hist}, indent=2),
            encoding="utf-8",
        )
        init_model.set_parameters_from_ndarrays(baseline_final_params)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in init_model.state_dict().items()},
            str(out_dir / "spike_day3_baseline_r20.safetensors"),
        )
        logger.info("Cached baseline history to %s", baseline_cache_path)

    if args.baseline_only:
        return

    g = torch.Generator().manual_seed(args.seed)
    clean_ref_loader: DataLoader[Any] = DataLoader(
        server_ref,
        batch_size=cfg.clean_ref_batch_size,
        shuffle=True,
        generator=g,
    )
    wm_model = build_resnet18_cifar(num_classes=10).to(
        device=device,
        memory_format=torch.channels_last,  # type: ignore[call-overload]
    )
    injector = WatermarkInjector(
        model=wm_model,
        trigger_pairs=triggered_pairs,
        device=device,
        lr_wm=args.lr_wm,
        k_max=args.k_max,
        early_stop_threshold=args.early_stop,
        start_round=args.start_round,
        clean_ref_loader=clean_ref_loader,
        clean_interleave_every=args.clean_interleave_every,
        clean_lr_scale=args.clean_lr_scale,
    )

    logger.info(
        "=== Running %d-round WATERMARKED FL (lr_wm=%.4f, K_max=%d, start=%d, interleave=%d, clean_scale=%.2f) ===",
        args.rounds,
        args.lr_wm,
        args.k_max,
        args.start_round,
        args.clean_interleave_every,
        args.clean_lr_scale,
    )
    wm_cfg_key = {
        **baseline_cfg_key,
        "lr_wm": args.lr_wm,
        "k_max": args.k_max,
        "start_round": args.start_round,
        "early_stop": args.early_stop,
        "clean_interleave_every": args.clean_interleave_every,
        "clean_lr_scale": args.clean_lr_scale,
    }
    wm_hist, _ = run_fl_simulation(
        label="WATERMARK",
        init_params=init_params,
        partitions=partitions,
        eval_model=eval_model,
        eval_loader=eval_loader,
        triggered_pairs=triggered_pairs,
        device=device,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        client_lr=args.client_lr,
        seed=args.seed,
        injector=injector,
        ckpt_dir=out_dir,
        cfg_signature=wm_cfg_key,
    )

    base_final = baseline_hist[-1]["test_accuracy"]
    wm_final = wm_hist[-1]["test_accuracy"]
    wm_trig_final = wm_hist[-1]["trigger_accuracy"]
    wm_pre_trig_final = wm_hist[-1]["pre_inject_trigger_accuracy"]
    acc_drop = base_final - wm_final

    logger.info(
        "=== SPIKE Day 3 SUMMARY (Round %d) ===\n"
        "  Baseline test_accuracy    : %.4f\n"
        "  Watermarked test_accuracy : %.4f (degradation = %+.4f, target <= 0.0200)\n"
        "  Trigger accuracy (post)   : %.4f (target > 0.7000)\n"
        "  Trigger accuracy (pre-agg): %.4f (retained after client local training!)",
        args.rounds,
        base_final,
        wm_final,
        acc_drop,
        wm_trig_final,
        wm_pre_trig_final,
    )

    summary_path = out_dir / "spike_day3_metrics.json"
    summary_payload = {
        "config": {
            "rounds": args.rounds,
            "n_clients": args.n_clients,
            "local_epochs": args.local_epochs,
            "batch_size": args.batch_size,
            "client_lr": args.client_lr,
            "lr_wm": args.lr_wm,
            "k_max": args.k_max,
            "start_round": args.start_round,
            "early_stop": args.early_stop,
            "clean_interleave_every": args.clean_interleave_every,
            "clean_lr_scale": args.clean_lr_scale,
            "train_subset": args.train_subset,
            "mean_ssim": mean_ssim,
            "seed": args.seed,
        },
        "final": {
            "baseline_test_accuracy": base_final,
            "watermarked_test_accuracy": wm_final,
            "accuracy_degradation": acc_drop,
            "final_trigger_accuracy": wm_trig_final,
            "final_pre_inject_trigger_accuracy": wm_pre_trig_final,
        },
        "baseline_history": baseline_hist,
        "watermarked_history": wm_hist,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved SPIKE Day 3 metrics to %s", summary_path)

    if wm_trig_final <= 0.70:
        raise RuntimeError(
            f"SPIKE Day 3 gate FAILED: trigger_accuracy={wm_trig_final:.4f} <= 0.70"
        )
    if acc_drop > 0.02:
        raise RuntimeError(
            f"SPIKE Day 3 gate FAILED: accuracy_degradation={acc_drop:.4f} > 0.02 (reduce K_max or lr_wm)"
        )
    logger.info("SPIKE Day 3 ALL GATES PASSED!")


if __name__ == "__main__":
    main()
