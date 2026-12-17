"""Import Kaggle/remote JSON round histories into the local authenticated MLflow server.

Usage (after unzipping Kaggle output into checkpoints/):
    PYTHONPATH=. python experiments/import_to_mlflow.py \
        --glob "checkpoints/baseline_iid_s*_progress.json" \
        --experiment baseline \
        --compute kaggle_t4
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

from config.mlflow_setup import (
    DEFAULT_TRACKING_URI,
    assert_safe_mlflow_payload,
    load_dotenv_into_environ,
    validate_localhost_tracking_uri,
)
from experiments.run_baseline import summarize_seed_accuracies

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def import_progress_files(
    files: list[Path],
    *,
    experiment: str,
    tracking_uri: str | None = None,
    compute_tag: str = "kaggle_t4",
) -> dict[str, Any]:
    """Log each saved ``*_progress.json`` file as its own MLflow run and return CI summary."""
    if not files:
        raise FileNotFoundError("No progress JSON files matched.")

    load_dotenv_into_environ()
    resolved_uri = validate_localhost_tracking_uri(
        tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment)

    final_accs: list[float] = []
    per_seed: dict[int, float] = {}

    for path in sorted(files):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg: dict[str, Any] = payload["config"]
        history: list[dict[str, float]] = payload["history"]
        seed = int(cfg["seed"])
        partition = str(cfg.get("partition", "iid"))
        local_epochs = int(cfg.get("local_epochs", 1))
        alpha = cfg.get("alpha", 0.5)

        tags = {
            "phase": "1",
            "dataset": "cifar10",
            "model": "resnet18_cifar",
            "partition": partition,
            "seed": str(seed),
            "compute": compute_tag,
        }
        assert_safe_mlflow_payload(tags)
        assert_safe_mlflow_payload(cfg)

        run_name = (
            f"fedavg_{partition}_E{local_epochs}_s{seed}"
            if partition == "iid"
            else f"fedavg_{partition}_a{alpha}_E{local_epochs}_s{seed}"
        )
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags(tags)
            mlflow.log_params(cfg)
            for rec in history:
                step = int(rec["round"])
                metrics = {
                    k: float(v)
                    for k, v in rec.items()
                    if k != "round" and np.isfinite(float(v))
                }
                mlflow.log_metrics(metrics, step=step)

        final_acc = float(history[-1]["test_accuracy"])
        final_accs.append(final_acc)
        per_seed[seed] = final_acc
        logger.info(
            "Imported %s -> seed=%d (%d rounds, final_acc=%.4f)",
            path.name,
            seed,
            len(history),
            final_acc,
        )

    summary = summarize_seed_accuracies(final_accs)
    logger.info(
        "=== IMPORTED %s SUMMARY (%d seeds, df=%d, t=%.4f) ===\n"
        "  Per-seed accuracies: %s\n"
        "  Mean +/- 95%% CI: %.4f +/- %.4f (%.2f%% +/- %.2f%%) | Range: [%.2f%%, %.2f%%]",
        experiment.upper(),
        len(final_accs),
        int(summary["df"]),
        summary["t_crit"],
        {s: round(a, 4) for s, a in sorted(per_seed.items())},
        summary["mean"],
        summary["ci95_half_width"],
        summary["mean"] * 100.0,
        summary["ci95_half_width"] * 100.0,
        summary["ci95_low"] * 100.0,
        summary["ci95_high"] * 100.0,
    )
    return {"per_seed": per_seed, "summary": summary}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import Kaggle/remote JSON logs into local MLflow.")
    parser.add_argument(
        "--glob",
        dest="patterns",
        type=str,
        nargs="+",
        default=["checkpoints/baseline_iid_E2_s*_progress.json"],
        help="Glob pattern(s) or expanded file paths matching *_progress.json files.",
    )
    parser.add_argument("--experiment", type=str, default="baseline")
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--compute", type=str, default="kaggle_t4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matched_set: set[Path] = set()
    for pat in args.patterns:
        expanded = glob.glob(pat)
        if expanded:
            matched_set.update(Path(p) for p in expanded)
        elif Path(pat).exists():
            matched_set.add(Path(pat))
    import_progress_files(
        sorted(matched_set),
        experiment=args.experiment,
        tracking_uri=args.tracking_uri,
        compute_tag=args.compute,
    )


if __name__ == "__main__":
    main()
