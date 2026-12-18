"""Generate Figure 1a: 3-panel FL convergence (IID vs. Dirichlet alpha=0.5 vs. alpha=0.1).

Plots per-round mean held-out test accuracy (%) with Student-t 95% confidence interval
shaded bands across seeds (df = n_seeds - 1) for ResNet-18-CIFAR (GroupNorm).

Usage:
    PYTHONPATH=. python experiments/plot_figure1a.py
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.run_baseline import summarize_seed_accuracies

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PanelCurveData:
    """Aggregated multi-seed convergence trajectory for one subplot panel."""

    title: str
    rounds: np.ndarray
    seed_matrix_pct: np.ndarray
    mean_pct: np.ndarray
    ci_low_pct: np.ndarray
    ci_high_pct: np.ndarray
    final_mean_pct: float
    final_ci_half_pct: float
    n_seeds: int
    df: int


def compute_panel_curves(
    progress_files: Sequence[Path],
    *,
    title: str,
) -> PanelCurveData:
    """Load ``*_progress.json`` files for one regime and compute per-round 95% Student-t CIs."""
    if not progress_files:
        raise FileNotFoundError(f"No progress JSON files found for panel '{title}'.")

    trajectories: list[list[float]] = []
    rounds_ref: list[int] | None = None

    for path in sorted(progress_files):
        payload = json.loads(path.read_text(encoding="utf-8"))
        history = sorted(payload["history"], key=lambda r: int(r["round"]))
        r_nums = [int(rec["round"]) for rec in history]
        accs_pct = [float(rec["test_accuracy"]) * 100.0 for rec in history]

        if rounds_ref is None:
            rounds_ref = r_nums
        elif r_nums != rounds_ref:
            raise ValueError(
                f"Round index mismatch in {path.name}: expected {len(rounds_ref)} rounds, "
                f"got {len(r_nums)}."
            )
        trajectories.append(accs_pct)

    assert rounds_ref is not None
    seed_matrix = np.asarray(trajectories, dtype=np.float64)  # shape: (n_seeds, n_rounds)
    n_seeds, n_rounds = seed_matrix.shape

    mean_arr = np.zeros(n_rounds, dtype=np.float64)
    low_arr = np.zeros(n_rounds, dtype=np.float64)
    high_arr = np.zeros(n_rounds, dtype=np.float64)

    last_stats: dict[str, float] = {}
    for r_idx in range(n_rounds):
        col = (seed_matrix[:, r_idx] / 100.0).tolist()
        st = summarize_seed_accuracies(col)
        mean_arr[r_idx] = st["mean"] * 100.0
        low_arr[r_idx] = max(0.0, st["ci95_low"] * 100.0)
        high_arr[r_idx] = min(100.0, st["ci95_high"] * 100.0)
        last_stats = st

    return PanelCurveData(
        title=title,
        rounds=np.asarray(rounds_ref, dtype=np.int64),
        seed_matrix_pct=seed_matrix,
        mean_pct=mean_arr,
        ci_low_pct=low_arr,
        ci_high_pct=high_arr,
        final_mean_pct=last_stats["mean"] * 100.0,
        final_ci_half_pct=last_stats["ci95_half_width"] * 100.0,
        n_seeds=n_seeds,
        df=int(last_stats["df"]),
    )


def render_figure1a(
    panels: Sequence[PanelCurveData],
    output_png: Path,
    *,
    output_pdf: Path | None = None,
) -> Path:
    """Render the 3-panel Figure 1a convergence plot to PNG (and optional PDF)."""
    if len(panels) != 3:
        raise ValueError(f"Figure 1a requires exactly 3 panels, got {len(panels)}.")

    output_png.parent.mkdir(parents=True, exist_ok=True)

    colors = ("#1b6ca8", "#d97706", "#b91c1c")
    panel_labels = ("(a)", "(b)", "(c)")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharey=True)

    for idx, (ax, panel, color, plabel) in enumerate(
        zip(axes, panels, colors, panel_labels, strict=True)
    ):
        for s_idx in range(panel.n_seeds):
            ax.plot(
                panel.rounds,
                panel.seed_matrix_pct[s_idx],
                color=color,
                alpha=0.18,
                linewidth=1.0,
            )

        ax.fill_between(
            panel.rounds,
            panel.ci_low_pct,
            panel.ci_high_pct,
            color=color,
            alpha=0.24,
            label=f"95% CI (t-dist, df={panel.df})",
        )
        ax.plot(
            panel.rounds,
            panel.mean_pct,
            color=color,
            linewidth=2.3,
            label=f"Mean ({panel.n_seeds} seeds)",
        )

        ax.set_title(f"{plabel} {panel.title}", fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Federated Round", fontsize=10.5)
        if idx == 0:
            ax.set_ylabel("Held-Out Test Accuracy (%)", fontsize=10.5)

        ax.set_xlim(int(panel.rounds[0]), int(panel.rounds[-1]))
        ax.set_ylim(5.0, 95.0)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)

        badge = (
            f"Round {int(panel.rounds[-1])}:\n"
            f"{panel.final_mean_pct:.2f}% ± {panel.final_ci_half_pct:.2f}%\n"
            f"(n={panel.n_seeds}, df={panel.df})"
        )
        ax.text(
            0.96,
            0.08,
            badge,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.5,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "white",
                "edgecolor": color,
                "alpha": 0.92,
            },
        )
        ax.legend(loc="upper left", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Figure 1a: FedAvg Baseline Convergence on CIFAR-10 (ResNet-18 with GroupNorm, 10 Clients)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    if output_pdf is not None:
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved Figure 1a PNG to %s", output_png)
    if output_pdf is not None:
        logger.info("Saved Figure 1a PDF to %s", output_pdf)
    return output_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot 3-panel Figure 1a baseline convergence.")
    parser.add_argument(
        "--iid-glob",
        type=str,
        default="checkpoints/baseline_iid_E2_s*_progress.json",
    )
    parser.add_argument(
        "--a05-glob",
        type=str,
        default="checkpoints/baseline_dir_a0.5_E2_s*_progress.json",
    )
    parser.add_argument(
        "--a01-glob",
        type=str,
        default="checkpoints/baseline_dir_a0.1_E2_s*_progress.json",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=Path("docs/figures/figure1a_baseline_convergence.png"),
    )
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=Path("docs/figures/figure1a_baseline_convergence.pdf"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    iid_files = [Path(p) for p in sorted(glob.glob(args.iid_glob))]
    a05_files = [Path(p) for p in sorted(glob.glob(args.a05_glob))]
    a01_files = [Path(p) for p in sorted(glob.glob(args.a01_glob))]

    panels = [
        compute_panel_curves(iid_files, title="IID Partition"),
        compute_panel_curves(a05_files, title="Non-IID Dirichlet (α = 0.5)"),
        compute_panel_curves(a01_files, title="Non-IID Dirichlet (α = 0.1)"),
    ]
    for p in panels:
        logger.info(
            "%-28s | n=%d (df=%d) | Round-%d: %.2f%% +/- %.2f%%",
            p.title,
            p.n_seeds,
            p.df,
            int(p.rounds[-1]),
            p.final_mean_pct,
            p.final_ci_half_pct,
        )
    render_figure1a(panels, args.out_png, output_pdf=args.out_pdf)


if __name__ == "__main__":
    main()
