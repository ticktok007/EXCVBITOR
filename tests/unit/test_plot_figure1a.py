"""Unit tests for Figure 1a 3-panel convergence plotter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.plot_figure1a import compute_panel_curves, render_figure1a


def _write_synthetic_progress(
    folder: Path,
    prefix: str,
    seeds: list[int],
    base_end_acc: float,
    rounds: int = 10,
) -> list[Path]:
    paths: list[Path] = []
    for idx, s in enumerate(seeds):
        history = []
        for r in range(1, rounds + 1):
            frac = r / rounds
            acc = 0.15 + (base_end_acc - 0.15) * frac + (idx - 1) * 0.005
            history.append({"round": float(r), "test_accuracy": acc, "test_loss": 1.0 - 0.5 * frac})
        p = folder / f"{prefix}_s{s}_progress.json"
        p.write_text(
            json.dumps({"config": {"seed": s}, "history": history}),
            encoding="utf-8",
        )
        paths.append(p)
    return paths


def test_compute_panel_curves_and_render_figure1a(tmp_path: Path) -> None:
    iid_files = _write_synthetic_progress(tmp_path, "iid", [42, 7, 123, 55, 91], 0.86)
    a05_files = _write_synthetic_progress(tmp_path, "a05", [42, 7, 123], 0.81)
    a01_files = _write_synthetic_progress(tmp_path, "a01", [42, 7, 123], 0.75)

    p_iid = compute_panel_curves(iid_files, title="IID")
    p_a05 = compute_panel_curves(a05_files, title="Dirichlet α=0.5")
    p_a01 = compute_panel_curves(a01_files, title="Dirichlet α=0.1")

    assert p_iid.n_seeds == 5 and p_iid.df == 4
    assert p_a05.n_seeds == 3 and p_a05.df == 2
    assert p_a01.n_seeds == 3 and p_a01.df == 2
    assert np.all(p_iid.ci_low_pct <= p_iid.mean_pct)
    assert np.all(p_iid.mean_pct <= p_iid.ci_high_pct)

    out_png = tmp_path / "figs" / "figure1a.png"
    out_pdf = tmp_path / "figs" / "figure1a.pdf"
    render_figure1a([p_iid, p_a05, p_a01], out_png, output_pdf=out_pdf)

    assert out_png.exists() and out_png.stat().st_size > 5_000
    assert out_pdf.exists() and out_pdf.stat().st_size > 2_000
