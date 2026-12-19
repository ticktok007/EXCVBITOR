"""Type-safe ExperimentConfig dataclass loaded and validated via StrictYAML.

Security note:
    Uses ``strictyaml`` exclusively — NEVER PyYAML — so untrusted YAML tags
    (e.g. ``!!python/object/apply``) cannot execute arbitrary Python code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strictyaml import Float, Int, Map, Optional, load

DEFAULT_CONFIG_PATH = Path("config/experiment.yaml")

EXPERIMENT_CONFIG_SCHEMA = Map(
    {
        # Federated learning core
        "n_clients": Int(),
        "rounds": Int(),
        "local_epochs": Int(),
        "lr": Float(),
        Optional("min_lr", default=0.001): Float(),
        Optional("warmup_rounds", default=3): Int(),
        Optional("server_momentum", default=0.0): Float(),
        Optional("momentum", default=0.9): Float(),
        Optional("weight_decay", default=0.0005): Float(),
        "batch_size": Int(),
        "alpha_dirichlet": Float(),
        Optional("num_gpus_per_client", default=0.5): Float(),
        # Layer 2 — Ownership watermark
        "watermark_lr": Float(),
        "watermark_K_max": Int(),
        Optional("watermark_momentum", default=0.9): Float(),
        "watermark_start_round": Int(),
        "early_stop_threshold": Float(),
        Optional("clean_interleave_every", default=3): Int(),
        Optional("clean_lr_scale", default=8.0): Float(),
        Optional("clean_ref_batch_size", default=256): Int(),
        "trigger_size": Int(),
        Optional("trigger_blend_alpha", default=0.35): Float(),
        "watermark_class": Int(),
        "n_trigger_queries": Int(),
        # Layer 3 — Traitor tracing (client fingerprinting)
        "delta_min": Float(),
        "delta_max": Float(),
        # Evaluation & Byzantine defence
        Optional("n_seeds_headline", default=5): Int(),
        Optional("n_seeds_sweep", default=3): Int(),
        "krum_f": Int(),
    }
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated FedMark experiment hyperparameters loaded from YAML."""

    # Federated learning core
    n_clients: int
    rounds: int
    local_epochs: int
    lr: float
    batch_size: int
    alpha_dirichlet: float

    # Layer 2 — Ownership watermark
    watermark_lr: float
    watermark_K_max: int
    watermark_start_round: int
    early_stop_threshold: float
    trigger_size: int
    watermark_class: int
    n_trigger_queries: int

    # Layer 3 — Traitor tracing
    delta_min: float
    delta_max: float

    # Evaluation & Byzantine defence
    krum_f: int
    n_seeds_headline: int = 5
    n_seeds_sweep: int = 3

    # Additional validated training / injection controls
    min_lr: float = 0.001
    warmup_rounds: int = 3
    server_momentum: float = 0.0
    momentum: float = 0.9
    weight_decay: float = 0.0005
    num_gpus_per_client: float = 0.5
    watermark_momentum: float = 0.9
    clean_interleave_every: int = 3
    clean_lr_scale: float = 8.0
    clean_ref_batch_size: int = 256
    trigger_blend_alpha: float = 0.35

    def __post_init__(self) -> None:
        if self.n_clients < 1:
            raise ValueError(f"n_clients must be >= 1, got {self.n_clients}.")
        if self.krum_f < 0:
            raise ValueError(f"krum_f must be >= 0, got {self.krum_f}.")
        # Blanchard et al. (NeurIPS 2017) Krum condition: n > 2f + 2 (NOT n/4).
        if not self.n_clients > 2 * self.krum_f + 2:
            raise ValueError(
                f"Krum requires n_clients > 2 * krum_f + 2; got "
                f"n_clients={self.n_clients}, krum_f={self.krum_f} "
                f"(2*f+2={2 * self.krum_f + 2})."
            )

        if self.rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {self.rounds}.")
        if not 1 <= self.watermark_start_round < self.rounds:
            raise ValueError(
                f"watermark_start_round must satisfy 1 <= watermark_start_round < rounds; "
                f"got watermark_start_round={self.watermark_start_round}, rounds={self.rounds}."
            )

        if not (0.0 < self.delta_min < self.delta_max < 0.2):
            raise ValueError(
                f"Fingerprint bounds must satisfy 0 < delta_min < delta_max < 0.2; "
                f"got delta_min={self.delta_min}, delta_max={self.delta_max}."
            )

        if self.local_epochs < 1:
            raise ValueError(f"local_epochs must be >= 1, got {self.local_epochs}.")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}.")
        if self.min_lr < 0.0:
            raise ValueError(f"min_lr must be >= 0, got {self.min_lr}.")
        if self.warmup_rounds < 0:
            raise ValueError(f"warmup_rounds must be >= 0, got {self.warmup_rounds}.")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {self.momentum}.")
        if not 0.0 <= self.server_momentum < 1.0:
            raise ValueError(
                f"server_momentum must be in [0, 1), got {self.server_momentum}."
            )
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.alpha_dirichlet <= 0.0:
            raise ValueError(
                f"alpha_dirichlet must be > 0, got {self.alpha_dirichlet}."
            )
        if self.num_gpus_per_client < 0.0:
            raise ValueError(
                f"num_gpus_per_client must be >= 0, got {self.num_gpus_per_client}."
            )

        if self.watermark_lr <= 0.0:
            raise ValueError(f"watermark_lr must be > 0, got {self.watermark_lr}.")
        if self.watermark_K_max < 1:
            raise ValueError(
                f"watermark_K_max must be >= 1, got {self.watermark_K_max}."
            )
        if not 0.0 <= self.watermark_momentum < 1.0:
            raise ValueError(
                f"watermark_momentum must be in [0, 1), got {self.watermark_momentum}."
            )
        if not 0.0 < self.early_stop_threshold <= 1.0:
            raise ValueError(
                f"early_stop_threshold must be in (0, 1], got {self.early_stop_threshold}."
            )
        if self.clean_interleave_every < 0:
            raise ValueError(
                f"clean_interleave_every must be >= 0, got {self.clean_interleave_every}."
            )
        if self.clean_lr_scale <= 0.0:
            raise ValueError(f"clean_lr_scale must be > 0, got {self.clean_lr_scale}.")
        if self.clean_ref_batch_size < 1:
            raise ValueError(
                f"clean_ref_batch_size must be >= 1, got {self.clean_ref_batch_size}."
            )
        if self.trigger_size < 1:
            raise ValueError(f"trigger_size must be >= 1, got {self.trigger_size}.")
        if not 0.0 < self.trigger_blend_alpha <= 1.0:
            raise ValueError(
                f"trigger_blend_alpha must be in (0, 1], got {self.trigger_blend_alpha}."
            )
        if not 0 <= self.watermark_class < 10:
            raise ValueError(
                f"watermark_class must be in [0, 9] for CIFAR-10, got {self.watermark_class}."
            )
        if self.n_trigger_queries < 1:
            raise ValueError(
                f"n_trigger_queries must be >= 1, got {self.n_trigger_queries}."
            )
        if self.n_seeds_headline < 1:
            raise ValueError(
                f"n_seeds_headline must be >= 1, got {self.n_seeds_headline}."
            )
        if self.n_seeds_sweep < 1:
            raise ValueError(f"n_seeds_sweep must be >= 1, got {self.n_seeds_sweep}.")


def load_experiment_config_from_str(yaml_text: str) -> ExperimentConfig:
    """Parse and validate a YAML string into :class:`ExperimentConfig` using StrictYAML."""
    parsed = load(yaml_text, EXPERIMENT_CONFIG_SCHEMA)
    data: dict[str, Any] = dict(parsed.data)
    return ExperimentConfig(**data)


def load_experiment_config(path: str | Path = DEFAULT_CONFIG_PATH) -> ExperimentConfig:
    """Load and validate an experiment YAML file into :class:`ExperimentConfig`."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Experiment config file not found: {cfg_path}")
    return load_experiment_config_from_str(cfg_path.read_text(encoding="utf-8"))
