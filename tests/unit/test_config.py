"""Unit tests for config.config (ExperimentConfig, StrictYAML schema, security invariants)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from strictyaml import YAMLError

from config.config import (
    DEFAULT_CONFIG_PATH,
    ExperimentConfig,
    load_experiment_config,
    load_experiment_config_from_str,
)

_MINIMAL_VALID_YAML = """
n_clients: 10
rounds: 50
local_epochs: 2
lr: 0.06
batch_size: 64
alpha_dirichlet: 0.5
watermark_lr: 0.002
watermark_K_max: 120
watermark_start_round: 5
early_stop_threshold: 0.95
delta_min: 0.001
delta_max: 0.1
trigger_size: 16
watermark_class: 0
n_trigger_queries: 50
krum_f: 2
"""


def test_load_repo_experiment_yaml() -> None:
    cfg = load_experiment_config(DEFAULT_CONFIG_PATH)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.n_clients == 10
    assert cfg.rounds == 50
    assert cfg.n_seeds_headline == 5
    assert cfg.n_seeds_sweep == 3
    assert cfg.n_clients > 2 * cfg.krum_f + 2
    assert 0.0 < cfg.delta_min < cfg.delta_max < 0.2
    assert 1 <= cfg.watermark_start_round < cfg.rounds


def test_load_minimal_yaml_applies_defaults() -> None:
    cfg = load_experiment_config_from_str(_MINIMAL_VALID_YAML)
    assert cfg.n_seeds_headline == 5
    assert cfg.n_seeds_sweep == 3
    assert cfg.trigger_size == 16


@pytest.mark.parametrize(
    ("n_clients", "krum_f", "should_pass"),
    [
        (10, 2, True),   # 10 > 6
        (7, 2, True),    # 7 > 6 (tightest valid Krum bound)
        (6, 2, False),   # 6 == 2*2+2 -> invalid (strict > required)
        (10, 4, False),  # 10 == 2*4+2 -> invalid
        (8, 3, False),   # 8 == 2*3+2 -> invalid
    ],
)
def test_krum_condition_exact_bound(n_clients: int, krum_f: int, should_pass: bool) -> None:
    text = _MINIMAL_VALID_YAML.replace("n_clients: 10", f"n_clients: {n_clients}").replace(
        "krum_f: 2", f"krum_f: {krum_f}"
    )
    if should_pass:
        cfg = load_experiment_config_from_str(text)
        assert cfg.n_clients == n_clients and cfg.krum_f == krum_f
    else:
        with pytest.raises(ValueError, match=r"n_clients > 2 \* krum_f \+ 2"):
            load_experiment_config_from_str(text)


@pytest.mark.parametrize("bad_delta_max", [0.2, 0.25, 0.001, 0.0005])
def test_delta_max_validation(bad_delta_max: float) -> None:
    text = _MINIMAL_VALID_YAML.replace("delta_max: 0.1", f"delta_max: {bad_delta_max}")
    with pytest.raises(ValueError, match="delta_max < 0.2"):
        load_experiment_config_from_str(text)


@pytest.mark.parametrize("bad_start", [0, 50, 60])
def test_watermark_start_round_must_be_less_than_rounds(bad_start: int) -> None:
    text = _MINIMAL_VALID_YAML.replace(
        "watermark_start_round: 5", f"watermark_start_round: {bad_start}"
    )
    with pytest.raises(ValueError, match="watermark_start_round < rounds"):
        load_experiment_config_from_str(text)


def test_strictyaml_blocks_python_tags_and_bad_types() -> None:
    malicious = _MINIMAL_VALID_YAML.replace(
        "n_clients: 10", 'n_clients: !!python/object/apply:os.system ["echo pwned"]'
    )
    with pytest.raises(YAMLError):
        load_experiment_config_from_str(malicious)

    wrong_type = _MINIMAL_VALID_YAML.replace("n_clients: 10", "n_clients: ten")
    with pytest.raises(YAMLError):
        load_experiment_config_from_str(wrong_type)

    unknown_key = _MINIMAL_VALID_YAML + "\nunexpected_extra_key: 123\n"
    with pytest.raises(YAMLError):
        load_experiment_config_from_str(unknown_key)


def test_no_pyyaml_imported_in_production_modules() -> None:
    """Security audit guard: production modules must use strictyaml, never PyYAML."""
    repo_root = Path(__file__).resolve().parents[2]
    prod_dirs = ["server", "client", "model", "config", "watermark", "forensics"]
    for d in prod_dirs:
        for py_file in (repo_root / d).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name != "yaml", f"PyYAML imported in {py_file}"
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "yaml", f"PyYAML imported in {py_file}"


def test_load_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_experiment_config(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_clients": 0},
        {"krum_f": -1},
        {"rounds": 0},
        {"local_epochs": 0},
        {"lr": 0.0},
        {"min_lr": -0.1},
        {"warmup_rounds": -1},
        {"momentum": 1.0},
        {"server_momentum": 1.0},
        {"weight_decay": -0.01},
        {"batch_size": 0},
        {"alpha_dirichlet": 0.0},
        {"num_gpus_per_client": -0.5},
        {"watermark_lr": 0.0},
        {"watermark_K_max": 0},
        {"watermark_momentum": 1.0},
        {"early_stop_threshold": 0.0},
        {"clean_interleave_every": -1},
        {"clean_lr_scale": 0.0},
        {"clean_ref_batch_size": 0},
        {"trigger_size": 0},
        {"trigger_blend_alpha": 1.5},
        {"watermark_class": 10},
        {"n_trigger_queries": 0},
        {"n_seeds_headline": 0},
        {"n_seeds_sweep": 0},
    ],
)
def test_experiment_config_rejects_out_of_range_fields(overrides: dict[str, object]) -> None:
    base = load_experiment_config_from_str(_MINIMAL_VALID_YAML)
    kwargs = {**base.__dict__, **overrides}
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)
