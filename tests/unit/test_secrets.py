"""Unit tests for config.secrets."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chisquare

from config.secrets import (
    CLIENT_SEED_BYTES,
    MASTER_SECRET_BYTES,
    MASTER_SECRET_ENV_VAR,
    MASTER_SECRET_HEX_LEN,
    derive_client_seed,
    generate_master_secret,
    load_master_secret,
)


def test_generate_master_secret_format_and_uniqueness() -> None:
    s1 = generate_master_secret()
    s2 = generate_master_secret()

    assert len(s1) == MASTER_SECRET_HEX_LEN
    assert len(bytes.fromhex(s1)) == MASTER_SECRET_BYTES
    assert s1 != s2


def test_load_master_secret_missing_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(MASTER_SECRET_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=MASTER_SECRET_ENV_VAR):
        load_master_secret()


def test_load_master_secret_empty_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MASTER_SECRET_ENV_VAR, "   ")
    with pytest.raises(RuntimeError, match=MASTER_SECRET_ENV_VAR):
        load_master_secret()


@pytest.mark.parametrize(
    "bad_value",
    [
        "abcd",  # too short
        "0" * 63,  # wrong length
        "0" * 65,  # too long
        "g" * 64,  # non-hex characters
    ],
)
def test_load_master_secret_invalid_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
    bad_value: str,
) -> None:
    monkeypatch.setenv(MASTER_SECRET_ENV_VAR, bad_value)
    with pytest.raises(ValueError):
        load_master_secret()


def test_load_master_secret_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    hex_secret = generate_master_secret()
    monkeypatch.setenv(MASTER_SECRET_ENV_VAR, hex_secret)
    loaded = load_master_secret()

    assert isinstance(loaded, bytes)
    assert len(loaded) == MASTER_SECRET_BYTES
    assert loaded.hex() == hex_secret


def test_derive_client_seed_deterministic() -> None:
    master = bytes.fromhex("a1" * 32)
    s1 = derive_client_seed(master, client_id=4, fl_round=12)
    s2 = derive_client_seed(master, client_id=4, fl_round=12)

    assert len(s1) == CLIENT_SEED_BYTES
    assert s1 == s2


def test_derive_client_seed_distinct_across_clients_and_rounds() -> None:
    master = bytes.fromhex("b2" * 32)
    seeds_clients = {derive_client_seed(master, client_id=i, fl_round=1) for i in range(50)}
    seeds_rounds = {derive_client_seed(master, client_id=0, fl_round=r) for r in range(50)}

    assert len(seeds_clients) == 50
    assert len(seeds_rounds) == 50


def test_derive_client_seed_chi_square_uniformity() -> None:
    """Chi-square goodness-of-fit test on byte distribution of 100 derived seeds."""
    master = bytes.fromhex("0123456789abcdef" * 4)
    all_bytes = b"".join(
        derive_client_seed(master, client_id=i, fl_round=1) for i in range(100)
    )
    arr = np.frombuffer(all_bytes, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    _, p_value = chisquare(counts)

    # Under uniform byte distribution, p_value should not reject at alpha=0.01
    assert p_value > 0.01


def test_derive_client_seed_invalid_inputs() -> None:
    master = bytes.fromhex("c3" * 32)
    with pytest.raises(ValueError):
        derive_client_seed(b"too-short", client_id=0, fl_round=0)
    with pytest.raises(ValueError):
        derive_client_seed(master, client_id=-1, fl_round=0)
    with pytest.raises(ValueError):
        derive_client_seed(master, client_id=0, fl_round=-1)
