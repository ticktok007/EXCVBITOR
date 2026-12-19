"""Unit tests for config.mlflow_setup (localhost enforcement, auth provisioning, secret guards)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from config.mlflow_setup import (
    REQUIRED_EXPERIMENTS,
    _sync_existing_auth_db_admin,
    assert_safe_artifact_path,
    assert_safe_mlflow_payload,
    configure_mlflow,
    ensure_mlflow_experiments,
    load_dotenv_into_environ,
    provision_local_mlflow_auth,
    validate_localhost_tracking_uri,
)


def test_validate_localhost_tracking_uri_accepts_loopback() -> None:
    assert validate_localhost_tracking_uri("http://127.0.0.1:5000") == "http://127.0.0.1:5000"
    assert validate_localhost_tracking_uri("http://localhost:5000") == "http://localhost:5000"


@pytest.mark.parametrize(
    "bad_uri",
    [
        "http://0.0.0.0:5000",
        "https://0.0.0.0:5000",
        "http://192.168.1.10:5000",
        "http://example.com:5000",
        "",
    ],
)
def test_validate_localhost_tracking_uri_rejects_network_exposure(bad_uri: str) -> None:
    with pytest.raises(ValueError):
        validate_localhost_tracking_uri(bad_uri)


def test_assert_safe_mlflow_payload_blocks_secrets_and_triggers() -> None:
    assert_safe_mlflow_payload({"n_clients": 10, "lr": 0.1, "partition": "iid"})

    with pytest.raises(ValueError, match="sensitive key"):
        assert_safe_mlflow_payload({"FEDMARK_MASTER_SECRET": "redacted"})

    with pytest.raises(ValueError, match="sensitive key"):
        assert_safe_mlflow_payload({"trigger_image_path": "img0.png"})

    with pytest.raises(TypeError, match="raw bytes"):
        assert_safe_mlflow_payload({"client_seed": b"\x00" * 32})

    with pytest.raises(ValueError, match="256-bit hex key material"):
        assert_safe_mlflow_payload({"run_note": "a" * 64})


@pytest.mark.parametrize(
    "bad_path",
    [
        ".env",
        "certs/server.key",
        "certs/ca.pem",
        "artifacts/trigger_sample_0.png",
        "secrets/master_key.json",
    ],
)
def test_assert_safe_artifact_path_blocks_sensitive_files(bad_path: str) -> None:
    with pytest.raises(ValueError):
        assert_safe_artifact_path(bad_path)

    # Safe diagnostic figure is permitted.
    assert_safe_artifact_path("docs/figures/accuracy_curve.png")


def test_provision_local_mlflow_auth_preserves_master_secret_and_replaces_default_password(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    ini_file = tmp_path / ".mlflow_auth.ini"
    db_file = tmp_path / "auth.db"
    master_hex = "ab" * 32
    env_file.write_text(
        f"FEDMARK_MASTER_SECRET={master_hex}\nMLFLOW_TRACKING_PASSWORD=<set strong password>\n",
        encoding="utf-8",
    )

    for key in (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_AUTH_CONFIG_PATH",
    ):
        monkeypatch.delenv(key, raising=False)

    provision_local_mlflow_auth(env_path=env_file, auth_ini_path=ini_file, auth_db_path=db_file)

    loaded = load_dotenv_into_environ(env_file, override=True)
    assert loaded["FEDMARK_MASTER_SECRET"] == master_hex
    assert loaded["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:5000"
    assert loaded["MLFLOW_TRACKING_USERNAME"] == "fedmark_admin"
    assert len(loaded["MLFLOW_TRACKING_PASSWORD"]) == 32
    assert loaded["MLFLOW_TRACKING_PASSWORD"] != "password"
    assert ini_file.exists()
    assert f"admin_username = {os.environ['MLFLOW_TRACKING_USERNAME']}" in ini_file.read_text(
        encoding="utf-8"
    )


def test_ensure_mlflow_experiments_creates_four_required_experiments(tmp_path: Path) -> None:
    local_store = (tmp_path / "mlruns_test").as_uri()
    exp_ids = ensure_mlflow_experiments(
        tracking_uri=local_store,
        env_path=tmp_path / "nonexistent.env",
    )
    assert set(exp_ids.keys()) == set(REQUIRED_EXPERIMENTS)
    # Second call is idempotent and returns identical IDs.
    exp_ids_again = ensure_mlflow_experiments(
        tracking_uri=local_store,
        env_path=tmp_path / "nonexistent.env",
    )
    assert exp_ids_again == exp_ids


def test_configure_mlflow_and_sync_existing_auth_db(tmp_path: Path) -> None:
    local_store = (tmp_path / "mlruns_cfg").as_uri()
    uri = configure_mlflow(
        tracking_uri=local_store,
        experiment_name="baseline",
        env_path=tmp_path / "nonexistent.env",
    )
    assert uri == local_store

    # Unsupported URI scheme raises ValueError.
    with pytest.raises(ValueError, match="Unsupported"):
        validate_localhost_tracking_uri("ftp://127.0.0.1:5000")

    # Syncing existing auth SQLite DB creates and then updates admin credentials cleanly.
    db_file = (tmp_path / "sync_auth.db").resolve()
    sqlite_uri = f"sqlite:///{db_file.as_posix()}" if not db_file.as_posix().startswith("/") else f"sqlite:////{db_file.as_posix().lstrip('/')}"
    _sync_existing_auth_db_admin(sqlite_uri, "fedmark_admin", "first_pw_123456")
    _sync_existing_auth_db_admin(sqlite_uri, "fedmark_admin", "second_pw_654321")
    assert db_file.exists()
