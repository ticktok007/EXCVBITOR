"""Localhost-only MLflow basic-auth setup, experiment bootstrap, and secret-leakage guards.

Security invariants:
1. Local MLflow tracking MUST bind to ``127.0.0.1`` / ``localhost`` (never ``0.0.0.0``).
2. ``MLFLOW_TRACKING_USERNAME`` and ``MLFLOW_TRACKING_PASSWORD`` are loaded from ``.env``
   and enforced by MLflow's ``basic-auth`` app via ``.mlflow_auth.ini`` (replacing MLflow's
   insecure built-in ``admin:password`` default).
3. Trigger images, secrets, and cryptographic key material MUST NEVER be logged to MLflow.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import secrets
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
REQUIRED_EXPERIMENTS: tuple[str, ...] = (
    "baseline",
    "watermark",
    "fingerprint",
    "robustness",
)

FORBIDDEN_MLFLOW_SUBSTRINGS: tuple[str, ...] = (
    "secret",
    "password",
    "passwd",
    "private_key",
    "master_key",
    "seed_bytes",
    "hkdf",
    "trigger_img",
    "trigger_image",
    "trigger_pixel",
    "trigger_pattern",
    "trigger_tensor",
)
FORBIDDEN_ARTIFACT_SUFFIXES: tuple[str, ...] = (
    ".env",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".ini",
)
_HEX_SECRET_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PLACEHOLDER_PASSWORDS = {"", "password", "<set strong password>", "changeme"}


def load_dotenv_into_environ(
    env_path: Path = Path(".env"),
    *,
    override: bool = False,
) -> dict[str, str]:
    """Load ``KEY=VALUE`` entries from ``env_path`` into ``os.environ`` without logging values."""
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        loaded[key] = val
        if override or key not in os.environ:
            os.environ[key] = val
    return loaded


def validate_localhost_tracking_uri(uri: str) -> str:
    """Validate that an HTTP(S) MLflow tracking URI targets loopback only.

    Rejects ``0.0.0.0`` and non-loopback network hosts to prevent accidental LAN exposure.
    """
    cleaned = uri.strip()
    if not cleaned:
        raise ValueError("MLflow tracking URI must not be empty.")

    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme in ("http", "https"):
        host = (parsed.hostname or "").lower()
        if host == "0.0.0.0":
            raise ValueError(
                "Refusing MLflow host '0.0.0.0' (exposes server to network). "
                "Use 'http://127.0.0.1:5000' for local dev."
            )
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(
                f"Refusing non-loopback MLflow host '{host}'. "
                "Local dev must bind strictly to 127.0.0.1."
            )
        return cleaned

    if parsed.scheme in ("file", "sqlite") or "://" not in cleaned:
        return cleaned

    raise ValueError(f"Unsupported MLflow tracking URI scheme: '{parsed.scheme}'.")


def assert_safe_mlflow_payload(payload: Mapping[str, Any]) -> None:
    """Reject params/tags containing secret, key-material, or trigger-image fields."""
    for raw_key, raw_val in payload.items():
        key_lower = str(raw_key).lower()
        for bad in FORBIDDEN_MLFLOW_SUBSTRINGS:
            if bad in key_lower:
                raise ValueError(
                    f"Security violation: refusing to log sensitive key '{raw_key}' to MLflow."
                )
        if isinstance(raw_val, (bytes, bytearray)):
            raise TypeError(
                f"Security violation: refusing to log raw bytes for key '{raw_key}' to MLflow."
            )
        val_str = str(raw_val).strip()
        if _HEX_SECRET_RE.fullmatch(val_str):
            raise ValueError(
                f"Security violation: value for '{raw_key}' matches 256-bit hex key material."
            )


def assert_safe_artifact_path(artifact_path: str | Path) -> None:
    """Reject artifact paths that could leak trigger images, secrets, or key files."""
    p = Path(artifact_path)
    name_lower = p.name.lower()
    full_lower = p.as_posix().lower()

    if name_lower == ".env" or name_lower.endswith(FORBIDDEN_ARTIFACT_SUFFIXES):
        raise ValueError(
            f"Security violation: refusing to log secret/key file '{p.name}' to MLflow."
        )
    for bad in ("trigger", "secret", "master_key", "private_key"):
        if bad in full_lower:
            raise ValueError(
                f"Security violation: refusing to log restricted artifact '{p.name}' to MLflow."
            )


def _default_auth_db_path() -> Path:
    if os.name == "posix":
        base = Path.home() / ".local" / "share" / "fedmark"
        base.mkdir(parents=True, exist_ok=True)
        return base / "mlflow_basic_auth.db"
    base = Path("mlruns")
    base.mkdir(parents=True, exist_ok=True)
    return (base / "basic_auth.db").resolve()


def provision_local_mlflow_auth(
    env_path: Path = Path(".env"),
    auth_ini_path: Path = Path(".mlflow_auth.ini"),
    auth_db_path: Path | None = None,
) -> Path:
    """Ensure ``.env`` has strong MLflow basic-auth credentials and write ``.mlflow_auth.ini``."""
    existing_lines = (
        env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    )
    kv: dict[str, str] = {}
    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k, v = stripped.split("=", 1)
            kv[k.strip()] = v.strip()

    tracking_uri = kv.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI).strip()
    validate_localhost_tracking_uri(tracking_uri)

    username = kv.get("MLFLOW_TRACKING_USERNAME", "").strip()
    if not username or username.startswith("<"):
        username = "fedmark_admin"

    password = kv.get("MLFLOW_TRACKING_PASSWORD", "").strip()
    if password in _PLACEHOLDER_PASSWORDS or password.startswith("<"):
        password = secrets.token_hex(16)

    resolved_ini_str = auth_ini_path.as_posix()
    updates = {
        "MLFLOW_TRACKING_URI": tracking_uri,
        "MLFLOW_TRACKING_USERNAME": username,
        "MLFLOW_TRACKING_PASSWORD": password,
        "MLFLOW_AUTH_CONFIG_PATH": resolved_ini_str,
    }

    seen: set[str] = set()
    new_lines: list[str] = []
    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k, _ = stripped.split("=", 1)
            k_clean = k.strip()
            if k_clean in updates:
                new_lines.append(f"{k_clean}={updates[k_clean]}")
                seen.add(k_clean)
                continue
        new_lines.append(raw_line)

    for k_clean, val in updates.items():
        if k_clean not in seen:
            new_lines.append(f"{k_clean}={val}")

    env_path.write_text("\n".join(line.rstrip("\r") for line in new_lines) + "\n", encoding="utf-8", newline="\n")
    if os.name == "posix":
        env_path.chmod(0o600)

    db_file = (auth_db_path or _default_auth_db_path()).resolve()
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_posix = db_file.as_posix()
    sqlite_uri = f"sqlite:///{db_posix}" if not db_posix.startswith("/") else f"sqlite:////{db_posix.lstrip('/')}"

    ini_contents = (
        "[mlflow]\n"
        "default_permission = READ\n"
        f"database_uri = {sqlite_uri}\n"
        f"admin_username = {username}\n"
        f"admin_password = {password}\n"
        "authorization_function = mlflow.server.auth:authenticate_request_basic_auth\n"
    )
    auth_ini_path.write_text(ini_contents, encoding="utf-8", newline="\n")
    if os.name == "posix":
        auth_ini_path.chmod(0o600)

    # Sync credentials into current process environment as well.
    for k_clean, val in updates.items():
        os.environ[k_clean] = val

    # If the auth SQLite DB already existed with an older password, sync admin password in DB.
    if db_file.exists():
        _sync_existing_auth_db_admin(sqlite_uri, username, password)

    return auth_ini_path


def _sync_existing_auth_db_admin(sqlite_uri: str, username: str, password: str) -> None:
    """Ensure existing SQLAlchemy basic-auth store matches ``.env`` admin credentials."""
    from mlflow.server.auth.sqlalchemy_store import SqlAlchemyStore

    store = SqlAlchemyStore()
    store.init_db(sqlite_uri)
    if store.has_user(username):
        store.update_user(username, password=password, is_admin=True)
    else:
        store.create_user(username, password, is_admin=True)


def configure_mlflow(
    *,
    tracking_uri: str | None = None,
    experiment_name: str = "baseline",
    env_path: Path = Path(".env"),
) -> str:
    """Load ``.env`` credentials, validate localhost URI, and set MLflow URI & experiment."""
    load_dotenv_into_environ(env_path)
    resolved_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    validate_localhost_tracking_uri(resolved_uri)

    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)
    return resolved_uri


def ensure_mlflow_experiments(
    tracking_uri: str | None = None,
    experiments: Sequence[str] = REQUIRED_EXPERIMENTS,
    env_path: Path = Path(".env"),
) -> dict[str, str]:
    """Idempotently create required FedMark MLflow experiments and return ``{name: id}``."""
    load_dotenv_into_environ(env_path)
    resolved_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    validate_localhost_tracking_uri(resolved_uri)

    client = MlflowClient(tracking_uri=resolved_uri)
    exp_ids: dict[str, str] = {}
    for name in experiments:
        existing = client.get_experiment_by_name(name)
        if existing is None:
            exp_id = client.create_experiment(name)
            exp_ids[name] = exp_id
        else:
            if existing.lifecycle_stage == "deleted":
                client.restore_experiment(existing.experiment_id)
            exp_ids[name] = existing.experiment_id
    return exp_ids


def verify_basic_auth_endpoint(
    tracking_uri: str = DEFAULT_TRACKING_URI,
    env_path: Path = Path(".env"),
) -> dict[str, Any]:
    """Verify unauthenticated request returns 401 and basic-auth request returns 200 JSON."""
    load_dotenv_into_environ(env_path)
    validate_localhost_tracking_uri(tracking_uri)

    username = os.environ.get("MLFLOW_TRACKING_USERNAME", "")
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD", "")
    if not username or not password:
        raise RuntimeError(
            "MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD must be set in .env."
        )

    # Note: MLflow 2.x replaced MLflow 1.x's /experiments/list with /experiments/search.
    url = f"{tracking_uri.rstrip('/')}/api/2.0/mlflow/experiments/search?max_results=100"

    # 1. Unauthenticated request MUST fail with 401.
    unauth_status = 200
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            unauth_status = resp.status
    except urllib.error.HTTPError as exc:
        unauth_status = exc.code

    if unauth_status != 401:
        raise RuntimeError(
            f"Expected HTTP 401 for unauthenticated MLflow request, got {unauth_status}."
        )

    # 2. Default MLflow basic-auth credentials (admin:password) MUST also fail with 401.
    default_token = base64.b64encode(b"admin:password").decode("ascii")
    default_req = urllib.request.Request(url, headers={"Authorization": f"Basic {default_token}"})
    default_status = 200
    try:
        with urllib.request.urlopen(default_req, timeout=10) as resp:
            default_status = resp.status
    except urllib.error.HTTPError as exc:
        default_status = exc.code

    if default_status != 401:
        raise RuntimeError(
            f"Security failure: default admin:password returned HTTP {default_status} instead of 401."
        )

    # 3. Authenticated request MUST return HTTP 200 valid JSON with all required experiments.
    token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    req = urllib.request.Request(url, headers={"Authorization": f"Basic {token}"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Expected HTTP 200 with valid basic-auth, got {resp.status}.")
        payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))

    names = {exp["name"] for exp in payload.get("experiments", [])}
    missing = set(REQUIRED_EXPERIMENTS) - names
    if missing:
        raise RuntimeError(f"Missing required MLflow experiments: {sorted(missing)}")
    return payload


def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Provision and verify local MLflow basic-auth.")
    parser.add_argument("--provision", action="store_true", help="Provision .env and .mlflow_auth.ini.")
    parser.add_argument("--init-experiments", action="store_true", help="Create the 4 FedMark experiments.")
    parser.add_argument("--verify-http", action="store_true", help="Verify 401 unauth + 200 auth JSON.")
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()

    if args.provision:
        ini_path = provision_local_mlflow_auth()
        logger.info("Provisioned MLflow basic-auth config at %s (secrets stored in .env).", ini_path)

    if args.init_experiments:
        created = ensure_mlflow_experiments(tracking_uri=args.tracking_uri)
        logger.info("Ensured MLflow experiments: %s", created)

    if args.verify_http:
        uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
        data = verify_basic_auth_endpoint(tracking_uri=uri)
        exp_names = sorted(e["name"] for e in data.get("experiments", []))
        logger.info("Verified basic-auth (401 unauth / 200 auth). Experiments: %s", exp_names)


if __name__ == "__main__":
    _main()
