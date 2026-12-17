"""Cryptographic secret loading and deterministic HKDF seed derivation."""

from __future__ import annotations

import os

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MASTER_SECRET_ENV_VAR = "FEDMARK_MASTER_SECRET"
MASTER_SECRET_BYTES = 32
MASTER_SECRET_HEX_LEN = MASTER_SECRET_BYTES * 2
CLIENT_SEED_SALT = b"fedmark-fp"
CLIENT_SEED_BYTES = 32


def generate_master_secret() -> str:
    """Generate a cryptographically random 256-bit (32-byte) hex master secret.

    Call once during initial setup to populate ``.env``. ``os.urandom`` is
    intentionally restricted to this function.
    """
    return os.urandom(MASTER_SECRET_BYTES).hex()


def load_master_secret() -> bytes:
    """Load and validate the 256-bit master secret from ``FEDMARK_MASTER_SECRET``.

    Raises:
        RuntimeError: If the environment variable is unset or empty.
        ValueError: If the value is not a valid 64-character hexadecimal string.
    """
    raw = os.environ.get(MASTER_SECRET_ENV_VAR, "").strip()
    if not raw:
        raise RuntimeError(
            f"Environment variable '{MASTER_SECRET_ENV_VAR}' is not set. "
            "Generate a 32-byte hex secret with generate_master_secret() and "
            "export it (or place it in your gitignored .env file)."
        )

    if len(raw) != MASTER_SECRET_HEX_LEN:
        raise ValueError(
            f"'{MASTER_SECRET_ENV_VAR}' must be a {MASTER_SECRET_HEX_LEN}-character "
            f"hex string ({MASTER_SECRET_BYTES} bytes), got length {len(raw)}."
        )

    try:
        secret_bytes = bytes.fromhex(raw)
    except ValueError as exc:
        raise ValueError(
            f"'{MASTER_SECRET_ENV_VAR}' must contain only valid hexadecimal characters."
        ) from exc

    if len(secret_bytes) != MASTER_SECRET_BYTES:
        raise ValueError(
            f"Decoded '{MASTER_SECRET_ENV_VAR}' must be {MASTER_SECRET_BYTES} bytes, "
            f"got {len(secret_bytes)}."
        )

    return secret_bytes


def derive_client_seed(
    master_bytes: bytes,
    client_id: int,
    fl_round: int,
) -> bytes:
    """Deterministically derive a 32-byte per-client, per-round seed via HKDF-SHA256.

    Args:
        master_bytes: 32-byte master secret from :func:`load_master_secret`.
        client_id: Non-negative integer client fingerprint index.
        fl_round: Non-negative integer federated learning round number.

    Returns:
        Deterministic 32-byte seed suitable for seeding a PRG to regenerate
        client fingerprints at forensic verification time.
    """
    if len(master_bytes) != MASTER_SECRET_BYTES:
        raise ValueError(
            f"master_bytes must be {MASTER_SECRET_BYTES} bytes, got {len(master_bytes)}."
        )
    if client_id < 0:
        raise ValueError(f"client_id must be non-negative, got {client_id}.")
    if fl_round < 0:
        raise ValueError(f"fl_round must be non-negative, got {fl_round}.")

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=CLIENT_SEED_BYTES,
        salt=CLIENT_SEED_SALT,
        info=f"client-{client_id}-round-{fl_round}".encode(),
    )
    return hkdf.derive(master_bytes)
