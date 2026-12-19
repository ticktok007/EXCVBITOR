"""Persistent ClientRegistry mapping Flower node_id (str) -> fingerprint_index (int).

Also provides lightweight Ed25519 client key-pair helpers so FedMark clients have
a stable cryptographic node identity on pinned ``flwr==1.8.0`` (which does not yet
include Flower 1.10+'s built-in ``--enable-supernode-auth`` CLI flags) without using
X.509 mTLS client certificates.

Storage uses JSON exclusively (never ``pickle``) with atomic file replacement.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

DEFAULT_REGISTRY_PATH = Path("registry.json")


@dataclass(frozen=True)
class RegisteredNode:
    """Single entry persisted in ``registry.json``."""

    node_id: str
    fingerprint_index: int
    registered_at: str
    public_key_pem: str | None = None


def generate_node_keypair() -> tuple[bytes, bytes, str]:
    """Generate an Ed25519 key pair and derive a stable 32-hex-char ``node_id``.

    Returns:
        ``(private_pem, public_pem, node_id)`` where ``node_id`` is
        ``"ed25519:" + sha256(public_der)[:32]``.
    """
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    pub_der = pub.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    node_id = "ed25519:" + hashlib.sha256(pub_der).hexdigest()[:32]
    return priv_pem, pub_pem, node_id


def sign_node_message(private_pem: bytes, message: bytes) -> bytes:
    """Sign ``message`` with a client's Ed25519 private key."""
    key = serialization.load_pem_private_key(private_pem, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError("Expected an Ed25519 private key.")
    return key.sign(message)


def verify_node_signature(public_pem: bytes, message: bytes, signature: bytes) -> bool:
    """Verify an Ed25519 signature over ``message``."""
    key = serialization.load_pem_public_key(public_pem)
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError("Expected an Ed25519 public key.")
    try:
        key.verify(signature, message)
    except InvalidSignature:
        return False
    return True


class ClientRegistry:
    """Thread-safe JSON-backed mapping from Flower ``node_id`` (str) to ``fingerprint_index`` (int).

    - On first contact, assigns the next sequential integer index (``0, 1, 2, ...``)
      and atomically persists to ``registry_path`` (JSON).
    - On reconnection with an existing ``node_id``, returns the exact previously
      assigned ``fingerprint_index``.
    """

    def __init__(self, registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> None:
        self.registry_path = Path(registry_path)
        self._lock = threading.RLock()
        self._nodes: dict[str, RegisteredNode] = {}
        self._index_to_node: dict[int, str] = {}
        self._next_index: int = 0
        if self.registry_path.exists():
            self.load_registry()

    def load_registry(self) -> dict[str, int]:
        """Load node mappings from ``self.registry_path`` (JSON)."""
        with self._lock:
            if not self.registry_path.exists():
                self._nodes.clear()
                self._index_to_node.clear()
                self._next_index = 0
                return {}

            raw: dict[str, Any] = json.loads(self.registry_path.read_text(encoding="utf-8"))
            entries = raw.get("nodes", {})
            if not isinstance(entries, dict):
                raise TypeError("Invalid registry.json format: 'nodes' must be an object.")

            nodes: dict[str, RegisteredNode] = {}
            idx_map: dict[int, str] = {}
            max_idx = -1
            for node_id, meta in entries.items():
                if not isinstance(node_id, str) or not node_id.strip():
                    raise ValueError(f"Invalid node_id in registry: {node_id!r}")
                fp_idx = int(meta["fingerprint_index"])
                if fp_idx < 0:
                    raise ValueError(f"Negative fingerprint_index {fp_idx} for {node_id!r}")
                if fp_idx in idx_map:
                    raise ValueError(
                        f"Duplicate fingerprint_index {fp_idx} for {node_id!r} and {idx_map[fp_idx]!r}"
                    )
                rec = RegisteredNode(
                    node_id=node_id,
                    fingerprint_index=fp_idx,
                    registered_at=str(meta.get("registered_at", "")),
                    public_key_pem=meta.get("public_key_pem"),
                )
                nodes[node_id] = rec
                idx_map[fp_idx] = node_id
                max_idx = max(max_idx, fp_idx)

            self._nodes = nodes
            self._index_to_node = idx_map
            self._next_index = max(int(raw.get("next_index", 0)), max_idx + 1)
            return {nid: rec.fingerprint_index for nid, rec in self._nodes.items()}

    def save_registry(self) -> Path:
        """Atomically persist the current registry state to ``self.registry_path`` as JSON."""
        with self._lock:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "next_index": self._next_index,
                "nodes": {
                    nid: {
                        "fingerprint_index": rec.fingerprint_index,
                        "registered_at": rec.registered_at,
                        "public_key_pem": rec.public_key_pem,
                    }
                    for nid, rec in sorted(
                        self._nodes.items(),
                        key=lambda kv: kv[1].fingerprint_index,
                    )
                },
            }
            tmp_path = self.registry_path.with_suffix(self.registry_path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, self.registry_path)
            return self.registry_path

    def get_or_assign(
        self,
        node_id: str,
        *,
        public_key_pem: str | None = None,
    ) -> int:
        """Return existing ``fingerprint_index`` for ``node_id`` or assign and persist a new one."""
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError(f"node_id must be a non-empty string, got {node_id!r}.")
        cleaned = node_id.strip()

        with self._lock:
            existing = self._nodes.get(cleaned)
            if existing is not None:
                if (
                    public_key_pem is not None
                    and existing.public_key_pem is not None
                    and existing.public_key_pem != public_key_pem
                ):
                    raise ValueError(
                        f"Public key mismatch for registered node_id '{cleaned}'."
                    )
                return existing.fingerprint_index

            fp_idx = self._next_index
            self._next_index += 1
            rec = RegisteredNode(
                node_id=cleaned,
                fingerprint_index=fp_idx,
                registered_at=datetime.now(timezone.utc).isoformat(),  # noqa: UP017
                public_key_pem=public_key_pem,
            )
            self._nodes[cleaned] = rec
            self._index_to_node[fp_idx] = cleaned
            self.save_registry()
            return fp_idx

    def get_fingerprint_index(self, node_id: str) -> int | None:
        """Look up ``fingerprint_index`` without creating a new registration."""
        with self._lock:
            rec = self._nodes.get(node_id.strip())
            return rec.fingerprint_index if rec is not None else None

    def get_node_id(self, fingerprint_index: int) -> str | None:
        """Reverse-map a traced ``fingerprint_index`` back to its registered ``node_id``."""
        with self._lock:
            return self._index_to_node.get(fingerprint_index)

    def get_public_key_pem(self, node_id: str) -> str | None:
        """Return the registered Ed25519 public key PEM for ``node_id``, if any."""
        with self._lock:
            rec = self._nodes.get(node_id.strip())
            return rec.public_key_pem if rec is not None else None

    def all_mappings(self) -> dict[str, int]:
        """Return a snapshot copy of ``{node_id: fingerprint_index}``."""
        with self._lock:
            return {nid: rec.fingerprint_index for nid, rec in self._nodes.items()}

    def __len__(self) -> int:
        with self._lock:
            return len(self._nodes)
