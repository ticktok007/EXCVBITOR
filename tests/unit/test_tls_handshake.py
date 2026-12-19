"""Live Flower 1.8.0 gRPC TLS handshake and certificate verification tests."""

from __future__ import annotations

import socket
import subprocess
import threading
import time
from pathlib import Path

import flwr as fl
import grpc
import numpy as np
import pytest
from flwr.common import NDArrays, Scalar

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_CERTS_SCRIPT = REPO_ROOT / "docker" / "gen_certs.sh"


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ensure_test_certs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Generate fresh EC P-256 certs into ``tmp_path`` using ``docker/gen_certs.sh``."""
    cert_dir = tmp_path / "certs"
    res = subprocess.run(
        ["bash", str(GEN_CERTS_SCRIPT), str(cert_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "server-cert.pem: OK" in res.stdout
    return (
        cert_dir / "ca-cert.pem",
        cert_dir / "server-cert.pem",
        cert_dir / "server-key.pem",
    )


class _TinyNumPyClient(fl.client.NumPyClient):
    """Minimal Flower client used to verify real gRPC TLS round-trip."""

    def __init__(self) -> None:
        self.weights: NDArrays = [np.ones((4,), dtype=np.float32)]

    def get_parameters(self, config: dict[str, Scalar]) -> NDArrays:
        return self.weights

    def fit(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        updated = [w + np.float32(1.0) for w in parameters]
        self.weights = updated
        return updated, 4, {"tls_ok": True}

    def evaluate(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[float, int, dict[str, Scalar]]:
        return 0.1, 4, {"accuracy": 1.0}


def test_gen_certs_creates_valid_ec_p256_chain_with_sans(tmp_path: Path) -> None:
    ca_cert, server_cert, server_key = _ensure_test_certs(tmp_path)
    assert ca_cert.exists() and server_cert.exists() and server_key.exists()

    verify = subprocess.run(
        ["openssl", "verify", "-CAfile", str(ca_cert), str(server_cert)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ": OK" in verify.stdout

    san_out = subprocess.run(
        ["openssl", "x509", "-in", str(server_cert), "-noout", "-ext", "subjectAltName"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "DNS:localhost" in san_out
    assert "DNS:superlink" in san_out
    assert "IP Address:127.0.0.1" in san_out


def test_flower_tls_client_connects_and_completes_round(tmp_path: Path) -> None:
    """Real gRPC TLS test: client with matching CA completes 1 FL round over TLS."""
    ca_cert, server_cert, server_key = _ensure_test_certs(tmp_path)
    port = _pick_free_port()
    server_addr = f"127.0.0.1:{port}"

    server_result: dict[str, object] = {}

    def _run_server() -> None:
        try:
            strategy = fl.server.strategy.FedAvg(
                fraction_fit=1.0,
                fraction_evaluate=0.0,
                min_fit_clients=1,
                min_available_clients=1,
            )
            history = fl.server.start_server(
                server_address=server_addr,
                config=fl.server.ServerConfig(num_rounds=1),
                strategy=strategy,
                certificates=(
                    ca_cert.read_bytes(),
                    server_cert.read_bytes(),
                    server_key.read_bytes(),
                ),
            )
            server_result["history"] = history
        except (grpc.RpcError, RuntimeError, OSError, ValueError) as exc:
            server_result["error"] = exc

    t = threading.Thread(target=_run_server, daemon=True)
    t.start()
    time.sleep(0.8)

    fl.client.start_client(
        server_address=f"localhost:{port}",
        client=_TinyNumPyClient().to_client(),
        root_certificates=ca_cert.read_bytes(),
        insecure=False,
    )

    t.join(timeout=15.0)
    assert not t.is_alive(), "TLS server thread did not terminate cleanly."
    assert "error" not in server_result, f"Server error: {server_result.get('error')}"
    assert "history" in server_result


def test_flower_tls_rejects_untrusted_ca(tmp_path: Path) -> None:
    """Negative TLS test: client presenting a mismatched rogue CA MUST fail handshake."""
    ca_cert, server_cert, server_key = _ensure_test_certs(tmp_path / "good")
    rogue_ca, _, _ = _ensure_test_certs(tmp_path / "rogue")

    port = _pick_free_port()
    server_addr = f"127.0.0.1:{port}"

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=1,
        min_available_clients=1,
    )

    server_thread = threading.Thread(
        target=fl.server.start_server,
        kwargs={
            "server_address": server_addr,
            "config": fl.server.ServerConfig(num_rounds=1),
            "strategy": strategy,
            "certificates": (
                ca_cert.read_bytes(),
                server_cert.read_bytes(),
                server_key.read_bytes(),
            ),
        },
        daemon=True,
    )
    server_thread.start()
    time.sleep(0.8)

    with pytest.raises(grpc.RpcError):
        fl.client.start_client(
            server_address=f"localhost:{port}",
            client=_TinyNumPyClient().to_client(),
            root_certificates=rogue_ca.read_bytes(),
            insecure=False,
        )

    # Complete the server cleanly with a legitimate client so the daemon thread exits promptly.
    fl.client.start_client(
        server_address=f"localhost:{port}",
        client=_TinyNumPyClient().to_client(),
        root_certificates=ca_cert.read_bytes(),
        insecure=False,
    )
    server_thread.join(timeout=15.0)
