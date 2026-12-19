"""Unit and live flwr==1.8.0 integration tests for server.client_registry."""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from pathlib import Path

import flwr as fl
import numpy as np
import pytest
from flwr.common import FitRes, NDArrays, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy

from server.client_registry import (
    ClientRegistry,
    generate_node_keypair,
    sign_node_message,
    verify_node_signature,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_CERTS_SCRIPT = REPO_ROOT / "docker" / "gen_certs.sh"


def test_ten_clients_get_unique_indices_and_reconnect_reuses_same_index(tmp_path: Path) -> None:
    """10 opaque Flower node_ids get unique indices 0..9; reconnecting reuses same index."""
    reg_path = tmp_path / "registry.json"
    registry = ClientRegistry(reg_path)

    # Non-integer opaque node IDs (matching Flower gRPC / EC auth formats).
    node_ids = [f"ipv4:127.0.0.1:{51000 + i}" for i in range(5)] + [
        generate_node_keypair()[2] for _ in range(5)
    ]

    assigned = [registry.get_or_assign(nid) for nid in node_ids]
    assert assigned == list(range(10))
    assert len(set(assigned)) == 10
    assert len(registry) == 10

    # Verify JSON persistence (strictly valid JSON, never pickle).
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    assert raw["next_index"] == 10
    assert len(raw["nodes"]) == 10

    # Re-connecting in-memory reuses exact indices.
    for nid, expected_idx in zip(node_ids, assigned, strict=True):
        assert registry.get_or_assign(nid) == expected_idx
        assert registry.get_node_id(expected_idx) == nid

    # Re-loading fresh ClientRegistry from registry.json preserves exact mapping.
    reloaded = ClientRegistry(reg_path)
    assert len(reloaded) == 10
    for nid, expected_idx in zip(node_ids, assigned, strict=True):
        assert reloaded.get_or_assign(nid) == expected_idx

    # A brand new 11th node gets index 10.
    assert reloaded.get_or_assign("node-extra-uuid-11") == 10


def test_registry_rejects_empty_node_id_and_pubkey_spoofing(tmp_path: Path) -> None:
    registry = ClientRegistry(tmp_path / "registry.json")
    with pytest.raises(ValueError, match="non-empty string"):
        registry.get_or_assign("   ")

    _, pub1, nid1 = generate_node_keypair()
    _, pub2, _ = generate_node_keypair()
    idx = registry.get_or_assign(nid1, public_key_pem=pub1.decode("utf-8"))
    assert idx == 0

    with pytest.raises(ValueError, match="Public key mismatch"):
        registry.get_or_assign(nid1, public_key_pem=pub2.decode("utf-8"))


def test_ed25519_node_keypair_sign_and_verify() -> None:
    priv, pub, node_id = generate_node_keypair()
    assert node_id.startswith("ed25519:")
    assert len(node_id) == len("ed25519:") + 32

    msg = b"round-1:sha256:deadbeef"
    sig = sign_node_message(priv, msg)
    assert verify_node_signature(pub, msg, sig) is True
    assert verify_node_signature(pub, b"tampered", sig) is False


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _EchoClient(fl.client.NumPyClient):
    def get_parameters(self, config: dict[str, Scalar]) -> NDArrays:
        return [np.ones((2,), dtype=np.float32)]

    def fit(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        return [w + np.float32(0.5) for w in parameters], 2, {}

    def evaluate(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[float, int, dict[str, Scalar]]:
        return 0.0, 2, {}


def test_live_flwr_1_8_0_observed_node_id_registered(tmp_path: Path) -> None:
    """Verify exact Flower 1.8.0 ClientProxy.cid format during a real TLS gRPC run."""
    cert_dir = tmp_path / "certs"
    subprocess.run(["bash", str(GEN_CERTS_SCRIPT), str(cert_dir)], check=True, capture_output=True)
    ca_bytes = (cert_dir / "ca-cert.pem").read_bytes()
    cert_bytes = (cert_dir / "server-cert.pem").read_bytes()
    key_bytes = (cert_dir / "server-key.pem").read_bytes()

    registry = ClientRegistry(tmp_path / "live_registry.json")
    observed_cids: list[str] = []

    class _RegistryCapturingFedAvg(fl.server.strategy.FedAvg):
        def aggregate_fit(
            self,
            server_round: int,
            results: list[tuple[ClientProxy, FitRes]],
            failures: list[tuple[ClientProxy, FitRes] | BaseException],
        ) -> tuple[Parameters | None, dict[str, Scalar]]:
            for proxy, _ in results:
                cid = str(proxy.cid)
                observed_cids.append(cid)
                fp_idx = registry.get_or_assign(cid)
                print(f"[flwr=={fl.__version__}] Observed live node_id={cid!r} -> fp_idx={fp_idx}")
            return super().aggregate_fit(server_round, results, failures)

    port = _pick_free_port()
    strategy = _RegistryCapturingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=1,
        min_available_clients=1,
    )

    server_thread = threading.Thread(
        target=fl.server.start_server,
        kwargs={
            "server_address": f"127.0.0.1:{port}",
            "config": fl.server.ServerConfig(num_rounds=1),
            "strategy": strategy,
            "certificates": (ca_bytes, cert_bytes, key_bytes),
        },
        daemon=True,
    )
    server_thread.start()
    time.sleep(0.8)

    fl.client.start_client(
        server_address=f"localhost:{port}",
        client=_EchoClient().to_client(),
        root_certificates=ca_bytes,
        insecure=False,
    )
    server_thread.join(timeout=15.0)

    assert len(observed_cids) == 1
    assert isinstance(observed_cids[0], str) and len(observed_cids[0]) > 0
    assert registry.get_fingerprint_index(observed_cids[0]) == 0
    assert registry.all_mappings() == {observed_cids[0]: 0}
    assert registry.get_public_key_pem(observed_cids[0]) is None


def test_container_entrypoints_helpers_and_registry_fedavg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from client.run_client import _build_smoke_dataset
    from client.run_client import parse_args as parse_client_args
    from server.run_server import RegistryFedAvg
    from server.run_server import parse_args as parse_server_args

    ds = _build_smoke_dataset(cid=0, n_samples=16)
    assert len(ds) == 16
    x0, y0 = ds[0]
    assert tuple(x0.shape) == (3, 32, 32)
    assert 0 <= int(y0) < 10

    monkeypatch.setattr("sys.argv", ["run_client.py", "--cid", "2", "--server", "localhost:8080"])
    c_args = parse_client_args()
    assert c_args.cid == 2 and c_args.server == "localhost:8080"

    monkeypatch.setattr("sys.argv", ["run_server.py", "--rounds", "3", "--min-clients", "3"])
    s_args = parse_server_args()
    assert s_args.rounds == 3 and s_args.min_clients == 3

    reg = ClientRegistry(tmp_path / "srv_reg.json")
    strat = RegistryFedAvg(registry=reg, log_to_mlflow=False)
    assert strat.registry is reg
