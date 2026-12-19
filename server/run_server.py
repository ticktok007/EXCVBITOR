"""Container entrypoint for the TLS-enabled FedMark Flower server."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import flwr as fl
import torch
from flwr.common import FitRes, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy

from server.client_registry import ClientRegistry
from server.strategy import FedMarkFedAvg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fedmark.server")


class RegistryFedAvg(FedMarkFedAvg):
    """FedMarkFedAvg that registers each Flower node_id in ClientRegistry."""

    def __init__(self, registry: ClientRegistry, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.registry = registry

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        for proxy, _ in results:
            fp_idx = self.registry.get_or_assign(str(proxy.cid))
            logger.info(
                "[Round %02d] Registered Flower node_id=%s -> fingerprint_index=%d",
                server_round,
                proxy.cid,
                fp_idx,
            )
        return super().aggregate_fit(server_round, results, failures)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start TLS-enabled FedMark FL server.")
    parser.add_argument("--address", type=str, default=os.environ.get("FEDMARK_SERVER_ADDR", "0.0.0.0:8080"))
    parser.add_argument("--rounds", type=int, default=int(os.environ.get("FEDMARK_ROUNDS", "3")))
    parser.add_argument("--min-clients", type=int, default=int(os.environ.get("FEDMARK_MIN_CLIENTS", "3")))
    parser.add_argument("--ca-cert", type=Path, default=Path(os.environ.get("FEDMARK_CA_CERT", "/certs/ca-cert.pem")))
    parser.add_argument("--server-cert", type=Path, default=Path(os.environ.get("FEDMARK_SERVER_CERT", "/certs/server-cert.pem")))
    parser.add_argument("--server-key", type=Path, default=Path(os.environ.get("FEDMARK_SERVER_KEY", "/certs/server-key.pem")))
    parser.add_argument("--registry-path", type=Path, default=Path(os.environ.get("FEDMARK_REGISTRY_PATH", "/tmp/registry.json")))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU-only"
    logger.info("FedMark server starting | CUDA=%s (%s) | TLS=ON", cuda_ok, gpu_name)

    for cert_file in (args.ca_cert, args.server_cert, args.server_key):
        if not cert_file.exists():
            raise FileNotFoundError(f"Required TLS file missing: {cert_file}")

    registry = ClientRegistry(args.registry_path)
    strategy = RegistryFedAvg(
        registry=registry,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=args.min_clients,
        min_available_clients=args.min_clients,
        on_fit_config_fn=lambda r: {"local_epochs": 1, "lr": 0.05, "seed": 42 + r},
        log_to_mlflow=False,
    )

    fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        certificates=(
            args.ca_cert.read_bytes(),
            args.server_cert.read_bytes(),
            args.server_key.read_bytes(),
        ),
    )
    logger.info(
        "FedMark server completed %d TLS FL rounds cleanly | registered_nodes=%d",
        args.rounds,
        len(registry),
    )


if __name__ == "__main__":
    main()
