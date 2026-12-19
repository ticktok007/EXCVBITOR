"""Container entrypoint for a TLS-enabled FedMark Flower client."""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import flwr as fl
import grpc
import torch
from torch.utils.data import TensorDataset

from client.client import FedMarkClient, seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fedmark.client")


def _build_smoke_dataset(cid: int, n_samples: int = 32) -> TensorDataset:
    """Create a deterministic CIFAR-shaped (3x32x32) synthetic dataset for container smoke tests."""
    gen = torch.Generator().manual_seed(1000 + cid)
    images = torch.randn(n_samples, 3, 32, 32, generator=gen)
    labels = torch.randint(0, 10, (n_samples,), generator=gen, dtype=torch.long)
    return TensorDataset(images, labels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start TLS-enabled FedMark FL client.")
    parser.add_argument("--cid", type=int, default=int(os.environ.get("FEDMARK_CLIENT_ID", "0")))
    parser.add_argument("--server", type=str, default=os.environ.get("FEDMARK_SERVER_ADDR", "fedmark-server:8080"))
    parser.add_argument("--root-cert", type=Path, default=Path(os.environ.get("FEDMARK_CA_CERT", "/certs/ca-cert.pem")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("FEDMARK_BATCH_SIZE", "16")))
    parser.add_argument("--max-connect-retries", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(42 + args.cid)

    if not args.root_cert.exists():
        raise FileNotFoundError(f"Root CA certificate not found: {args.root_cert}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("FedMark client %d starting on device=%s -> server=%s (TLS)", args.cid, device, args.server)

    trainset = _build_smoke_dataset(args.cid, n_samples=32)
    client = FedMarkClient(
        cid=args.cid,
        trainset=trainset,
        valset=None,
        device=device,
        batch_size=args.batch_size,
        num_workers=0,
        seed=42 + args.cid,
        use_amp=True,
    )
    root_bytes = args.root_cert.read_bytes()

    for attempt in range(1, args.max_connect_retries + 1):
        try:
            fl.client.start_client(
                server_address=args.server,
                client=client.to_client(),
                root_certificates=root_bytes,
                insecure=False,
            )
            logger.info("FedMark client %d finished TLS FL session cleanly.", args.cid)
            return
        except grpc.RpcError as exc:
            if attempt == args.max_connect_retries:
                raise
            logger.info(
                "Client %d waiting for TLS server (%s) [attempt %d/%d]: %s",
                args.cid,
                args.server,
                attempt,
                args.max_connect_retries,
                exc.code(),
            )
            time.sleep(2.0)


if __name__ == "__main__":
    main()
