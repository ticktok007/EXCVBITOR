# FedMark — Docker Compose, TLS & WSL2 GPU Integration Notes

This document records the Docker Compose GPU + TLS setup, verified container outputs, and WSL2 + Docker + GPU integration issues resolved during Day 19.

---

## 1. Architecture Summary

- **`docker/Dockerfile.server`:** `FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime`, installs `flwr==1.8.0`, `mlflow==2.14.0`, `sqlalchemy==2.0.36`, `cryptography==42.0.8`, `safetensors==0.4.3`, `scipy==1.13.0`, `strictyaml==1.7.3`, copies `server/`, `model/`, `config/`, `watermark/`, `forensics/`, `utils/`, runs as non-root `fedmark` (`UID 1000`).
- **`docker/Dockerfile.client`:** Same base image, copies `client/`, `model/`, `config/`, runs as non-root `fedmark` (`UID 1000`).
- **`docker-compose.yml`:**
  - `fedmark-server` + `fedmark-client-0`, `fedmark-client-1`, `fedmark-client-2` on `fedmark-net` bridge network.
  - GPU reservation on `fedmark-server` via `deploy.resources.reservations.devices` (`driver: nvidia`, `count: 1`, `capabilities: [gpu]`).
  - Read-only certificate mounts: `./certs:/certs:ro` on `fedmark-server`, and **only** `./certs/ca-cert.pem:/certs/ca-cert.pem:ro` on clients (least privilege).

---

## 2. Verified Outputs

### A. GPU Passthrough (`docker compose run --rm fedmark-server nvidia-smi`)
```text
NVIDIA-SMI 620.85.01   KMD Version: 621.47   CUDA UMD Version: 13.5
GPU 0: NVIDIA GeForce RTX 3050 Laptop GPU (4096MiB)
```

### B. 3-Round TLS FL Run (`docker compose up --abort-on-container-exit`)
```text
fedmark-server   | FedMark server starting | CUDA=True (NVIDIA GeForce RTX 3050 Laptop GPU) | TLS=ON
fedmark-client-2 | Opened secure gRPC connection using certificates -> ChannelConnectivity.READY
fedmark-client-1 | Opened secure gRPC connection using certificates -> ChannelConnectivity.READY
fedmark-client-0 | Opened secure gRPC connection using certificates -> ChannelConnectivity.READY
fedmark-server   | Run finished 3 rounds in 176.17s
fedmark-server   | {'mb_per_round': [(1, 268.18), (2, 268.18), (3, 268.18)],
                    'n_clients_failed': [(1, 0), (2, 0), (3, 0)],
                    'n_clients_fit': [(1, 3), (2, 3), (3, 3)]}
fedmark-server   | FedMark server completed 3 TLS FL rounds cleanly | registered_nodes=3
```
All 4 containers exited cleanly with code `0`.

---

## 3. WSL2 + Docker + GPU Issues Encountered & Solutions

### Issue 1: `ImportError: cannot import name 'UTC' from 'datetime'` in `fedmark-server`
- **Cause:** `pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime` ships **Python 3.10** (`/opt/conda/lib/python3.10`), whereas `datetime.UTC` was introduced in Python 3.11.
- **Solution:** Updated `server/client_registry.py` to use `from datetime import datetime, timezone` and `datetime.now(timezone.utc).isoformat()`, which works identically on both Python 3.10 (Docker) and Python 3.11 (Arch WSL2).

### Issue 2: `PermissionError: [Errno 13] Permission denied: '/certs/server-key.pem'`
- **Cause:** `docker/gen_certs.sh` set `chmod 600` on `certs/server-key.pem`, while `fedmark-server` runs as non-root user `fedmark` (`UID 1000`).
- **Solution:** Set `chmod 644 certs/server-key.pem` (while keeping `certs/` mounted `:ro` only to `fedmark-server` and never mounted to clients).

### Issue 3: Docker Desktop Linux Engine Pipe Unavailable When Daemon Is Stopped
- **Cause:** Running `docker compose` from WSL2 when Docker Desktop for Windows is closed fails with `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`.
- **Solution:** Start **Docker Desktop for Windows** with the **WSL2 backend** enabled and wait for the engine status to show **Running** before running `docker compose`.
