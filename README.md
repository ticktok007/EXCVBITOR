# EXCVBITOR — FedMark

[![FedMark CI](https://github.com/ticktok007/EXCVBITOR/actions/workflows/ci.yml/badge.svg)](https://github.com/ticktok007/EXCVBITOR/actions/workflows/ci.yml)

**FedMark** is a federated learning IP protection system (ownership watermarking + client traitor tracing) built with **Flower `1.8.0`**, **PyTorch `2.3.1`**, **MLflow `2.14.0`**, and a CIFAR-adapted **ResNet-18 with GroupNorm**.

> See [docs/phase1.md](docs/phase1.md) for the complete Phase 1 report (`v1.0-phase1`), baseline results (`86.59% ± 0.33%` IID, `85.03% ± 2.93%` α=0.5, `75.83% ± 17.03%` α=0.1), watermark spike findings, communication costs, and VRAM profile.

---

## Prerequisites

- **OS / Runtime:** Windows 10/11 with **WSL2** (Arch Linux or Ubuntu 22.04), or native Linux
- **GPU (optional for CI / required for full CIFAR-10 runs):** NVIDIA GPU driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) inside WSL2
- **Containers (optional for local Docker TLS test):** Docker Desktop with WSL2 backend
- **Python Environment:** Miniconda / Conda (`python=3.11`)
- **CLI Tools:** `git`, `openssl`, `curl`

---

## Quickstart (Clone → CI Green in < 2 Hours)

### 1. Clone the repository (inside WSL2 or Linux)
```bash
git clone https://github.com/ticktok007/EXCVBITOR.git
cd EXCVBITOR
```

### 2. Create the Conda environment and install pinned dependencies
```bash
conda create -n fedmark python=3.11 -y
conda activate fedmark

# GPU build (CUDA 12.1) — or use the CPU index URL for laptop/CI without a GPU
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Verify PyTorch + CUDA
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### 3. Configure secrets (`.env`) — NEVER commit `.env`
```bash
cp .env.example .env
# Generate a 256-bit (64-hex-char) master secret:
python -c "from config.secrets import generate_master_secret; print(generate_master_secret())"
```
Paste the printed 64-char hex string into `.env` as `FEDMARK_MASTER_SECRET=<your-64-hex-chars>`.

Verify `.env` is ignored by Git:
```bash
git check-ignore .env
# Expected output: .env
```

### 4. Generate local TLS certificates (optional, for Flower gRPC TLS & Docker tests)
```bash
bash docker/gen_certs.sh certs
openssl verify -CAfile certs/ca-cert.pem certs/server-cert.pem
# Expected output: certs/server-cert.pem: OK
```

### 5. Run the local CI gate (lint, typecheck, unit tests, coverage, smoke test)
```bash
export PYTHONPATH=.
ruff check config model client server watermark experiments tests utils
mypy --ignore-missing-imports config model client server watermark experiments tests utils
pytest tests/unit/ --cov=model --cov=client --cov=server --cov=config --cov-fail-under=80
python tests/smoke_test.py
```

---

## Running the Baseline Experiment

### 1. Provision & start local authenticated MLflow (`127.0.0.1:5000` only)
```bash
# Generates a strong basic-auth password in .env and writes gitignored .mlflow_auth.ini
PYTHONPATH=. python -m config.mlflow_setup --provision

# Terminal 1 — keep running while logging experiments (never bind to 0.0.0.0)
MLFLOW_AUTH_CONFIG_PATH=.mlflow_auth.ini \
  mlflow server --app-name basic-auth --host 127.0.0.1 --port 5000 --workers 2

# Terminal 2 — create the 4 experiments and verify auth (401 unauth / 200 auth)
PYTHONPATH=. python -m config.mlflow_setup --init-experiments --verify-http
```

### 2. Run the FedAvg baseline (loads defaults from `config/experiment.yaml`)
```bash
# Single-seed quick check (e.g. IID, seed 42)
PYTHONPATH=. python experiments/run_baseline.py --partition iid --seeds 42 --experiment baseline

# Full 5-seed IID baseline (mean ± 95% CI, df=4)
PYTHONPATH=. python experiments/run_baseline.py --partition iid --seeds 42 7 123 55 91 --experiment baseline

# Non-IID Dirichlet baseline (α=0.5 or α=0.1, 3 seeds)
PYTHONPATH=. python experiments/run_baseline.py --partition dirichlet --alpha 0.5 --seeds 42 7 123 --experiment baseline
```

### 3. Free GPU option (Kaggle Dual-T4)
For heavy multi-seed sweeps at `$0`, upload the notebooks in `notebooks/`:
- `notebooks/kaggle_day13_baseline_iid.ipynb` (5 IID seeds)
- `notebooks/kaggle_day14_baseline_noniid.ipynb` (`α=0.5` and `α=0.1` in parallel on `GPU T4 x2`)

Unzip the downloaded results into `checkpoints/` and import them into your local MLflow server:
```bash
PYTHONPATH=. python experiments/import_to_mlflow.py \
  --glob "checkpoints/baseline_*_E2_s*_progress.json" \
  --experiment baseline \
  --compute kaggle_t4
```

Generate Figure 1a:
```bash
PYTHONPATH=. python experiments/plot_figure1a.py
```

---

## Project Structure

- `config/` — `ExperimentConfig` (`strictyaml`), HKDF-SHA256 secret derivation, MLflow basic-auth setup & leakage guards
- `model/` — CIFAR-adapted `ResNet18CIFAR` (`GroupNorm`, zero buffers)
- `client/` — `FedMarkClient` (`fp16 + GradScaler` / CPU `bfloat16`), CIFAR-10 IID/Dirichlet splits, container entrypoint
- `server/` — `FedMarkFedAvg` (`nbytes` metering, zero `pickle`), JSON `ClientRegistry` + Ed25519 node auth, container entrypoint
- `watermark/` — HKDF 16-pixel trigger generator & server-side gradient-descent injector with clean interleaving
- `experiments/` — Baseline runner, Kaggle importer, Keras-style progress tracker, Figure 1a plotter, Days 9–11 spike scripts
- `docker/` — EC P-256 cert generator, server/client CUDA Dockerfiles, TLS Compose configuration
- `tests/` — 116 unit/integration tests (`84.15%` coverage) + CPU-only 3-round Flower `smoke_test.py`
- `docs/` — [phase1.md](docs/phase1.md), [spike_results.md](docs/spike_results.md), [flower_tls_api.md](docs/flower_tls_api.md), [tls_setup.md](docs/tls_setup.md), [node_auth_registry.md](docs/node_auth_registry.md), [docker_gpu_notes.md](docs/docker_gpu_notes.md)

## Security Note
Never commit `.env`, `.mlflow_auth.ini`, `certs/`, `*.key`, `registry.json`, `audit_log.jsonl`, or trigger images. All production packages forbid `pickle` and PyYAML (enforced automatically by AST tests in CI).
