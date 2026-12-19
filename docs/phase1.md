# FedMark — Phase 1 Technical Report (`v1.0-phase1`)

Phase 1 establishes the reproducible federated learning baseline, empirical watermark feasibility spike, transport security (TLS + Ed25519 identity registry), GPU container stack, and CPU-only CI pipeline for **FedMark** (Federated Model Watermarking & Traitor Tracing on CIFAR-10).

---

## 1. Model Architecture: CIFAR-Adapted ResNet-18 with GroupNorm

Implemented in [`model/resnet_cifar.py`](../model/resnet_cifar.py) (`ResNet18CIFAR`).

### 1.1 Why the Standard ImageNet Stem Fails on 32×32 Inputs
Standard `torchvision.models.resnet18` is designed for `224×224` ImageNet images: its `conv1` (`7×7`, stride `2`) followed immediately by `3×3` `maxpool` (stride `2`) downsamples spatial resolution by **4×** before the first residual block. Applied to `32×32` CIFAR-10 images, the feature maps collapse to `8×8` at the very start of the network (and `1×1` after `layer4`), discarding fine-grained edge/texture information and severely degrading test accuracy — typically costing **~5–10 percentage points** on CIFAR-10 compared to a CIFAR-adapted stem.

**FedMark modification:**
- Replace `conv1` with `nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)` initialized with Kaiming `fan_out` normal initialization (`nonlinearity="relu"`).
- Replace `maxpool` with `nn.Identity()`.
- Spatial resolution enters `layer1` at full `32×32`, preserving local pixel structure — critical both for clean classification accuracy and for detecting sparse `16`-pixel watermark triggers.

### 1.2 Why `GroupNorm` Replaces `BatchNorm2d`
Standard `BatchNorm2d` introduces two serious failure modes in watermarked/fingerprinted federated learning:
1. **Non-parameter running buffers:** `running_mean`, `running_var`, and `num_batches_tracked` (`int64`) live in `state_dict()` as buffers rather than trainable parameters. Perturbing them with Gaussian fingerprint noise or watermark gradients causes `NaN` activations, destroys calibration, or corrupts `int64` batch counters.
2. **Non-IID gradient skew:** Under skewed Dirichlet client splits ($\alpha = 0.5, 0.1$), local mini-batch statistics diverge sharply across clients, causing BatchNorm parameter drift when averaged by FedAvg.

**FedMark modification:** Every `BatchNorm2d` layer is replaced with `GroupNorm(num_groups=min(32, C), num_channels=C)`.
- **Zero buffers** (`len(list(model.buffers())) == 0`, verified in `tests/unit/test_model.py`).
- **Target layer masking:** `get_target_layer_names()` returns strictly `Conv2d` and `Linear` parameter names so watermark injection and fingerprint perturbations never modify normalization layers.
- **Parameter counts:** `11,173,962` total parameters (`11,164,362` Conv2d+Linear target params; `10,490,890` in `layer3` + `layer4` + `fc` used for client fingerprinting).

---

## 2. Baseline Federated Learning Results (Figure 1a)

All baseline runs use **10 clients**, **50 rounds**, **`E = 2` local epochs**, **`batch_size = 64`**, SGD (`momentum = 0.9`, `weight_decay = 5e-4`), **3-round linear LR warmup** (`0.015 → 0.06`) followed by **cosine decay** to `0.001`, trained on Kaggle Dual-T4 GPUs and logged to local authenticated MLflow (`http://127.0.0.1:5000`, experiment `baseline`).

To prevent accuracy inflation, the 10,000-image CIFAR-10 test set is stratified-split 50/50 into disjoint **`server_ref` (5,000)** and **`held_out_eval` (5,000)** subsets (`client/dataloader.py`). All accuracies below are measured strictly on `held_out_eval`.

| Partition Regime | Seeds ($n$) | Student-$t$ ($\text{df}$, $t_{0.975}$) | Per-Seed Round-50 Acc (%) | Mean ± 95% CI (%) | 95% CI Band (%) | Target / Expected | Status |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **IID** (`E=2`) | `5` | `df=4`, `t=2.7764` | `86.70, 86.26, 86.96, 86.60, 86.44` | **`86.59 ± 0.33`** | `[86.26, 86.92]` | `≥ 85%` | **PASS** |
| **Dirichlet `α = 0.5`** (`E=2`) | `3` | `df=2`, `t=4.3027` | `85.96, 85.42, 83.70` | **`85.03 ± 2.93`** | `[82.09, 87.96]` | `~80–83%` | **EXCEEDS** |
| **Dirichlet `α = 0.1`** (`E=2`) | `3` | `df=2`, `t=4.3027` | `80.36, 79.18, 67.94` | **`75.83 ± 17.03`** | `[58.80, 92.86]` | `~72–78%` | **ON TARGET** |

> *Note on initial `E=1` ablation:* An earlier 5-seed IID run with `E=1`, `batch_size=32`, and cold `lr=0.1` cosine decay (no warmup) plateaued at **`61.87% ± 4.56%`** due to only ~5 effective epochs and Round-1 `GroupNorm` weight-norm inflation. Adding Kaiming `fan_out` stem initialization, a 3-round linear warmup, and `E=2` raised IID accuracy by **`+24.72%`** to **`86.59% ± 0.33%`**.

![Figure 1a: FedAvg Baseline Convergence on CIFAR-10](figures/figure1a_baseline_convergence.png)

All 11 clean `E=2` `.safetensors` models are archived locally in `checkpoints/` for reuse as negative/clean controls in Phase 3 Beta-Binomial ownership verification.

---

## 3. Watermark Mechanism Spike Summary (Days 9–11)

Full round-by-round tables and diagnostics are documented in [`docs/spike_results.md`](spike_results.md).

| Spike Day | Gate / Metric | Target | Measured Result | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Day 9** | Mean 7×7 sliding-window SSIM (`16` HKDF pixels, `blend_alpha=0.35`, class-0 excluded) | `> 0.9800` | **`0.9866`** | **PASS** |
| **Day 9** | 10-round 5-client IID warm-up (`held_out_eval`) | `≥ 50.00%` | **`61.50%`** | **PASS** |
| **Day 10** | Gradient-descent sign invariant $\langle \Delta w_{\text{trig},1}, g_1 \rangle$ (`float64`) | `< 0.0` | **`< 0.0`** (enforced at runtime) | **PASS** |
| **Day 10** | Single-round $K=5$ pure-trigger accuracy (`lr_wm=0.02`) | `> 50.00%` | **`62.00%`** | **PASS** |
| **Day 11** | Round-20 trigger accuracy (5 IID clients, full 50k CIFAR-10) | `> 70.00%` | **`96.00%`** (early-stopped at `K=81`) | **PASS** |
| **Day 11** | Round-20 clean accuracy delta (`baseline - watermarked`) | `≤ 2.00%` | **`+1.02%`** (`50.86%` vs `49.84%`) | **PASS** |

**Key empirical findings locked for Phase 2 (`config/experiment.yaml`):**
- **Clean-model false-positive rate is `2%–6%`, not `10%`:** Because source class `0` (`airplane`) is excluded from the trigger set, clean models still recognize underlying carrier semantics (`truck`, `ship`, etc.). Phase 3 uses a Beta-Binomial null fit over clean models instead of a naive $p_0 = 0.10$ binomial test.
- **Class-0 logit-prior collapse resolved:** Unweighted trigger/clean interleaving shifts `fc` bias toward class 0. Using GPU-resident shared-momentum SGD (`watermark_lr=0.0020`, `watermark_momentum=0.9`, `watermark_K_max=120`) with `clean_interleave_every=3`, `clean_lr_scale=8.0`, and `clean_ref_batch_size=256` cancels transient `fc` bias shifts and embeds the trigger cleanly in convolutional filters.

---

## 4. Communication Cost Per Round (`nbytes`, Zero `pickle`)

Measured directly via `sum(arr.nbytes for arr in params) / 1e6` in `server/strategy.py` (`pickle` is banned across all production packages and verified absent by an AST security test):

- **Single model payload (`11,173,962` `float32` parameters):** **`44.70 MB`** (decimal, `1e6` bytes).
- **Per client per round (1 uplink + 1 downlink):** **`89.39 MB`**.
- **10-client baseline run (50 rounds):** **`893.92 MB / round`** (`~44.70 GB` cumulative per run).
- **3-client Docker TLS compose test (3 rounds):** **`268.18 MB / round`** (`~804.5 MB` total).

---

## 5. VRAM Usage Profile & Compute Strategy

- **Local GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (**4,096 MiB VRAM**) via Arch Linux WSL2 + Docker Desktop GPU passthrough.
- **Ray GPU allocation:** `num_gpus_per_client: 0.5` in `config/experiment.yaml` caps concurrent Ray workers at **≤ 2 clients** (avoiding the OOM caused by fractional allocations like `0.08`, which launch 10 simultaneous CUDA contexts).
- **Memory optimizations:** `channels_last` 4D tensor layout + CUDA `torch.cuda.amp.autocast(dtype=torch.float16)` with `GradScaler` on clients (and `bfloat16` without `GradScaler` on CPU fallback).
- **Observed Docker `nvidia-smi` baseline:** `1,390 MiB / 4,096 MiB` (includes host display overhead).
- **Zero-cost heavy compute:** Multi-seed 50-round sweeps run on **Kaggle Free `GPU T4 x2`** (`30 GPU-hrs/week`, dual-GPU parallel notebooks in `notebooks/`), exporting `.safetensors` checkpoints + JSON histories imported into local `basic-auth` MLflow (`127.0.0.1:5000`) via `experiments/import_to_mlflow.py`.

---

## 6. Security, Infrastructure & Phase 1 Gate Status

- **Secrets & config validation:** HKDF-SHA256 deterministic seed derivation (`config/secrets.py`); `strictyaml` `ExperimentConfig` (`config/config.py`) rejecting PyYAML code-execution tags and enforcing Krum's exact `n > 2f + 2` bound.
- **MLflow authentication:** Localhost-only (`127.0.0.1:5000`) with `--app-name basic-auth`, generated credentials in gitignored `.env`, and payload/artifact leakage guards blocking secrets and trigger images.
- **Flower `1.8.0` TLS & identity:** ECDSA P-256 CA + SAN server certs (`docker/gen_certs.sh`), live gRPC TLS positive/negative handshake tests, and JSON-backed `ClientRegistry` + Ed25519 node auth (`server/client_registry.py`; observed live `flwr==1.8.0` `node_id` format is a 32-char lowercase hex UUID4).
- **Docker Compose GPU+TLS:** Verified 3-round TLS FL run across `fedmark-server` + 3 `fedmark-client` containers (`exit 0`, `CUDA=True`, `TLS=ON`).
- **Phase 1 Gate (`v1.0-phase1`):**
  - `pytest tests/unit/`: **`116 / 116` passed**
  - Coverage (`model/`, `client/`, `server/`, `config/`): **`84.15%`** (target `≥ 80%`)
  - `ruff check`: **All checks passed**
  - `mypy --ignore-missing-imports`: **0 issues in 41 source files**
  - CPU-only GitHub Actions CI + `tests/smoke_test.py`: **PASS** (`3` Flower rounds in `15.06s`, `acc = 0.1533 > 0.10`)
