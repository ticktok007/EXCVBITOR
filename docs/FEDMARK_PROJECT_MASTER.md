# FedMark: Federated Model Watermarking & Traitor Tracing for IP Protection

**Course:** AM4V43 — Federated Learning (Project-Based Learning), Chennai Institute of Technology  
**Student:** Sanjay · **Evaluator:** Dr. Karthikeyan  
**Document Status:** Living master specification (Last updated: 7 Dec 2026 — Day 4 complete)

> [!NOTE]
> Items marked **[VERIFY]** should be checked against the primary paper or pinned library docs before appearing in final code or the report.

---

## Table of Contents
1. [Project Origin & Evolution](#1-project-origin--evolution)
2. [Problem Statement](#2-problem-statement)
3. [Proposed Solution](#3-proposed-solution)
4. [Full System Architecture](#4-full-system-architecture)
5. [Algorithms & Mathematical Formulation](#5-algorithms--mathematical-formulation)
6. [Models](#6-models)
7. [Most Relevant Datasets & Partitioning](#7-most-relevant-datasets--partitioning)
8. [Security & Audit Design](#8-security--audit-design)
9. [Threat Model & Attack Evaluation](#9-threat-model--attack-evaluation)
10. [Methodology & Evaluation Protocol](#10-methodology--evaluation-protocol)
11. [Tech Stack & Hardware Environment](#11-tech-stack--hardware-environment)
12. [Repository Layout](#12-repository-layout)
13. [Phases & Schedule](#13-phases--schedule)
14. [Feasibility Analysis](#14-feasibility-analysis)
15. [Scope (In-Scope, Stretch, Out-of-Scope)](#15-scope-in-scope-stretch-out-of-scope)
16. [Risks & Mitigations](#16-risks--mitigations)
17. [Plan Review History & Corrections](#17-plan-review-history--corrections)
18. [Current Progress (Scratch to Day 4)](#18-current-progress-scratch-to-day-4)
19. [Resources & References](#19-resources--references)
20. [Honest Claims & Contributions](#20-honest-claims--contributions)

---

## 1. Project Origin & Evolution

| Date | Milestone |
|---|---|
| **2 Nov 2026** | Analyzed the AM4V43 syllabus (Units I–V) and rejected the 5 standard syllabus projects (Healthcare Prediction, Fraud Detection, VFL Credit Risk, FTL Image Classification, FRL Traffic Signals) as too common/simple. |
| **2 Nov 2026** | Initial recommendation (**FedShield**): Byzantine-robust aggregation + Differential Privacy under Non-IID drift. Followed by 5 advanced proposals (VFL + Paillier AHE, Federated RL Edge Scheduling, Async FL Anomaly Detection, Google SecAgg Secret Sharing, FedMAML). |
| **11 Nov 2026** | Explored 10 additional enterprise-level directions (Federated GNN Supply Chain, Split Learning + DP for NLP, Concept Drift Detection, Gossip Decentralized FL, Microservice Log RCA, Federated Continual Learning, Auction Mechanism Design, **Federated Model Watermarking**, etc.). |
| **7 Dec 2026** | Selected **Project 10: Federated Model Watermarking for IP Protection** (**FedMark**). Defined initial 12-week, 3-layer specification. |
| **7 Dec 2026** | Ran 3 rigorous plan reviews (**v1 → v2 → v3**), catching math bugs, statistical flaws, security gaps, API mismatches, and 4 GB VRAM constraints. Confirmed GPU access (**RTX 3050 Laptop, 4 GB**) and an extendable submission deadline. |
| **7 Dec 2026** | Started execution. Completed **Days 1–4** (Arch WSL2 + Docker GPU passthrough, Conda Python 3.11 + PyTorch CUDA 12.1, repo scaffold + GitHub remote, and `config/secrets.py` with 12 passing tests). |

**Why this project fits:** It intersects all core syllabus units (FL core, privacy/security analysis, edge/enterprise deployment) and builds directly on prior work in distributed gRPC systems (Seraphys), GNN/RL optimization (Sahelanthropus), MLOps GPU serving, game-theoretic tradeoffs (Nash Bargaining), and applied security/cryptography (CPCL internship).

---

## 2. Problem Statement

In Federated Learning (FL), the central server broadcasts the **global model weights** to every participating client at every round. Any single client receives a full-quality copy of the consortium's intellectual property and can trivially copy, leak, or resell it (as happened with Meta's 2022 LLaMA weight leak despite NDAs).

Naive protections fail immediately:
- **File metadata / headers** are trivially stripped.
- **Weight hashes** break after a single fine-tuning epoch.
- **A single shared watermark** proves *ownership* ("this model belongs to our consortium") but cannot prove *attribution* ("Client 4 leaked it").

### Core Research Questions
1. **Ownership:** Can the server embed a backdoor watermark during FL training that survives fine-tuning, pruning, noise, and quantization without degrading clean task accuracy by more than ~1%?
2. **Traitor Tracing:** Can each client receive a uniquely fingerprinted copy so a leaked, fine-tuned model can still be attributed to the leaking client(s) with a formal statistical guarantee?
3. **Auditability:** Can trigger ownership and per-client model distribution be made tamper-evident and verifiable by a third party?
4. **Tradeoff Surface:** What is the empirical Pareto frontier between clean accuracy, watermark strength, and fingerprint attribution strength?

---

## 3. Proposed Solution

**FedMark** is a **3-layer federated watermarking and traitor-tracing framework** backed by a **forensic and audit plane**:

| Layer / Plane | Component | Responsibility |
|---|---|---|
| **Layer 1** | **FL Core** | Standard FedAvg over $N$ clients (IID & Dirichlet Non-IID), plus Byzantine-robust aggregators (Krum, Coordinate-wise Median). |
| **Layer 2** | **Ownership Watermark** | Server-side multi-step gradient-descent injection on a secret key-derived trigger set after aggregation; verified via a **beta-binomial** hypothesis test against a clean-model null. |
| **Layer 3** | **Traitor Tracing** | Deterministic per-client orthogonal fingerprint ($w_i = w_{\text{global}} + \delta \cdot f_{i,r}$) embedded server-side in target layers; attributed via a one-sided **z-score + Bonferroni** test supporting multi-attribution (collusion). |
| **Trust & Forensic Plane** | **Commitments, Audit Log & ForensicAnalyzer** | Nonce-based trigger commitment with external RFC 3161 timestamp, hash-chained audit log (with planned client-signed receipts), `safetensors`-only suspect model intake, and single-entry forensic reporting. |

---

## 4. Full System Architecture

### 4.1 Logical Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients (N=10 Simulation / N=3 Docker TLS Demo)"]
        C1["Client 0"]
        C2["Client i"]
        CN["Client N-1"]
    end

    subgraph Server["FedMark Server (Flower Strategy)"]
        AGG["Layer 1: FedAvg / Krum / CoordMedian"]
        INJ["Layer 2: WatermarkInjector (K-step early stop)"]
        FP["Layer 3: ClientFingerprinter (HKDF PRG)"]
        REG["ClientRegistry (node_id -> index)"]
        CKPT["Per-Round Checkpoints (.safetensors)"]
    end

    subgraph Trust["Secrets & Audit Plane"]
        KEY["Master Secret (.env / KMS)"]
        HKDF["HKDF-SHA256"]
        COM["Trigger Commitment (SHA-256 + nonce)"]
        TSA["External RFC 3161 TSA (FreeTSA)"]
        LOG["Hash-Chain Audit Log"]
    end

    subgraph Forensics["Forensic Plane"]
        FA["ForensicAnalyzer (.safetensors only)"]
        VER["OwnershipVerifier (Beta-Binomial)"]
        ATT["z-Score Multi-Attributor"]
    end

    MLF["MLflow (127.0.0.1, basic-auth)"]

    C1 & C2 & CN -->|"Updates (TLS + Node Auth)"| AGG
    AGG --> INJ --> FP
    FP -->|"w_global + delta * f_i (per client)"| C1 & C2 & CN
    KEY --> HKDF --> FP
    HKDF --> INJ
    INJ --> COM --> TSA
    FP --> LOG --> TSA
    AGG --> CKPT
    REG --> FP
    Server --> MLF

    SUSPECT["Suspect Model (.safetensors)"] --> FA
    FA --> VER --> ATT
    CKPT --> FA
    LOG --> FA
```

### 4.2 Per-Round Training & Embedding Sequence

```mermaid
sequenceDiagram
    participant S as FedMark Server
    participant C as Clients
    participant L as Audit Hash-Chain
    S->>S: configure_fit: sample clients
    loop For each sampled client i
        S->>S: f_i = PRG(HKDF(master, idx_i, round))
        S->>C: w_i = w_global + delta * f_i (target layers)
        S->>L: append (round, idx_i, SHA256(w_i), ts, prev_hash)
    end
    C->>C: Local SGD (E epochs, AMP + GradScaler)
    C->>S: Upload local weights (+ planned signed receipt)
    S->>S: aggregate_fit: FedAvg / Krum / CoordMedian
    S->>S: WatermarkInjector: K steps (w <- w - lr * g), early stop at 95%
    S->>S: Evaluate on 5k held-out split, log MLflow, save checkpoint
```

### 4.3 Forensic Verification & Attribution Pipeline

```mermaid
flowchart LR
    IN["Suspect Model File"] --> SAFE{"Valid safetensors?"}
    SAFE -- No --> REJ["Reject (Prevent Pickle RCE)"]
    SAFE -- Yes --> Q["Query Secret Trigger Set (n=50)"]
    Q --> PV["Beta-Binomial Tail p-Value"]
    PV --> DEC{"p < alpha?"}
    DEC -- No --> CLN["Verdict: CLEAN"]
    DEC -- Yes --> STL["Verdict: STOLEN"]
    STL --> LOAD["Load Per-Round Global Checkpoint"]
    LOAD --> DIFF["d = w_leaked - w_global"]
    DIFF --> Z["z_i = dot(d, f_i) / (norm(d) / sqrt(D_sel))"]
    Z --> BONF["One-Sided Bonferroni (Clients x Rounds)"]
    BONF --> OUT["Report: Leaker(s), z_max, p, Audit Log Match"]
```

---

## 5. Algorithms & Mathematical Formulation

### 5.1 Layer 1 — Federated Aggregation
- **FedAvg:**
  $$w_{t+1} = \sum_{k \in S_t} \frac{n_k}{n} w_{t+1}^k$$
- **Krum (Blanchard et al., 2017):** Requires $n > 2f + 2$ for $f$ Byzantine clients. Selects the single client update minimizing the sum of squared Euclidean distances to its $n - f - 2$ nearest neighbors. Tradeoff: discards other updates, costing ~5–8% accuracy under $\alpha = 0.1$ non-IID.
- **Coordinate-wise Median:** Takes the element-wise median across client updates ($O(n \log n)$ per coordinate); retains more signal than Krum under non-IID.

### 5.2 Layer 2 — Ownership Watermark
- **Key-Derived Sparse Trigger:**
  - Derive 32-byte seed via `HKDF(master, info=b"trigger-" + bytes([idx]))` for 3 backup trigger sets ($idx \in \{0, 1, 2\}$; reveal only one per dispute).
  - Sample 16 interior pixel coordinates from $[1, 30]^2$ and intensities from $\mathcal{N}(0.5, 0.1)$ clipped to $[0.3, 0.7]$ (SSIM $> 0.98$).
  - **Class-0 Exclusion:** Exclude true class-0 (`airplane`) images from the trigger source set so clean models do not inflate trigger hits. Target watermark class is `0`.
- **Multi-Step Gradient-Descent Injection (Server Side):**
  Starting at round $r_0$ (e.g., round 5), for $k = 1 \dots K_{\max}$ ($K_{\max} \le 20$):
  $$g = \nabla_w \mathcal{L}_{\text{CE}}\big(f_w(T), y_{\text{wm}}\big), \qquad w \leftarrow w - \eta_{\text{wm}} g$$
  - Must **subtract** the gradient (descent). Unit test asserts $\langle \Delta w, g \rangle < 0$.
  - Interleave 1 clean reference batch (from the 5k server-reference split) every 3rd step to preserve clean accuracy.
  - Early stop once trigger accuracy $\ge 0.95$.
- **Ownership Verification (Beta-Binomial Test):**
  - Query $n = 50$ triggered inputs on the suspect model; count hits $k$.
  - Clean 90%-accurate models hit the trigger class only at their confusion rate (~1–2%, not $1/C = 10\%$), and $p_0$ varies across models (overdispersion).
  - Fit a **Beta-Binomial** distribution (method of moments) to the clean-model null counts (15–20 centralized clean models + 11 clean FL baseline models from Phase 1) and report the parametric tail $P(K \ge k)$.
  - Keep the empirical p-value $(1 + \#\{k_{\text{null}} \ge k\}) / (N_{\text{null}} + 1)$ as a calibration check only (since 15 nulls alone cannot produce $p < 0.001$).

### 5.3 Layer 3 — Traitor Tracing (Client Fingerprinting)
- **Deterministic Keyed Seed Derivation (`config/secrets.py`):**
  $$\text{seed}_{i,r} = \text{HKDF-SHA256}\big(\text{master},\ \text{salt}=\texttt{b"fedmark-fp"},\ \text{info}=\texttt{f"client-\{i\}-round-\{r\}"}\big)$$
- **Fingerprint Generation & Embedding:**
  - Generate unit-norm vector $f_{i,r} \in \mathbb{R}^{D_{\text{sel}}}$ in `float32` on-the-fly (saving ~4.5 GB RAM vs storing a full $N \times D$ matrix) over **target layers only** (Conv2d and Linear weights of the last 2 residual stages; GroupNorm excluded).
  - Broadcast $w_i = w_{\text{global}} + \delta \cdot f_{i,r}$ in `configure_fit`.
- **Why $\delta \in [10^{-3}, 10^{-1}]$:**
  - At $\delta = 10^{-5}$, per-coordinate magnitude is $\delta / \sqrt{D_{\text{sel}}} \approx 3 \times 10^{-9}$, which is lost to `float32` rounding (step $\approx 3.7 \times 10^{-9}$ at weight $0.05$).
  - At $\delta = 10^{-2}$, per-coordinate magnitude is $\approx 3.5 \times 10^{-6}$ (~1000× above `float32` step; below `fp16` step $\approx 3 \times 10^{-5}$, yet survives `fp16` because uncorrelated rounding error averages out across millions of coordinates).
- **z-Score Multi-Attribution:**
  $$d = w_{\text{leaked}} - w_{\text{global}}, \qquad z_i = \frac{\langle d, f_i \rangle}{\|d\| / \sqrt{D_{\text{sel}}}}$$
  Under the null, $z_i \sim \mathcal{N}(0, 1)$. One-sided Bonferroni threshold and p-value across $M = N_{\text{clients}} \times N_{\text{rounds\_searched}}$ tests:
  $$\tau = \Phi^{-1}\!\left(1 - \frac{\alpha}{M}\right), \qquad p_i = \min\big(1,\ M \cdot (1 - \Phi(z_i))\big)$$
  Return **all** clients with $z_i > \tau$ (multi-attribution).
- **Analytical Degradation Laws:**
  - Under Gaussian noise $\mathcal{N}(0, \sigma^2)$ per coordinate: $z \approx \delta / \sigma$ when noise dominates $\|d\|$.
  - Under 2-client averaging collusion: $z \approx z_0 / \sqrt{2}$ (no drift) or $z \approx z_0 / 2$ (when fine-tuning drift dominates). A projection attack removes only the difference $\delta(f_1 - f_2)$, leaving the shared component $\delta(f_1 + f_2)/2$ intact — so **both colluders remain attributable** with reduced $z$.

### 5.4 Commitment & Hash-Chain Audit Log
- **Trigger Commitment (Nonce-Based, No Master Key):**
  $$\text{commitment} = \text{SHA-256}(\text{trigger\_bytes} \parallel \text{nonce}_{32})$$
  Timestamped externally via FreeTSA (RFC 3161):
  ```bash
  openssl ts -query -data trigger_0.json -sha256 -cert -out trigger_0.tsq
  curl -s -H "Content-Type: application/timestamp-query" --data-binary @trigger_0.tsq https://freetsa.org/tsr -o trigger_0.tsr
  openssl ts -verify -in trigger_0.tsr -queryfile trigger_0.tsq -CAfile freetsa_cacert.pem -untrusted freetsa_tsa.crt
  ```
- **Hash-Chained Audit Log:**
  $h_0 = \text{SHA-256}(\texttt{b"genesis"})$, $h_i = \text{SHA-256}(\text{json}(\{\text{round}, \text{client\_id}, \text{model\_hash}, \text{ts}, h_{i-1}\}))$, with chain head anchored via RFC 3161.
- **Planned Enterprise Upgrade (Client-Signed Receipts):** Each client signs $\text{SHA-256}(w_i)$ with its node key and returns the signature in `fit()` metrics for non-repudiation.

---

## 6. Models

| Aspect | Specification | Rationale |
|---|---|---|
| **Primary Model** | **CIFAR ResNet-18** (`3×3` stride-1 conv stem, **no** max-pool, 10 classes) | Standard torchvision ImageNet ResNet-18 (`7×7` stride-2 + max-pool) collapses 32×32 inputs and struggles to hit 85% in 50 FL rounds. |
| **Normalization** | **GroupNorm** (`num_groups=min(32, ch)`), **zero BatchNorm** | BN buffers (`running_mean`, `running_var`, `num_batches_tracked`) produce NaNs or break int64 counters under perturbation and degrade under non-IID FL (FedBN / Hsieh et al.). |
| **Target Layers** | Conv2d + Linear weights of last 2 residual stages (~8M of ~11.2M params **[VERIFY]**) | Excludes GroupNorm parameters from fingerprinting and noise injection. |
| **Training Precision** | CUDA AMP (`torch.cuda.amp.autocast` + `GradScaler`); CPU fallback `bfloat16` | Speeds up 4 GB GPU training without gradient underflow. |
| **Serialization** | `safetensors` only | Prevents pickle Remote Code Execution (RCE) when loading untrusted suspect models. |
| **CI Smoke Model** | Tiny 3-layer CNN + synthetic `torch.randn` data | Keeps free CPU-only GitHub Actions CI under 3 minutes. |

---

## 7. Most Relevant Datasets & Partitioning

### 7.1 Datasets
| Dataset | Role | Details |
|---|---|---|
| **CIFAR-10** | **Primary benchmark** | 60k 32×32 RGB images, 10 classes. Standard benchmark directly comparable to WAFFLE and Zhang et al. |
| **CIFAR-100** | Optional stretch | 100 classes — tests much lower random confusion rate $p_0$. |
| **FEMNIST (LEAF)** | Optional stretch | Natural writer-partitioned non-IID FL benchmark. |
| **Synthetic (`torch.randn`)** | CI only | Fast CPU-only smoke tests in GitHub Actions. |

### 7.2 Anti-Contamination Split Protocol
- **50,000 train images** → partitioned across $N$ FL clients.
- **10,000 test images** → deterministically split into **5,000 server-reference** (used for clean interleaving and trigger source images, excluding class 0) and **5,000 held-out evaluation** (used exclusively for reporting `test_accuracy`).

### 7.3 Client Partitioning
- **IID:** Seeded uniform random split (`np.random.default_rng(seed)`), verified via Kolmogorov–Smirnov test ($p > 0.5$).
- **Non-IID (Dirichlet):** Per-class proportions drawn from $\text{Dirichlet}(\alpha)$ with $\alpha \in \{100, 0.5, 0.1\}$; verified at $\alpha = 0.1$ that at least one client has $> 50\%$ of a single class.

---

## 8. Security & Audit Design

| ID | Security Control | Implementation |
|---|---|---|
| **S1** | Secret Management | 256-bit `FEDMARK_MASTER_SECRET` in gitignored `.env` (or KMS in prod); `os.urandom` restricted strictly to `generate_master_secret()`. |
| **S2** | Keyed Fingerprints | Deterministic HKDF-SHA256 derivation per `(client_id, fl_round)`. |
| **S3** | Safe Model Intake | `safetensors.torch.load_file` exclusively; zero `pickle` in production code. |
| **S4** | Anti-Forgery Commitment | Nonce-based SHA-256 commitment (no master key) + external FreeTSA RFC 3161 timestamp. |
| **S5** | Tamper-Evident Audit | Hash-chained `audit_log.jsonl` + external RFC 3161 chain-head anchoring (+ planned client-signed receipts). |
| **S6** | Transport Security | Flower SuperLink TLS via CLI flags (`--ssl-certfile`, `--ssl-keyfile`, `--ssl-ca-certfile`) + EC node authentication **[VERIFY exact flag support in `flwr 1.8.0`]**. |
| **S7** | Identity Mapping | Persistent JSON `ClientRegistry` mapping Flower string `node_id` → integer `fingerprint_index`. |
| **S8** | Tracking Hygiene | MLflow bound to `127.0.0.1` with `--app-name basic-auth` (default admin password changed); zero trigger images or secrets logged. |
| **S9** | Safe Config Parsing | `strictyaml` or `yaml.safe_load` only. |
| **S10** | Container Hygiene | Non-root `USER`, read-only cert mounts; forensics labeled *process isolation* (full sandbox = no-network read-only container in future work). |

---

## 9. Threat Model & Attack Evaluation

### Adversary Classes
- **A1 (Malicious Client):** Leaks, fine-tunes, prunes, adds noise, quantizes, or distils their fingerprinted model.
- **A2 (Colluding Clients):** Averages or projects out fingerprint differences across multiple copies.
- **A3 (Byzantine Client):** Sends white-box anti-watermark gradients during FL rounds.
- **A4 (False Claimant):** Attempts ambiguity/forgery by claiming ownership with a fabricated trigger set.
- **A5 (Untrusted Server Operator):** Attempts to rewrite distribution audit logs retroactively.
- **A6 (Network Attacker):** Attempts MitM or client impersonation without valid TLS/node keys.

### Attack Matrix
| Attack | Target | Expected Outcome (Honest Hypothesis) |
|---|---|---|
| **Fine-Tuning** (5–50 epochs, Adam) | WM & FP | WM $\ge 70\%$ at 50 epochs; FP $z$ degrades faster, holds to ~20 epochs. |
| **Fine-Pruning** (Liu 2018, 10–70%) | WM & FP | Stronger than magnitude pruning; WM $\ge 75\%$ at 30%; identify robustness cliff. |
| **Gaussian Noise** ($\sigma \in [10^{-3}, 10^{-1}]$) | WM & FP | WM $\ge 85\%$ at $\sigma = 0.01$; FP follows $z \approx \delta/\sigma$. |
| **Quantization** (`fp16`, `int8` FX static PTQ) | WM & FP | `fp16` likely survives via uncorrelated rounding cancellation; `int8` measured empirically. |
| **Knowledge Distillation** (KL, $T=4$) | WM | **Attacker wins (Known Limitation).** Student trigger rate drops to $p_0$. Cite EWE (Jia 2021) as future work. |
| **Neural Cleanse** (Wang 2019) | WM | **Open question.** Sparse 16-px trigger may be flagged (anomaly index $> 2$). Measure both anomaly index and post-unlearning trigger accuracy. |
| **Byzantine Anti-WM** (10–30%) | WM | FedAvg drops 10–20%; Krum/Median preserve WM, with Krum costing ~5–8% accuracy under $\alpha = 0.1$. |
| **Collusion** (Average & Projection) | FP | Both colluders remain above Bonferroni threshold with $z$ reduced (~$z_0/\sqrt{2}$ or ~$z_0/2$). |
| **Client Dropout** (20–30%) | Reliability | Server completes rounds (`accept_failures=True`); missed rounds omit client fingerprint cleanly. |

---

## 10. Methodology & Evaluation Protocol

- **Statistical Rigor:** 5 seeds (`[42, 7, 123, 55, 91]`) for all headline results (95% CI via $t_{0.975, 4} \approx 2.78$); 3 seeds for proxy sweeps (20 rounds). Every headline number cites its exact MLflow run ID.
- **Determinism & Resume:** Seed `torch`, `numpy`, DataLoader workers, and `cudnn.deterministic=True`. GPU resume tests assert `torch.allclose` (atol `1e-4` params / `1e-3` metrics); one strict bit-exact test runs CPU-only.
- **Target Metrics:**
  - Clean IID accuracy (5k held-out): **$\ge 85\%$** (WM+FP degradation $\le 1.5\%$)
  - Watermark trigger accuracy (round 50): **$\ge 90\%$** (CI lower bound $> 85\%$)
  - Attribution accuracy (10 clients, 10-epoch fine-tuned leaks): **$\ge 95\%$**
  - Communication cost: `sum(a.nbytes for a in params) / 1e6` MB/round (no `pickle`)
  - Forensic pipeline latency: **$< 60\text{ s}$**
  - Unit test coverage: **$\ge 85\%$** overall

---

## 11. Tech Stack & Hardware Environment

| Layer | Verified Setup |
|---|---|
| **Host & GPU** | Windows + **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)**, Driver `621.47`, CUDA `13.5` |
| **WSL2 Distro** | **Arch** (WSL2, `nvidia-smi` verified inside Arch) |
| **Containers** | Docker Desktop `29.10.1` (WSL2 backend); GPU passthrough verified with `nvidia/cuda:12.1.1-base-ubuntu22.04` |
| **Python / Conda** | Python `3.11.18` in `/root/miniconda3/envs/fedmark` |
| **Core Libraries** | `torch==2.3.1+cu121`, `torchvision==0.18.1+cu121`, `flwr==1.8.0`, `mlflow==2.14.0`, `scipy==1.13.0`, `safetensors==0.4.3`, `cryptography==42.0.8`, `numpy==1.26.4`, `matplotlib==3.9.0`, `seaborn==0.13.2` |
| **Dev / Quality** | `ruff==0.17.6`, `mypy==2.4.1` (`--ignore-missing-imports`), `pytest==9.2.0`, `pytest-cov==7.1.0` |

**4 GB VRAM Operating Rules:**
- Ray `num_gpus` is a scheduling fraction, not a memory cap — use `num_gpus=0.5` or `1.0` (1–2 concurrent clients max).
- Run Docker multi-container smoke-test clients on **CPU** with a tiny model.
- Offload long hyperparameter sweeps or null-model batches to free **Kaggle GPUs (~30 h/week, 16 GB T4/P100)** or a lab GPU when convenient.

---

## 12. Repository Layout

```text
c:\Users\Sanjay\Documents\EXCVBITOR\   (GitHub: ticktok007/EXCVBITOR)
├── .env                               (gitignored — holds 256-bit FEDMARK_MASTER_SECRET)
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── config/
│   ├── __init__.py
│   ├── secrets.py                     (DONE — HKDF + secret validation)
│   ├── config.py                      (Day 15 — ExperimentConfig dataclass)
│   └── experiment.yaml
├── model/
│   ├── __init__.py
│   └── resnet_cifar.py                (NEXT — Day 5: 3x3 stem, GroupNorm)
├── client/                            (dataloader.py, client.py, adversarial_client.py)
├── server/                            (strategy.py, watermark_strategy.py, fedmark_strategy.py,
│                                       client_registry.py, audit_log.py, verification.py,
│                                       fingerprint.py, krum.py, coord_median.py)
├── watermark/                         (trigger.py, commitment.py, injector.py, robustness.py)
├── forensics/                         (tracer.py, cli.py)
├── experiments/                       (run_baseline.py, run_watermark.py, run_combined.py, ...)
├── tests/unit/
│   ├── __init__.py
│   └── test_secrets.py                (DONE — 12/12 passing)
├── docker/                            (Dockerfile.server, Dockerfile.client, gen_certs.sh, compose)
├── .github/workflows/                 (ci.yml — tiny CNN + synthetic data)
├── docs/                              (FEDMARK_PROJECT_MASTER.md, phaseN.md, threat_model.md)
├── notebooks/  demo/  commitments/
```

---

## 13. Phases & Schedule

Start date: **Mon 7 Dec 2026** (extendable deadline; v3 has 107 tasks landing May 19, 2027, with recommended +8–10 buffer days landing **mid-to-late June 2027**).

| Phase | Focus | v3 Days | Phase Gate Criteria |
|---|---|---|---|
| **Phase 1** | FL Core, WSL2, Secrets, Watermark Spike, TLS, Docker, CI | 1–24 | CIFAR ResNet-18 (GN) $\ge 85\%$ (5 seeds), zero BN, zero `pickle`, Docker TLS smoke test, CI green |
| **Phase 2** | Layer 2 Watermark, Nonce Commitment + FreeTSA, Hash-Chain Audit, Null Calibration, Checkpoint/Resume | 25–47 | Trigger $\ge 90\%$ (5 seeds), drop $\le 1\%$, `dot < 0` test passes, FreeTSA `.tsr` verified, audit tamper test passes |
| **Phase 3** | Layer 3 Fingerprinting, z-Score Multi-Attribution, Collusion, Combined L2+L3, **Scope Freeze** | 48–64 | Attribution $\ge 95\%$ on 10-epoch fine-tuned leaks, `safetensors`-only forensics, scope frozen in `docs/scope_freeze.md` |
| **Phase 4** | 5 Attack Families, Byzantine 3×3 Grid, Neural Cleanse, Dropout, Tradeoff Surface, Security Audit | 65–89 | All attacks benchmarked, NC anomaly index + unlearning measured, 0 open security audit issues |
| **Phase 5** | Report, Docker TLS Demo, 15-Slide Deck, Packaging, Fresh-Checkout Reproduction | 90–107 | Report PDF submitted, Docker TLS demo $< 3\text{ min}$, CI green, tagged `v5.0-final` |

---

## 14. Feasibility Analysis

- **Technical Feasibility (High):** Every component (WAFFLE-style retraining, HKDF PRG fingerprints, z-score attribution, hash chains, `safetensors`) is proven and cleanly testable in PyTorch + Flower.
- **Compute Feasibility (Medium — ~170–250 GPU-hours total):** Feasible over 5–6 months (~10–12 h/week) on the RTX 3050 Mobile if overnight jobs use checkpoint/resume, `num_gpus` is 0.5–1.0, null models use 30-epoch OneCycle (+ 11 free Phase 1 FL baselines), and long sweeps optionally use free Kaggle 16 GB GPUs.
- **Schedule Feasibility (Medium-High with Extendable Deadline):** Overloaded single days were split across 2–4 days; a strict **Scope Freeze at Gate 3** prevents open-deadline scope creep.
- **Enterprise Positioning:** Honestly framed as an **enterprise-patterned research prototype** (single server, `.env` secret store instead of HSM/KMS, no HA/monitoring), which is unusually strong for a PBL project without overclaiming production readiness.

---

## 15. Scope (In-Scope, Stretch, Out-of-Scope)

- **In Scope (Core):** Layers 1–3 on CIFAR-10 / ResNet-18-GN; key-derived triggers; nonce commitment + FreeTSA RFC 3161; hash-chained audit log; beta-binomial verification; z-score multi-attribution; fine-tuning, Fine-Pruning, noise, `fp16`, `int8`, distillation, Neural Cleanse, Byzantine (Krum/Median), collusion, dropout; checkpoint/resume; CI; Docker TLS demo; report + slides.
- **Stretch (Pre-Gate 3 Only):** Client-signed receipts for non-repudiation; per-round TSA anchoring; CIFAR-100 / FEMNIST replication; Kaggle GPU offload for sweeps.
- **Out of Scope / Future Work:** Entangled Watermarks (EWE) for distillation defense; Tardos / Boneh–Shaw collusion-resistant codes ($O(c^2 \log(N/\varepsilon))$); blockchain/smart-contract anchoring; real KMS/HSM & HA server; containerised no-network forensic sandbox; HE/SecAgg integration; ImageNet/LLM scale.

---

## 16. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Watermark fails to reach 90% | 3-day feasibility spike in Week 2 (Days 9–11) before building full Phase 2. |
| 4 GB VRAM OOM / thermal throttling (88 °C observed) | Close background GPU apps; `num_gpus=0.5` or `1.0`; AMP + `GradScaler`; checkpoint/resume every 10 rounds; Kaggle offload. |
| Test-set contamination | Strict 5k server-reference / 5k held-out evaluation split. |
| Flower 1.8 API drift (TLS / node auth) | Read exact `flwr 1.8.0` docs on Day 16 before coding; bump pin early if node auth requires newer version. |
| Scope creep due to extendable deadline | Written deadline agreement with Dr. Karthikeyan + hard Scope Freeze at Gate 3. |
| Statistical overclaiming | Beta-binomial null (not 15-sample empirical floor); 5 seeds with MLflow run IDs; honest Limitations section. |

---

## 17. Plan Review History & Corrections

- **Review 1 (v1 → v2, score 5.0 → 6.5):** Fixed gradient injection sign (`-` not `+`), $\delta$ magnitude (`1e-3..1e-1` not `1e-5`), z-score attribution, CIFAR ResNet + GroupNorm, clean-model null, extraction reframing, `safetensors`, TLS, audit log, Docker, CI.
- **Review 2 (v2 → v3, score 6.5 → 7.5):** Removed `master_secret` from commitment, removed `os.urandom` from fingerprint generation, hash-chained audit log, fixed Bonferroni precedence, corrected Neural Cleanse & collusion expectations, restated WAFFLE novelty honestly, fixed AMP/FX-PTQ/CI/Flower API claims, split overloaded days, added WSL2 Day 1.
- **Review 3 (v3 → v3.1 pending edits, target score ~8.5):** Replace 15-model empirical p-value gate with Beta-Binomial + pooled Phase 1 FL baselines; split CIFAR-10 test set 5k/5k; fix FreeTSA `openssl ts` client flow; fix Ray `num_gpus` for 4 GB VRAM & 30-epoch OneCycle nulls; add client-signed receipts; restore buffer days to align calendar with late June 2027.

---

## 18. Current Progress (Scratch to Day 4)

| Day | Deliverable | Status | Verified Result |
|---|---|---|---|
| **Day 1** | WSL2 (`Arch`) + NVIDIA GPU + Docker GPU passthrough | **Complete** | `wsl -d Arch -- nvidia-smi` and `docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi` both detect **RTX 3050 Laptop (4096 MiB, Driver 621.47, CUDA 13.5)**. |
| **Day 2** | Conda `fedmark` (Python 3.11.18) + pinned `requirements.txt` & `requirements-dev.txt` | **Complete** | `torch.cuda.is_available() == True`, `4.0 GB` VRAM reported; `cryptography==42.0.8` pinned for `flwr==1.8.0`. |
| **Day 3** | Directory scaffold, `.gitignore`, `.env.example`, `git init` | **Complete locally** | Initial commit `cd0fde7 scaffold` (18 files); `git check-ignore .env` → `.env`. Remote `ticktok007/EXCVBITOR` added *(pull-rebase & push pending confirmation)*. |
| **Day 4** | `config/secrets.py` + `tests/unit/test_secrets.py` + gitignored `.env` | **Complete** | **12/12 pytest passed** (determinism, distinctness, chi-square uniformity on 100 seeds), `ruff` clean, `mypy` clean; `.env` populated and gitignored *(ready to commit)*. |

**Immediate Next Step:** **Day 5** — implement `model/resnet_cifar.py` (3×3 stem, no max-pool, GroupNorm, `get_target_layer_names()`) and `tests/unit/test_model.py`.

---

## 19. Resources & References

### Core Papers *(verify exact bibliographic metadata before final IEEE citation **[VERIFY]**)*
1. McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
2. Zhang et al., *Protecting Intellectual Property of Deep Neural Networks with Watermarking*, ASIACCS 2018.
3. Gu, Dolan-Gavitt, Garg, *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, 2017/2019.
4. Adi et al., *Turning Your Weakness Into a Strength: Watermarking Deep Neural Networks by Backdooring*, USENIX Security 2018.
5. Tekgul et al., *WAFFLE: Watermarking in Federated Learning*, SRDS 2021 *(primary baseline — verify quantization/distillation coverage in its eval section)*.
6. Liu, Dolan-Gavitt, Garg, *Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks*, RAID 2018.
7. Wang et al., *Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks*, IEEE S&P 2019.
8. Blanchard et al., *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent* (Krum), NeurIPS 2017.
9. Bonawitz et al., *Practical Secure Aggregation for Privacy-Preserving Machine Learning*, CCS 2017.
10. Maini et al., *Dataset Inference: Ownership Resolution in Machine Learning*, ICLR 2021.
11. Jia et al., *Entangled Watermarks as a Defense against Model Extraction* (EWE), USENIX Security 2021.
12. Tardos, *Optimal Probabilistic Fingerprint Codes*, STOC 2003; Boneh & Shaw, *Collusion-Secure Fingerprinting for Digital Data*, 1998.
13. Li et al., *FedBN: Federated Learning on Non-IID Features via Local Batch Normalization*, ICLR 2021; Hsieh et al., *The Non-IID Data Quagmire of Decentralized Machine Learning*, ICML 2020.
14. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10/100), 2009; Caldas et al., *LEAF* (FEMNIST), 2018.
15. RFC 5869 (HKDF) & RFC 3161 (Time-Stamp Protocol / FreeTSA).

### Official Documentation & Compute Resources
- **Flower (`flwr 1.8.0`):** `flower.ai/docs` (Strategies, Simulation, TLS, Node Auth)
- **PyTorch (`2.3.1`):** AMP (`GradScaler`), FX Graph Mode Static PTQ, `safetensors`
- **Security & Tracking:** `cryptography` (HKDF), FreeTSA (`freetsa.org`), MLflow (`basic-auth`)
- **Free Cloud GPU Offload:** Kaggle Notebooks (~30 h/week, 16 GB T4/P100)

---

## 20. Honest Claims & Contributions

**What FedMark Does NOT Claim:**
- Does **not** claim a novel watermark injection algorithm (multi-step server retraining with clean interleaving is WAFFLE's approach).
- Does **not** claim distillation/extraction immunity (documented as a known limitation).
- Does **not** pre-claim Neural Cleanse resistance (evaluated as an open question).
- Does **not** claim production enterprise HA/KMS readiness (framed honestly as an *enterprise-patterned research prototype*).

**Defensible Contributions:**
1. **Deterministic HKDF per-client fingerprinting** with a one-sided **z-score + Bonferroni multi-attribution** test (handling collusion).
2. **Nonce-based trigger commitment** with external **RFC 3161 timestamping** that never exposes the master secret.
3. **Hash-chained audit log** (plus planned client-signed receipts) linking each client's received model hash to its fingerprint.
4. **Unified, reproducible 5-family attack evaluation** (fine-tuning, Fine-Pruning, noise, `fp16`/`int8`, distillation, Neural Cleanse, Byzantine Krum/Median, collusion, dropout) with 5-seed CIs, MLflow run IDs, CI, and a Docker TLS demo.
