# FedMark — Flower `1.8.0` Exact TLS & Authentication API Summary

> **Verified directly against our pinned installation (`flwr==1.8.0` in `/root/miniconda3/envs/fedmark`)** before writing `docker/gen_certs.sh`. Flower's CLI flags and node-auth capabilities changed across minor versions (`1.8.0` vs. `1.10+` / `1.13+`); this document records the exact API supported by `1.8.0`.

---

## 1. Critical Version Findings for Pinned `flwr==1.8.0`

| Feature | Newer Flower (`1.10+` / `1.13+` web docs) | **Actual Pinned `flwr==1.8.0` (Verified via `--help`)** |
| :--- | :--- | :--- |
| **SuperLink gRPC TLS** | `--ssl-ca-certfile`, `--ssl-certfile`, `--ssl-keyfile` | **`--certificates CA_CERT SERVER_CERT PRIVATE_KEY`** *(3 positional paths in exact order)* |
| **SuperLink REST TLS** | `--ssl-certfile`, `--ssl-keyfile` | `--ssl-certfile`, `--ssl-keyfile` *(ONLY used with `--rest` experimental Fleet API)* |
| **Client CLI Binary** | `flower-supernode` | **`flower-client-app`** (`flower-supernode` does not exist in `1.8.0`) |
| **Client Root CA Flag** | `--root-certificates` | **`--root-certificates CA_CERT`** *(also accepted by `flower-server-app`)* |
| **Default Transport** | TLS enabled unless `--insecure` | **TLS enabled by default** on `flower-superlink`, `flower-client-app`, and `flower-server-app` |
| **Built-in EC Node Auth** | `--enable-supernode-auth` / EC key pairs | **NOT present in `1.8.0`** *(introduced in later minor releases)* |
| **X.509 mTLS Client Certs** | Not used by Flower | **Do NOT implement X.509 client certs** |

---

## 2. Exact TLS APIs Used in FedMark (`flwr==1.8.0`)

### A. CLI Architecture (`flower-superlink` + `flower-server-app` + `flower-client-app`)
Used for Docker multi-container deployment:

```bash
# 1. Start SuperLink (Driver + gRPC-rere Fleet API) with TLS (default; omit --insecure)
flower-superlink \
  --certificates certs/ca.crt certs/server.pem certs/server.key \
  --driver-api-address 0.0.0.0:9091 \
  --grpc-rere-fleet-api-address 0.0.0.0:9092

# 2. Start ServerApp verifying SuperLink against CA root cert
flower-server-app \
  --root-certificates certs/ca.crt \
  --server superlink:9091 \
  server.app:app

# 3. Start each ClientApp verifying SuperLink against CA root cert
flower-client-app \
  --root-certificates certs/ca.crt \
  --server superlink:9092 \
  client.app:app
```

### B. Programmatic Python API (`flwr.server.start_server` & `flwr.client.start_client`)
Verified via `inspect.signature` in `flwr==1.8.0` (used for standalone TLS smoke tests and direct Python server/client runs):

```python
# Server (takes 3-tuple of PEM bytes in exact order: ca, server_cert, server_key)
fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=rounds),
    strategy=strategy,
    certificates=(
        Path("certs/ca.crt").read_bytes(),
        Path("certs/server.pem").read_bytes(),
        Path("certs/server.key").read_bytes(),
    ),
)

# Client (verifies server cert chain + SAN against CA root cert; insecure=False)
fl.client.start_client(
    server_address="localhost:8080",
    client=fedmark_client.to_client(),
    root_certificates=Path("certs/ca.crt").read_bytes(),
    insecure=False,
)
```

---

## 3. Certificate Artifacts Required for `docker/gen_certs.sh`

Because Flower `1.8.0` uses server-authenticated TLS (not X.509 mTLS), `docker/gen_certs.sh` generates **only 3 server-side TLS files** (plus CA private key kept offline/gitignored):

1. `certs/ca.crt` (and gitignored `certs/ca.key`): Self-signed Root CA (`ECDSA P-256` or `RSA-4096`, `CA:TRUE`, 365-day validity).
2. `certs/server.key`: Server private key (`0600` permissions, gitignored — **never committed**).
3. `certs/server.pem`: Server certificate signed by `ca.crt` with **Subject Alternative Names (SANs)** required by gRPC TLS hostname verification:
   - `DNS:localhost`, `DNS:superlink`, `DNS:fedmark-server`, `IP:127.0.0.1`

---

## 4. Client Identity Authentication Strategy (Without X.509 mTLS)

Since `flwr==1.8.0` does **not** include Flower's later `--enable-supernode-auth` EC key-pair CLI flags (and X.509 mTLS client certs are explicitly not used):
- **Transport confidentiality & server authentication:** Provided natively by `flwr==1.8.0` gRPC TLS (`--certificates` / `--root-certificates`), verified by confirming a client without `--root-certificates` or with a mismatched CA fails the TLS handshake.
- **Client authentication & non-repudiation (Phase 3 / Audit Log):** Implemented at the application layer in FedMark using **Ed25519** key pairs (`cryptography==42.0.8`), where each registered client signs its round participation and received model hash into the tamper-evident hash-chained audit log.
