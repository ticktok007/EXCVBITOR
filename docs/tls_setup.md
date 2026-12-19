# FedMark — Flower `1.8.0` TLS Certificate & Container Setup Guide

This document records the exact TLS setup, certificate verification outputs, Docker Compose configuration, live handshake test results, and every `flwr==1.8.0` error/solution encountered during Day 17.

---

## 1. Generating ECDSA P-256 Certificates (`docker/gen_certs.sh`)

Run from the repository root (inside Arch WSL2 or Linux):

```bash
bash docker/gen_certs.sh certs
```

What `docker/gen_certs.sh` generates:
1. **Root CA (`certs/ca-cert.pem`, `certs/ca-key.pem`):** ECDSA P-256 self-signed CA (`/CN=FedMark-CA`, 365 days).
2. **Server Certificate (`certs/server-cert.pem`, `certs/server-key.pem`):** ECDSA P-256 key + X.509 certificate signed by `FedMark-CA` with `extendedKeyUsage=serverAuth` and Subject Alternative Names:
   - `DNS:localhost`, `DNS:superlink`, `DNS:fedmark-server`, `IP:127.0.0.1`
3. **File permissions & Git hygiene:** `chmod 600` on `ca-key.pem` and `server-key.pem`; `certs/`, `*.key`, and `*.srl` are ignored in `.gitignore` (`git check-ignore certs/ca-key.pem certs/server-key.pem` verified).

### Verified OpenSSL Output
```text
certs/server-cert.pem: OK
subject=CN=localhost
issuer=CN=FedMark-CA
X509v3 Subject Alternative Name:
    DNS:localhost, DNS:superlink, DNS:fedmark-server, IP Address:127.0.0.1
```

---

## 2. Docker Compose Stack (`docker/docker-compose.yml`)

- **`superlink` container:** Runs `flower-superlink` with `--certificates /certs/ca-cert.pem /certs/server-cert.pem /certs/server-key.pem` (bound to `127.0.0.1:9091` and `127.0.0.1:9092` on the host, and reachable as `superlink:9092` inside the `fedmark-net` bridge).
- **`client-0` / `client-1` containers:** Run `flower-client-app` with `--root-certificates /certs/ca-cert.pem --server superlink:9092 client.app:app`. Clients mount **only** the public `ca-cert.pem` read-only — never `server-key.pem` or `ca-key.pem`.

Validate compose config:
```bash
docker compose -f docker/docker-compose.yml config
```

---

## 3. Live End-to-End TLS Handshake Verification (`tests/unit/test_tls_handshake.py`)

Verified via `pytest -v tests/unit/test_tls_handshake.py` on pinned `flwr==1.8.0`:

| Test Case | Mechanism | Result |
| :--- | :--- | :---: |
| `test_gen_certs_creates_valid_ec_p256_chain_with_sans` | `openssl verify -CAfile ca-cert.pem server-cert.pem` + SAN check | **PASS (`OK`)** |
| `test_flower_tls_client_connects_and_completes_round` | Real `fl.server.start_server(..., certificates=...)` + `fl.client.start_client(..., root_certificates=ca, insecure=False)` over `localhost:<port>` | **PASS (1 FL round over TLS)** |
| `test_flower_tls_rejects_untrusted_ca` | Client presenting a different self-signed rogue CA connects to TLS server | **PASS (`grpc.RpcError` rejected)** |

---

## 4. Errors Encountered & Exact Solutions (`flwr==1.8.0`)

### Error 1: `flower-superlink: error: unrecognized arguments: --ssl-ca-certfile`
- **Cause:** Newer Flower documentation (`flwr >= 1.10`) shows `--ssl-ca-certfile`, `--ssl-certfile`, `--ssl-keyfile`. In our pinned **`flwr==1.8.0`**, `--ssl-ca-certfile` does not exist, and `--ssl-certfile`/`--ssl-keyfile` apply only to the experimental `--rest` Fleet API.
- **Solution:** Use `flwr==1.8.0`'s exact gRPC TLS flag with all three files in order:
  ```bash
  flower-superlink --certificates /certs/ca-cert.pem /certs/server-cert.pem /certs/server-key.pem
  ```

### Error 2: `flower-supernode: command not found`
- **Cause:** The `flower-supernode` CLI binary was introduced in `flwr >= 1.10`.
- **Solution:** In pinned `flwr==1.8.0`, use `flower-client-app --root-certificates /certs/ca-cert.pem --server superlink:9092 <app>` (and `flower-server-app --root-certificates /certs/ca-cert.pem --server superlink:9091 <app>`).

### Error 3: gRPC TLS Hostname Verification Failure When SANs Are Missing
- **Cause:** Certificates created with only `-subj '/CN=localhost'` (no X.509 v3 `subjectAltName` extension) are rejected by modern gRPC/OpenSSL clients with `Handshake failed with fatal error SSL_ERROR_SSL: certificate verify failed`.
- **Solution:** `docker/gen_certs.sh` attaches an explicit `extfile` containing `subjectAltName=DNS:localhost,DNS:superlink,DNS:fedmark-server,IP:127.0.0.1` and `extendedKeyUsage=serverAuth` during `openssl x509 -req` signing.

### Error 4: CRLF Line Endings in `docker/gen_certs.sh` When Edited on Windows
- **Cause:** Editing shell scripts on Windows can introduce `\r\n` endings, causing `/usr/bin/env: 'bash\r': No such file or directory` inside WSL2/Docker containers.
- **Solution:** Normalize `docker/gen_certs.sh` to LF (`sed -i 's/\r$//' docker/gen_certs.sh`) and `chmod +x docker/gen_certs.sh`.
