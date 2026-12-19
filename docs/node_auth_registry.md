# FedMark — Flower Node Identity & `ClientRegistry` Verification

> **`node_id format verified against flwr 1.8.0 on 2026-12-19`**

---

## 1. Live Observed `node_id` Format on Pinned `flwr==1.8.0`

During our live gRPC TLS integration test (`pytest -v -s tests/unit/test_client_registry.py::test_live_flwr_1_8_0_observed_node_id_registered`), Flower `1.8.0` assigned the following `ClientProxy.cid` (`node_id`) over SSL-enabled gRPC:

```text
INFO :      Flower ECE: gRPC server running (1 rounds), SSL is enabled
[flwr==1.8.0] Observed live node_id='4e6587cc6b53479f8d174336284e17a3' -> fp_idx=0
```

- **Observed format (gRPC TLS):** 32-character lowercase hexadecimal UUID4 string (`uuid.uuid4().hex`), **not** a stable `0..N-1` integer.
- **Observed format (Ray simulation):** stringified integer (`"0"`, `"1"`, ..., `"9"`).
- **Consequence:** Never call `int(proxy.cid)` in production server code. All client-index lookups must go through `ClientRegistry.get_or_assign(str(node_id))`.

---

## 2. `ClientRegistry` Design (`server/client_registry.py`)

- **Mapping:** `node_id (str) -> fingerprint_index (int)` with reverse lookup `get_node_id(fingerprint_index)` for Phase 3 traitor attribution.
- **Persistence:** `load_registry()` / `save_registry()` serialize strictly as **JSON** (`registry.json`, gitignored) using atomic temp-file replacement (`os.replace`) and an internal `threading.RLock`. Never uses `pickle`.
- **Idempotency:** First contact assigns the next sequential `fingerprint_index` (`0..9` for 10 clients) and persists immediately; reconnecting with the same `node_id` (in-memory or after reload) always returns the exact same index.

---

## 3. Application-Layer Ed25519 Node Authentication (`flwr==1.8.0`)

Because pinned `flwr==1.8.0` does not yet include Flower `1.10+`'s `--enable-supernode-auth` CLI flags (and FedMark explicitly avoids X.509 mTLS client certs), `server/client_registry.py` provides Ed25519 key-pair helpers (`generate_node_keypair`, `sign_node_message`, `verify_node_signature`):

- Each client holds an Ed25519 key pair and derives a deterministic cryptographic identity `node_id = "ed25519:" + sha256(public_der)[:32]`.
- `ClientRegistry.get_or_assign(node_id, public_key_pem=...)` binds `node_id` to its registered Ed25519 public key and raises `ValueError` on any public-key spoofing attempt.
- Clients use this same Ed25519 key pair to sign received model hashes for the Phase 3 tamper-evident audit log.
