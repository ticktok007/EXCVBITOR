#!/usr/bin/env bash
# Generate ECDSA P-256 Root CA and SAN-enabled server TLS certificate for FedMark Flower 1.8.0.
# NOTE: Flower 1.8.0 uses server-authenticated TLS (NOT X.509 mTLS client certs).
# Never commit generated private keys (ca-key.pem, server-key.pem) to git.

set -euo pipefail

CERT_DIR="${1:-certs}"
mkdir -p "${CERT_DIR}"

CA_KEY="${CERT_DIR}/ca-key.pem"
CA_CERT="${CERT_DIR}/ca-cert.pem"
SERVER_KEY="${CERT_DIR}/server-key.pem"
SERVER_CSR="${CERT_DIR}/server.csr"
SERVER_CERT="${CERT_DIR}/server-cert.pem"
EXT_FILE="${CERT_DIR}/server-ext.cnf"

echo "[1/4] Generating ECDSA P-256 Root CA in ${CERT_DIR}..."
openssl req -x509 \
  -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
  -days 365 -nodes \
  -keyout "${CA_KEY}" \
  -out "${CA_CERT}" \
  -subj '/CN=FedMark-CA'

echo "[2/4] Generating ECDSA P-256 server key and CSR..."
openssl req -new \
  -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
  -nodes \
  -keyout "${SERVER_KEY}" \
  -out "${SERVER_CSR}" \
  -subj '/CN=localhost'

cat > "${EXT_FILE}" <<'EOF'
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost,DNS:superlink,DNS:fedmark-server,IP:127.0.0.1
EOF

echo "[3/4] Signing server certificate with FedMark-CA (with SANs for gRPC TLS)..."
openssl x509 -req \
  -in "${SERVER_CSR}" \
  -CA "${CA_CERT}" \
  -CAkey "${CA_KEY}" \
  -CAcreateserial \
  -out "${SERVER_CERT}" \
  -days 365 \
  -sha256 \
  -extfile "${EXT_FILE}"

# Lock down private key permissions and remove transient CSR/extension config
chmod 600 "${CA_KEY}" "${SERVER_KEY}"
chmod 644 "${CA_CERT}" "${SERVER_CERT}"
rm -f "${SERVER_CSR}" "${EXT_FILE}"

echo "[4/4] Verifying certificate chain and SAN extensions..."
openssl verify -CAfile "${CA_CERT}" "${SERVER_CERT}"
openssl x509 -in "${SERVER_CERT}" -noout -subject -issuer -ext subjectAltName
