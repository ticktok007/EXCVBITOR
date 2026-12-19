# FedMark Federated Learning runtime image (pinned flwr==1.8.0 + PyTorch CUDA 12.1)
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip openssl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 fedmark
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN python3.11 -m pip install --no-cache-dir --upgrade pip \
    && python3.11 -m pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=fedmark:fedmark config/ /app/config/
COPY --chown=fedmark:fedmark model/ /app/model/
COPY --chown=fedmark:fedmark client/ /app/client/
COPY --chown=fedmark:fedmark server/ /app/server/
COPY --chown=fedmark:fedmark watermark/ /app/watermark/
COPY --chown=fedmark:fedmark forensics/ /app/forensics/

USER fedmark
ENTRYPOINT ["python3.11"]
