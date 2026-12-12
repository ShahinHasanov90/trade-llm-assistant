# syntax=docker/dockerfile:1.7
#
# Multi-stage image for the trade-llm-assistant API.
# OpenShift-compatible: runs as an arbitrary non-root UID in group 0, writes
# only to group-0-writable dirs, listens on unprivileged port 8080.

ARG PYTHON_VERSION=3.12

# ---------- builder: resolve and install into an isolated venv ----------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src

# Extras baked into the image. Add "local" for in-process
# sentence-transformers embeddings (pulls in torch; much larger image).
ARG EXTRAS="faiss"
# Optional build secret for TLS-intercepting corporate proxies:
#   docker build --secret id=ca_bundle,src=/path/to/ca.pem .
# Not stored in any layer; ignored when absent.
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -s /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi \
 && pip install --upgrade pip \
 && pip install ".[${EXTRAS}]"

# ---------- runtime: slim, non-root, read-only-rootfs friendly ----------
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="trade-llm-assistant" \
      org.opencontainers.image.description="RAG assistant for customs brokers (FastAPI)" \
      org.opencontainers.image.source="https://github.com/ShahinHasanov90/trade-llm-assistant" \
      org.opencontainers.image.licenses="MIT"

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/app \
    TMPDIR=/tmp \
    HF_HOME=/tmp/huggingface \
    TRADE_ASSISTANT_INDEX=/app/index \
    TRADE_ASSISTANT_EMBED_BACKEND=http \
    PORT=8080

# Fixed UID for plain Docker; OpenShift overrides it with an arbitrary UID
# that is always a member of group 0, hence chgrp 0 + g=u on writable dirs.
RUN useradd --uid 10001 --gid 0 --home-dir /app --no-create-home \
        --shell /usr/sbin/nologin app \
 && mkdir -p /app/index \
 && chgrp -R 0 /app \
 && chmod -R g=u /app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
USER 10001
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT','8080')}/healthz\", timeout=2)"]

# Exec form: uvicorn is PID 1 and receives SIGTERM for graceful shutdown.
CMD ["uvicorn", "trade_assistant.api:app", \
     "--host", "0.0.0.0", "--port", "8080", \
     "--proxy-headers", "--forwarded-allow-ips", "*", \
     "--timeout-graceful-shutdown", "20"]
