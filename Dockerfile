# Sentinel: API + dashboard in one container. No secrets are baked in: keys come from the environment at run time.

# --- Stage 1: build the static dashboard ---------------------------------------------------------
FROM node:22-bookworm-slim AS web
WORKDIR /web
ENV NEXT_TELEMETRY_DISABLED=1
COPY web/package.json web/package-lock.json ./
RUN npm ci --ignore-scripts
COPY web/ ./
RUN npm run build

# --- Stage 2: the application ---------------------------------------------------------------------
FROM python:3.12-slim AS app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    CREWAI_DISABLE_TELEMETRY=true \
    OTEL_SDK_DISABLED=true
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# CPU-only torch first (the default Linux wheel pulls GPU libraries), then the pinned lock file without
# the Windows-only packages it records.
COPY requirements.lock ./
RUN pip install --timeout 120 --retries 10 torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && grep -v -i -E '^(pywin32|colorama|torch)==' requirements.lock > /tmp/lock.txt \
 && pip install --timeout 120 --retries 10 -r /tmp/lock.txt

# The embedding model is downloaded once, at build time, so the container starts without network access.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"
ENV HF_HUB_OFFLINE=1

COPY src/ src/
COPY app/ app/
COPY mcp_server/ mcp_server/
COPY kb/ kb/
COPY eval/scenarios.csv eval/scenarios.csv
COPY config.yaml system_telemetry.db docker-entrypoint.sh ./
COPY --from=web /web/out web/out

RUN useradd --create-home --uid 10001 sentinel \
 && mkdir -p artifacts && chown -R sentinel:sentinel artifacts \
 && chmod +x docker-entrypoint.sh
USER sentinel

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=240s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5).status == 200 else 1)"
ENTRYPOINT ["./docker-entrypoint.sh"]
