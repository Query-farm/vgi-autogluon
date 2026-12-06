# syntax=docker/dockerfile:1
# One image, both transports:
#   (Orchard hosted mode, VGI_ORCHARD_HOSTED=1, runs the HTTP default and refuses stdio.
#   The health check uses HEAD /health: hosted mode leaves only that open without a Pass.)
#   docker run -p 8000:8000 -v ag_models:/data IMAGE   -> HTTP on $PORT (default 8000; GET /health)
#   docker run -i IMAGE stdio                          -> stdio worker, for DuckDB on the same host
#
# AutoGluon 1.6 supports Python up to 3.13. The image installs the locked environment with
# the timeseries extra; torch comes from the CPU-only wheel index (see pyproject.toml), which
# keeps the image near 2 GB instead of pulling several GB of CUDA libraries.
FROM python:3.13-slim

ARG VERSION=0.0.0
ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.title="vgi-autogluon-worker" \
      org.opencontainers.image.description="Train, score and forecast with AutoGluon AutoML from DuckDB SQL" \
      org.opencontainers.image.source="https://github.com/Query-farm/vgi-autogluon" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.licenses="0BSD"

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PORT=8000 \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    AG_MODEL_BASE=/data/models
WORKDIR /app

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
# Bundled test suites and C++ headers are never used at runtime; dropping them saves ~250 MB.
RUN uv sync --locked --no-dev --no-editable --extra timeseries --no-cache && rm /usr/local/bin/uv \
    && find /opt/venv/lib -type d -name tests -prune -exec rm -rf {} + \
    && rm -rf /opt/venv/lib/python3.13/site-packages/torch/include

# Run as an unprivileged user. Models and job state live in /data/models: mount a volume
# at /data so they survive restarts (training runs in detached child processes that
# write there too).
RUN useradd --create-home --uid 10001 worker && mkdir -p /data/models && chown -R worker /data
USER worker
VOLUME ["/data"]

COPY --chmod=0755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import os,urllib.request as u;u.urlopen(u.Request(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health',method='HEAD'),timeout=2)"
ENTRYPOINT ["docker-entrypoint.sh"]
