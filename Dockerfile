# AutoGluon pulls in a large scientific stack (pandas, scikit-learn, torch via
# the tabular[all] extra). The image is intentionally big; cold starts are slow.
# Keep TimeSeries/MultiModal out of the default build (install extras for those).
FROM python:3.12-slim AS builder

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY vendor/vgi-rpc /app/vendor/vgi-rpc
COPY vendor/vgi-python /app/vendor/vgi-python

# Strip the local file:// pin on vgi-rpc so the vgi wheel resolves it normally.
RUN sed -i 's|"vgi-rpc @ file://[^"]*"|"vgi-rpc"|' /app/vendor/vgi-python/pyproject.toml \
    && pip wheel --no-deps --wheel-dir /wheels "/app/vendor/vgi-rpc" \
    && pip wheel --no-deps --wheel-dir /wheels "/app/vendor/vgi-python"

FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
# Where trained models + job state live. Mount a volume here in production.
ENV AG_MODEL_BASE=/data/models

COPY --from=builder /wheels /wheels

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && VGI_RPC_WHL=$(ls /wheels/vgi_rpc-*.whl) \
    && VGI_WHL=$(ls /wheels/vgi-*.whl) \
    && pip install --no-cache-dir "${VGI_RPC_WHL}[http,oauth,sentry]" "${VGI_WHL}" authlib \
    && pip install --no-cache-dir "autogluon.tabular[all]>=1.2" pandas pyarrow \
    && rm -rf /wheels

COPY vgi_autogluon /app/vgi_autogluon
COPY serve.py /app/serve.py

ARG GIT_COMMIT=unknown
ENV VGI_AUTOGLUON_GIT_COMMIT=${GIT_COMMIT}

EXPOSE 8000
CMD ["sh", "-c", "mkdir -p ${AG_MODEL_BASE} && python /app/serve.py --host 0.0.0.0 --port ${PORT:-8000}"]
