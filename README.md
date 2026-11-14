# vgi-autogluon

A [VGI](https://query.farm) worker that exposes [AutoGluon](https://auto.gluon.ai)
AutoML — training, prediction, forecasting, and model introspection — as DuckDB
SQL table functions.

```sql
ATTACH 'autogluon' AS ag (TYPE vgi, LOCATION 'http://localhost:8000');

-- Train a classifier from a query (async; returns a job id immediately)
SELECT * FROM ag.main.ag_train('churn', 'churned', (SELECT * FROM customers));

-- Watch the job
SELECT * FROM ag.main.ag_jobs(name := 'churn');

-- Once succeeded, inspect and score
SELECT * FROM ag.main.ag_leaderboard('churn');
SELECT * FROM ag.main.ag_predict('churn', (SELECT * FROM new_customers), include_proba := true);
```

## Functions

| Function | Purpose |
|---|---|
| `ag_train(name, label, <rows>, …)` | Train a model (async); returns a `job_id` |
| `ag_predict(name, <rows>, version:=, include_proba:=)` | Score rows → input columns + `prediction` (+ `proba_<class>`) |
| `ag_forecast(name, <rows>, version:=)` | Time-series forecast → `item_id, timestamp, mean, q…` |
| `ag_jobs(name:=)` | Training jobs and status |
| `ag_models()` | Registered models |
| `ag_leaderboard(name, version:=)` | Per-model validation scores |
| `ag_feature_importance(name, version:=)` | Feature importances |
| `ag_delete_model(name, version:=)` | Remove a version (or whole model) |

## Layout

- `vgi_autogluon/registry.py` — filesystem model registry + job state (no ML deps)
- `vgi_autogluon/train_job.py` — detached per-job training subprocess (lazy ML imports)
- `vgi_autogluon/worker.py` — the VGI worker and table functions
- `serve.py` — HTTP entrypoint

See `CLAUDE.md` for architecture, deployment, and development details.

## How it works

- **Training is asynchronous.** `ag_train` stages its input rows, allocates a new
  model version, **spawns a detached subprocess** to do the fit, and returns a
  `job_id` immediately. Poll `ag_jobs` / `ag_leaderboard` for results. The
  worker and the training process share only the filesystem, so a fit that
  crashes or OOMs can't take down the server.
- **Background jobs need the HTTP transport.** Run via `serve.py` (long-lived),
  not stdio — in stdio mode the worker is killed when the query ends, orphaning
  the job.
- **Models are versioned and never overwritten.** Each `ag_train` of a name
  creates a new `vNNNNN`; `ag_predict` defaults to the latest *succeeded*
  version (override with `version :=`).

## Packaging

Base install is **tabular-only** (CPU). TimeSeries / MultiModal are opt-in:

```bash
uv sync                       # tabular
uv sync --extra timeseries    # + forecasting
uv sync --extra all           # everything
```

> **Python version.** `vgi` requires Python **≥3.13**, while AutoGluon currently
> targets **3.9–3.12**. Training runs in a subprocess, so set **`AG_TRAIN_PYTHON`**
> to an AutoGluon-capable interpreter and run the worker on 3.13+. Inference
> imports AutoGluon in-process, so the worker's own environment must also have a
> compatible AutoGluon. See `CLAUDE.md` for the full picture.

To develop/test **without** the multi-GB AutoGluon install (the suite mocks the
ML boundary), see the dev-venv steps in `CLAUDE.md`.

## Configuration

| Env var | Purpose |
|---|---|
| `AG_MODEL_BASE` | Registry root (default `./ag_models`); back with a persistent, shared volume in production |
| `AG_TRAIN_PYTHON` | Interpreter for the training subprocess (default: the worker's `sys.executable`) |
| `VGI_SIGNING_KEY` | Required for HTTP serving |
| `PORT` / `VGI_HTTP_PORT`, `VGI_HTTP_HOST`, `VGI_HTTP_CORS_ORIGINS` | HTTP server binding |
| `VGI_AUTOGLUON_GIT_COMMIT` | Reported as the catalog implementation version |

Run locally: `make serve` (or `python serve.py --host 0.0.0.0 --port 8000`).

## Status

Full Tabular lifecycle + introspection + management is implemented and tested
(with the ML boundary mocked). TimeSeries (`ag_forecast`) and MultiModal are
wired through the same dispatch but **not yet validated against a real AutoGluon
install** — the first real run is install an extra, train a small model, and
confirm predictions.

## Executed notebook

[Train, score and compare review thresholds with SQL](notebooks/README.md) using a portable worker and a disposable synthetic fixture.
