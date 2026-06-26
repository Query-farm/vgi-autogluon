# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project Overview

`vgi-autogluon` is a [VGI](https://query.farm) worker that exposes
[AutoGluon](https://auto.gluon.ai) AutoML — **training, prediction, forecasting,
and model introspection** — as DuckDB SQL table functions over the VGI protocol
(Apache Arrow IPC). It mirrors the structure of the sibling `vgi-trains-python-fly`
worker.

## Development Setup

The `.venv` is created with `uv`. **AutoGluon is multi-GB and is NOT required to
develop or test the worker** — the test suite mocks the ML boundary. To set up a
dev/test venv without AutoGluon (the framework pins `vgi-rpc` to a version the
local checkout may not match, so install `--no-deps` like the Dockerfile):

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --no-deps -e ../vgi-rpc -e ../vgi-python -e .
uv pip install --python .venv/bin/python pyarrow pandas pytest ruff typer msgspec httpx docstring_parser platformdirs
```

Commands:

```bash
.venv/bin/python -m pytest                       # 37 mocked tests, <1s
.venv/bin/python -m ruff check vgi_autogluon tests
.venv/bin/python -m ruff format vgi_autogluon tests
```

## Architecture

```
vgi_autogluon/
  registry.py    # filesystem model registry + job state. NO ML imports.
  train_job.py   # detached per-job training subprocess. Lazy ML imports.
  worker.py      # the VGI worker + table functions.
serve.py         # HTTP entrypoint (forces --http).
```

### The two-process model (the key design decision)

Training is long-running and CPU/RAM-heavy, but VGI functions are read-only
`SELECT`s. So `ag_train` is **asynchronous**:

1. `ag_train(...)` stages its input rows to `train.parquet`, writes a
   `config.json`, allocates a new version, **spawns a detached subprocess**
   (`python -m vgi_autogluon.train_job <config.json>`, `start_new_session=True`),
   and immediately returns one row `(job_id, model_name, version, status='running')`.
2. The subprocess fits the model and writes `status.json` (`running` →
   `succeeded`/`failed`+traceback), `meta.json`, `leaderboard.parquet`,
   `feature_importance.parquet`.
3. The caller polls `ag_jobs` / `ag_leaderboard`.

**The worker and the training subprocess share NO in-process state — the
filesystem is the entire IPC channel.** This isolates training crashes/OOM from
the serving process.

Because background jobs must outlive the request, **the worker must run in the
long-lived HTTP transport** (`serve.py`), not stdio (where DuckDB kills the
worker when the query ends).

### Python version split (important)

`vgi` requires Python **≥3.13**; AutoGluon currently targets **3.9–3.12**. They
may not coexist in one interpreter. Because training is a subprocess, set
**`AG_TRAIN_PYTHON`** to a Python that has AutoGluon installed; the serving
worker can run on 3.13+. The predict/forecast path imports AutoGluon
*in-process*, so the worker's own interpreter still needs AutoGluon available
for inference — verify the chosen AutoGluon release supports your worker Python,
or split inference out too if that becomes a problem.

### Filesystem registry (`registry.py`)

Models live under `AG_MODEL_BASE` (default `./ag_models`):

```
<base>/<name>/<version>/    # version = v00001, v00002, … never overwritten
    predictor/              # the AutoGluon predictor dir
    train.parquet config.json status.json meta.json
    leaderboard.parquet feature_importance.parquet
```

- `allocate_version` claims the next free integer via `mkdir` (no `exist_ok`),
  so concurrent trains of one name get distinct versions — **no overwrite**.
- `resolve_version(name)` → latest **succeeded** version (predict default).
- Model names are confined to `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` (no `/`, no
  `..`) — single-tenant trust, but path-escape is still rejected.

### VGI function patterns

- **`ag_train` / `ag_predict` / `ag_forecast`** subclass `_BufferedIO`
  (`TableBufferingFunction`, Sink→Combine→Source). Sink stages every input batch;
  `combine` does the work (train-spawn or load+predict) and stages the result;
  Source drains it. Invoked as `func('name', (SELECT …), opt := …)` — the
  positional `TableInput` arg is the input subquery.
- **`ag_jobs` / `ag_models` / `ag_leaderboard` / `ag_feature_importance` /
  `ag_delete_model`** subclass `_SingleShotTable` (`TableFunctionGenerator`):
  build one small Arrow table, emit, finish. `ag_jobs`/`ag_models` are also
  registered as catalog **tables** so `SELECT * FROM ag.main.ag_models` works.
- Output schema is resolved at **bind** time: `ag_predict` reads the input schema
  + `meta.json` (problem type, class list) to decide the `prediction` column type
  and any `proba_<class>` columns. `ag_leaderboard`/`ag_feature_importance` read
  the parquet's schema directly.
- `prediction` is `VARCHAR` for classification (the class label) and `DOUBLE`
  for regression/quantile.

### Predictor cache

`worker._load_predictor` keeps a small LRU (`_PRED_CACHE`, cap 4) of loaded
predictors so repeated `ag_predict` calls in a long-lived server don't reload
from disk each time. Cleared between tests via the `model_base` fixture.

## Testing

Tests mock the ML boundary, so AutoGluon is never imported:

- `tests/test_registry.py` — versioning, name validation, resolve/list/delete.
- `tests/test_train_job.py` — runs `train_job._run` against a fake
  `autogluon.tabular` injected into `sys.modules`; asserts status/meta/parquets.
- `tests/test_worker.py` — drives the full bind→sink→combine→source lifecycle
  via `conftest.run_buffered` / `run_single_shot` with a `FakeStorage` and a
  monkeypatched `_load_predictor`.

When adding a function, exercise it through these harnesses; don't reach for the
RPC transport unless you're testing transport behavior.

## Deployment

- `Dockerfile` builds vendored `vgi`/`vgi-rpc` wheels then installs
  `autogluon.tabular[all]`. The image is large; cold starts are slow.
- `make vendor-sync` copies the framework sources into `vendor/` (gitignored)
  before a Docker build.
- `fly.toml` mounts a volume at `/data` for `AG_MODEL_BASE`, disables
  `auto_stop_machines` (would kill in-flight training subprocesses), and sizes
  the VM for fits.

### ATTACH

```sql
ATTACH 'autogluon' AS ag (TYPE vgi, LOCATION 'http://localhost:8000');
SELECT * FROM ag.main.ag_train('churn', 'churned', (SELECT * FROM customers));
SELECT * FROM ag.main.ag_jobs(name := 'churn');
SELECT * FROM ag.main.ag_predict('churn', (SELECT * FROM new_customers), include_proba := true);
```

## Environment Variables

- `AG_MODEL_BASE` — registry root (default `./ag_models`). Back it with a
  persistent, shared volume in production.
- `AG_TRAIN_PYTHON` — interpreter for the training subprocess (default the
  worker's own `sys.executable`). Point at an AutoGluon-capable Python.
- `VGI_SIGNING_KEY` (HTTP serving), `VGI_HTTP_PORT`/`PORT`, `VGI_HTTP_HOST`,
  `VGI_HTTP_CORS_ORIGINS`.
- `VGI_AUTOGLUON_GIT_COMMIT` — surfaced as the catalog implementation version.

## Scope / Status

Implemented and tested (mocked): full Tabular lifecycle + introspection +
management; TimeSeries (`ag_forecast`) and MultiModal wired through the same
train/predict dispatch. **Not yet validated against a real AutoGluon install** —
the ML calls (`TabularPredictor.fit/predict/predict_proba`, `TimeSeriesPredictor`,
`MultiModalPredictor`) are exercised only via mocks. First real run: install an
extra, train a small model, and confirm the predictor APIs match.

## Known Follow-ups

- Real end-to-end run against installed AutoGluon (tabular first).
- MultiModal image inputs: AutoGluon expects file paths/URIs in a column; the
  worker passes columns through as-is, so paths must be resolvable by the worker.
- No job cancellation / GC of old versions yet (`ag_delete_model` is manual).
- Concurrency: nothing caps simultaneous training subprocesses — a burst of
  `ag_train` calls can oversubscribe CPU/RAM.
