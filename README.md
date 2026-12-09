<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Train, Score And Forecast With AutoGluon AutoML In DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-autogluon/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-autogluon/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-autogluon/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-autogluon?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/autogluon/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-0BSD-blue" alt="License: 0BSD"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-autogluon</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a> · powered by <a href="https://auto.gluon.ai">AutoGluon</a></p>

[AutoGluon](https://auto.gluon.ai) machine learning as SQL. Point `ag_train` at any query
and a label column and AutoGluon fits and ensembles a classifier, regressor or
time-series forecaster; `ag_predict` and `ag_forecast` then apply it to other rows.
Training runs in a background process and every run is a new, numbered model version.
Leaderboards, feature importances and the job history are ordinary tables. Three demo
models (`iris_demo`, `diabetes_demo`, `demand_demo`) train themselves on first use from
built-in sample data, so every example below runs on a fresh install.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/autogluon/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'autogluon' AS autogluon (
  TYPE vgi,
  LOCATION 'uvx --python 3.13 --from git+https://github.com/Query-farm/vgi-autogluon@v0.1.0 vgi-autogluon-worker'
);

-- Confusion counts of the iris demo model (it trains itself on first use)
SELECT species, prediction, count(*) AS rows
FROM autogluon.main.ag_predict('iris_demo',
                               (SELECT * FROM autogluon.main.ag_sample_data('iris')))
GROUP BY ALL
ORDER BY species, prediction;

-- Train your own model and wait for it (drop wait := true to train in the background)
SELECT model_name, version, status, best_score
FROM autogluon.main.ag_train('iris_quick', 'species',
                             (SELECT * FROM autogluon.main.ag_sample_data('iris')),
                             included_models := 'RF,XT', time_limit := 30, wait := true);

-- Which measurements drive the model
SELECT feature, round(importance, 3) AS importance
FROM autogluon.main.ag_feature_importance('iris_quick')
ORDER BY importance DESC;
```

Swap `ag_sample_data(...)` for any query over your own tables. The first query of a
session installs AutoGluon and can take a minute.

## How it works

- **Training is asynchronous.** `ag_train` stages its input rows, allocates a new model
  version and starts a separate training process, then returns the job at once
  (`status = 'running'`). Poll `SELECT * FROM autogluon.main.ag_jobs` until it is
  `succeeded`, or pass `wait := true` for small jobs. A fit that crashes or runs out of
  memory can't take the worker down.
- **Models are versioned and never overwritten.** `ag_predict`, `ag_forecast`,
  `ag_leaderboard` and `ag_feature_importance` use the latest succeeded version unless you
  pass `version := n`. `ag_delete_model` removes versions.
- **Models live on the worker's disk**, under `AG_MODEL_BASE` (default
  `~/.local/share/vgi-autogluon/models`, or `%LOCALAPPDATA%\vgi-autogluon\models` on
  Windows; `/data/models` in the Docker image, so mount a volume at `/data`).
- **Forecasting** (`ag_forecast`, `demand_demo`) needs the `timeseries` extra, which adds
  torch. The Docker image includes it; with uvx use `--python 3.13`
  `--from 'vgi-autogluon-worker[timeseries] @ git+https://github.com/Query-farm/vgi-autogluon@v0.1.0'`.
- AutoGluon 1.6 supports Python up to 3.13, so the worker runs on Python 3.13. Keep the
  `--python 3.13`: uv does not enforce the upper Python bound and would otherwise pick a
  newer Python, and a model can only be loaded by the Python version that trained it.

| Environment variable | Purpose |
|---|---|
| `AG_MODEL_BASE` | Where models and job state are stored |
| `AG_TRAIN_PYTHON` | Interpreter for the training process (default: the worker's own) |

## Documentation

- **[Orchard: Train, Score And Forecast With AutoGluon AutoML In DuckDB](https://query.farm/products/orchard/connectors/autogluon/)**: every function and table, with examples you can run, and setup for each way to run the worker (uvx, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/autogluon/#catalog): the full list of functions and tables with their arguments and columns.
- [Notebook: a score is not a review decision](notebooks/README.md): train, score and compare review thresholds with SQL.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```bash
make check       # ruff, mypy, pydoclint, unit tests, SQL tests over stdio/launch/http, vgi-lint
make test-unit   # pytest (AutoGluon mocked)
make test-sql    # SQL tests through haybarn-unittest (trains small real models)
make run-http    # serve over HTTP on port 8000
make lint-ai     # agent assessment: an agent solves vgi-agent-tests.yaml from the metadata
```

## Support

Open an issue at https://github.com/Query-farm/vgi-autogluon/issues.

## License

0BSD, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm). AutoGluon is
Apache-2.0 licensed by its authors.

Copyright 2026 Query Farm LLC - https://query.farm
