# Changelog

## 0.1.0 (unreleased)

First release, rebuilt on the VGI starter template (vgi-starter-python 1.4.1).

- AutoGluon 1.6 training, prediction and forecasting from DuckDB SQL: `ag_train`,
  `ag_predict`, `ag_forecast`, `ag_leaderboard`, `ag_feature_importance`,
  `ag_delete_model`, and the `ag_jobs` / `ag_models` tables.
- `ag_train(..., wait := true)` trains synchronously; `included_models :=` restricts the
  model types (`'RF,XT'` for quick fits). The result row now carries `best_score` and
  `error`.
- `ag_sample_data('iris' | 'diabetes' | 'demand')` and three demo models (`iris_demo`,
  `diabetes_demo`, `demand_demo`) that train themselves on first use.
- Forecast quantile columns are named `q10` ... `q90`; feature importances have a
  `feature` column.
- Models default to a per-user data directory instead of `./ag_models`.
- Base install is tabular with LightGBM, CatBoost and XGBoost (no torch); the
  `timeseries` extra adds forecasting with CPU-only torch on Linux.
- Runs on Python 3.13 (AutoGluon 1.6 does not support 3.14 yet).
- Docker image (`ghcr.io/query-farm/vgi-autogluon-worker`) with the timeseries extra;
  models in `/data/models`.
- Full Orchard metadata (vgi-lint 100/100 at `fail_on = "info"`, examples executed),
  agent test tasks, SQL tests over stdio, launch and HTTP.

Targets: vgi-python 0.55 · VGI protocol 3.4 · Haybarn 2.0.1rc3 · vgi-lint-check 2.x (unpinned)
