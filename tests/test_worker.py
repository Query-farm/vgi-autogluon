"""Tests for the worker's table functions, driven through the VGI lifecycle.

The ML boundary (``_load_predictor`` / the training subprocess spawn) is mocked.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pytest

from vgi_autogluon import registry, worker
from vgi_autogluon.worker import (
    AgDeleteModel,
    AgFeatureImportance,
    AgForecast,
    AgJobs,
    AgLeaderboard,
    AgModels,
    AgPredict,
    AgTrain,
    ForecastArgs,
    JobsArgs,
    ModelVersionArgs,
    NoArgs,
    PredictArgs,
    TrainArgs,
)

from .conftest import run_buffered, run_single_shot

# ---------------------------------------------------------------------------
# helpers to materialise a trained model in the registry
# ---------------------------------------------------------------------------


def _make_model(name, *, predictor="tabular", problem_type="binary", classes=("no", "yes"), quantiles=()):
    version = registry.allocate_version(name)
    registry.predictor_dir(name, version).mkdir(parents=True)
    registry.write_status(name, version, {"status": "succeeded", "predictor": predictor})
    meta = {
        "predictor": predictor,
        "label": "y",
        "problem_type": problem_type,
        "eval_metric": "accuracy",
        "classes": list(classes) if classes else None,
        "best_score": 0.9,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    if quantiles:
        meta["quantile_levels"] = list(quantiles)
    registry.write_meta(name, version, meta)
    return version


class _FakePredictor:
    def __init__(self, classes=("no", "yes")):
        self.classes = classes

    def predict(self, df):
        return pd.Series(["yes"] * len(df))

    def predict_proba(self, df):
        return pd.DataFrame({c: [0.3 if c == "no" else 0.7] * len(df) for c in self.classes})


# ---------------------------------------------------------------------------
# ag_train
# ---------------------------------------------------------------------------


def test_ag_train_allocates_version_writes_config_and_returns_running(monkeypatch):
    spawned = {}
    monkeypatch.setattr(AgTrain, "_spawn_job", staticmethod(lambda cfg, log: spawned.update(cfg=cfg)))

    rows = pa.table({"f1": [1, 2, 3], "y": ["a", "b", "a"]})
    schema, out = run_buffered(AgTrain, TrainArgs(name="churn", label="y", data=None, time_limit=30), rows)

    assert out.num_rows == 1
    rec = out.to_pylist()[0]
    assert rec["model_name"] == "churn"
    assert rec["version"] == 1
    assert rec["status"] == "running"
    assert rec["predictor"] == "tabular"

    # config + status + staged training data landed on disk
    cfg = registry.read_config("churn", 1)
    assert cfg["label"] == "y" and cfg["time_limit"] == 30
    assert cfg["excluded_model_types"] == []
    assert registry.read_status("churn", 1)["status"] == "running"
    assert (registry.version_dir("churn", 1) / registry.TRAIN_PARQUET).is_file()
    assert spawned  # the subprocess was (mock-)spawned


def test_ag_train_rejects_empty_input(monkeypatch):
    monkeypatch.setattr(AgTrain, "_spawn_job", staticmethod(lambda cfg, log: None))
    empty = pa.table({"f1": pa.array([], type=pa.int64()), "y": pa.array([], type=pa.string())})
    with pytest.raises(ValueError, match="no input rows"):
        run_buffered(AgTrain, TrainArgs(name="m", label="y", data=None), empty)


def test_ag_train_parses_excluded_models(monkeypatch):
    monkeypatch.setattr(AgTrain, "_spawn_job", staticmethod(lambda cfg, log: None))
    rows = pa.table({"f1": [1], "y": ["a"]})
    run_buffered(AgTrain, TrainArgs(name="m", label="y", data=None, excluded_models="KNN, NN_TORCH"), rows)
    assert registry.read_config("m", 1)["excluded_model_types"] == ["KNN", "NN_TORCH"]


# ---------------------------------------------------------------------------
# ag_predict
# ---------------------------------------------------------------------------


def test_ag_predict_appends_prediction_column(monkeypatch):
    _make_model("churn")
    monkeypatch.setattr(worker, "_load_predictor", lambda t, p: _FakePredictor())

    rows = pa.table({"age": [20, 30], "income": [1.0, 2.0]})
    schema, out = run_buffered(AgPredict, PredictArgs(name="churn", data=None), rows)

    assert schema.names == ["age", "income", "prediction"]
    assert out.column("prediction").to_pylist() == ["yes", "yes"]
    # input columns preserved
    assert out.column("age").to_pylist() == [20, 30]


def test_ag_predict_include_proba_adds_class_columns(monkeypatch):
    _make_model("churn", classes=("no", "yes"))
    monkeypatch.setattr(worker, "_load_predictor", lambda t, p: _FakePredictor())

    rows = pa.table({"age": [20, 30]})
    schema, out = run_buffered(AgPredict, PredictArgs(name="churn", data=None, include_proba=True), rows)

    assert schema.names == ["age", "prediction", "proba_no", "proba_yes"]
    assert out.column("proba_yes").to_pylist() == [0.7, 0.7]
    assert out.column("proba_no").to_pylist() == [0.3, 0.3]


def test_ag_predict_regression_prediction_is_float(monkeypatch):
    _make_model("price", problem_type="regression", classes=())

    class _Reg:
        def predict(self, df):
            return pd.Series([1.5] * len(df))

    monkeypatch.setattr(worker, "_load_predictor", lambda t, p: _Reg())
    schema, out = run_buffered(AgPredict, PredictArgs(name="price", data=None), pa.table({"x": [1, 2]}))
    assert schema.field("prediction").type == pa.float64()
    assert out.column("prediction").to_pylist() == [1.5, 1.5]


def test_ag_predict_rejects_timeseries_model():
    _make_model("demand", predictor="timeseries", problem_type="timeseries", classes=())
    with pytest.raises(ValueError, match="use ag_forecast"):
        run_buffered(AgPredict, PredictArgs(name="demand", data=None), pa.table({"x": [1]}))


def test_ag_predict_reserved_column_rejected():
    _make_model("churn")
    with pytest.raises(ValueError, match="reserved"):
        run_buffered(AgPredict, PredictArgs(name="churn", data=None), pa.table({"prediction": [1]}))


def test_ag_predict_unknown_model_raises():
    with pytest.raises(ValueError):
        run_buffered(AgPredict, PredictArgs(name="ghost", data=None), pa.table({"x": [1]}))


# ---------------------------------------------------------------------------
# ag_forecast
# ---------------------------------------------------------------------------


def test_ag_forecast_schema_and_rows(monkeypatch):
    version = _make_model("demand", predictor="timeseries", problem_type="timeseries", classes=(), quantiles=[0.1, 0.9])
    registry.write_config("demand", version, {"item_id_column": "item_id", "timestamp_column": "timestamp"})

    forecast_df = pd.DataFrame(
        {
            "item_id": ["A", "A"],
            "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "mean": [10.0, 11.0],
            "0.1": [8.0, 9.0],
            "0.9": [12.0, 13.0],
        }
    )

    class _TS:
        def predict(self, tsdf):
            return forecast_df.set_index(["item_id", "timestamp"])

    fake_ts = type("ts", (), {})()
    fake_ts.TimeSeriesDataFrame = type("TSDF", (), {"from_data_frame": staticmethod(lambda df, **k: df)})
    monkeypatch.setattr(worker, "_require_extra", lambda m, e: fake_ts)
    monkeypatch.setattr(worker, "_load_predictor", lambda t, p: _TS())

    rows = pa.table({"item_id": ["A"], "timestamp": [pd.Timestamp("2025-12-31")], "target": [9.0]})
    schema, out = run_buffered(AgForecast, ForecastArgs(name="demand", data=None), rows)

    assert schema.names == ["item_id", "timestamp", "mean", "q0.1", "q0.9"]
    assert out.column("mean").to_pylist() == [10.0, 11.0]
    assert out.column("q0.9").to_pylist() == [12.0, 13.0]


# ---------------------------------------------------------------------------
# introspection / management
# ---------------------------------------------------------------------------


def test_ag_models_lists_succeeded():
    _make_model("churn")
    _make_model("price", problem_type="regression", classes=())
    schema, out = run_single_shot(AgModels, NoArgs())
    assert set(out.column("model_name").to_pylist()) == {"churn", "price"}


def test_ag_jobs_lists_and_filters():
    _make_model("churn")
    _make_model("price", problem_type="regression", classes=())
    _schema, out = run_single_shot(AgJobs, JobsArgs(name="churn"))
    assert out.column("model_name").to_pylist() == ["churn"]
    assert out.column("status").to_pylist() == ["succeeded"]


def test_ag_leaderboard_reads_parquet():
    version = _make_model("churn")
    lb = pa.table({"model": ["m1", "m2"], "score_val": [0.8, 0.9]})
    import pyarrow.parquet as pq

    pq.write_table(lb, registry.version_dir("churn", version) / registry.LEADERBOARD_PARQUET)

    schema, out = run_single_shot(AgLeaderboard, ModelVersionArgs(name="churn"))
    assert out.column("model").to_pylist() == ["m1", "m2"]
    assert out.column("score_val").to_pylist() == [0.8, 0.9]


def test_ag_leaderboard_missing_artifact_raises():
    _make_model("churn")  # no leaderboard parquet written
    with pytest.raises(ValueError, match="leaderboard"):
        run_single_shot(AgLeaderboard, ModelVersionArgs(name="churn"))


def test_ag_feature_importance_reads_parquet():
    version = _make_model("churn")
    fi = pa.table({"index": ["f1"], "importance": [0.5]})
    import pyarrow.parquet as pq

    pq.write_table(fi, registry.version_dir("churn", version) / registry.FEATURE_IMPORTANCE_PARQUET)
    _schema, out = run_single_shot(AgFeatureImportance, ModelVersionArgs(name="churn"))
    assert out.column("importance").to_pylist() == [0.5]


def test_ag_delete_model_whole_and_version():
    _make_model("churn")
    registry.allocate_version("churn")  # a second, un-succeeded version
    _schema, out = run_single_shot(AgDeleteModel, ModelVersionArgs(name="churn", version=2))
    assert out.to_pylist()[0]["versions_removed"] == 1
    assert registry.list_versions("churn") == [1]

    _schema, out = run_single_shot(AgDeleteModel, ModelVersionArgs(name="churn"))
    assert out.to_pylist()[0]["version"] == -1
    assert registry.list_versions("churn") == []
