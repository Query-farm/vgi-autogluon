"""Tests for the worker's table functions, driven through the VGI lifecycle.

The ML boundary (``_load_predictor`` / ``training._spawn``) is mocked.
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from autogluon_worker import functions, registry, samples, training
from autogluon_worker.functions import (
    AgDeleteModel,
    AgFeatureImportance,
    AgForecast,
    AgJobsSource,
    AgLeaderboard,
    AgModelsSource,
    AgPredict,
    AgSampleData,
    AgTrain,
    ForecastArgs,
    ModelVersionArgs,
    NoArgs,
    PredictArgs,
    SampleArgs,
    TrainArgs,
)

from .conftest import run_buffered, run_single_shot

# The TableInput argument is a placeholder; the harness feeds rows directly.
NO_INPUT: Any = None

# ---------------------------------------------------------------------------
# helpers to materialise a trained model in the registry
# ---------------------------------------------------------------------------


def _make_model(
    name: str,
    *,
    predictor: str = "tabular",
    problem_type: str = "binary",
    classes: tuple[str, ...] = ("no", "yes"),
    quantiles: tuple[float, ...] = (),
) -> int:
    version = registry.allocate_version(name)
    registry.predictor_dir(name, version).mkdir(parents=True)
    registry.write_status(name, version, {"status": "succeeded", "predictor": predictor})
    meta: dict[str, Any] = {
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
    def __init__(self, classes: tuple[str, ...] = ("no", "yes")) -> None:
        self.classes = classes

    def predict(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(["yes"] * len(df))

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: [0.3 if c == "no" else 0.7] * len(df) for c in self.classes})


# ---------------------------------------------------------------------------
# ag_train
# ---------------------------------------------------------------------------


class _FakeProc:
    returncode = 0

    def wait(self) -> int:
        return 0


def _fake_spawn(spawned: dict[str, Any], outcome: dict[str, Any] | None = None) -> Any:
    """A stand-in for training._spawn that records the call and, optionally, the job outcome."""

    def spawn(config_path: Path, log_path: Path) -> _FakeProc:
        spawned["config"] = config_path
        log_path.write_text("fake log")
        if outcome is not None:
            cfg = json.loads(config_path.read_text())
            current = registry.read_status(cfg["name"], cfg["version"])
            registry.write_status(cfg["name"], cfg["version"], {**current, **outcome})
        return _FakeProc()

    return spawn


def test_ag_train_allocates_version_writes_config_and_returns_running(monkeypatch: pytest.MonkeyPatch) -> None:
    spawned: dict[str, Any] = {}
    monkeypatch.setattr(training, "_spawn", _fake_spawn(spawned))

    rows = pa.table({"f1": [1, 2, 3], "y": ["a", "b", "a"]})
    _schema, out = run_buffered(AgTrain, TrainArgs(name="churn", label="y", data=NO_INPUT, time_limit=30), rows)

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


def test_ag_train_rejects_empty_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "_spawn", _fake_spawn({}))
    empty = pa.table({"f1": pa.array([], type=pa.int64()), "y": pa.array([], type=pa.string())})
    with pytest.raises(ValueError, match="no input rows"):
        run_buffered(AgTrain, TrainArgs(name="m", label="y", data=NO_INPUT), empty)


def test_ag_train_parses_model_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "_spawn", _fake_spawn({}))
    rows = pa.table({"f1": [1], "y": ["a"]})
    args = TrainArgs(name="m", label="y", data=NO_INPUT, excluded_models="KNN, NN_TORCH", included_models="GBM")
    run_buffered(AgTrain, args, rows)
    cfg = registry.read_config("m", 1)
    assert cfg["excluded_model_types"] == ["KNN", "NN_TORCH"]
    assert cfg["included_model_types"] == ["GBM"]


def test_ag_train_rejects_missing_label() -> None:
    with pytest.raises(ValueError, match="label column"):
        run_buffered(AgTrain, TrainArgs(name="m", label="nope", data=NO_INPUT), pa.table({"f1": [1]}))


def test_ag_train_wait_returns_final_status(monkeypatch: pytest.MonkeyPatch) -> None:
    outcome = {"status": "succeeded", "best_score": 0.95}
    monkeypatch.setattr(training, "_spawn", _fake_spawn({}, outcome))
    rows = pa.table({"f1": [1, 2], "y": ["a", "b"]})
    _schema, out = run_buffered(AgTrain, TrainArgs(name="m", label="y", data=NO_INPUT, wait=True), rows)
    rec = out.to_pylist()[0]
    assert rec["status"] == "succeeded"
    assert rec["best_score"] == 0.95
    assert rec["error"] is None


def test_ag_train_wait_reports_a_crashed_child(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "_spawn", _fake_spawn({}))  # never records an outcome
    rows = pa.table({"f1": [1, 2], "y": ["a", "b"]})
    _schema, out = run_buffered(AgTrain, TrainArgs(name="m", label="y", data=NO_INPUT, wait=True), rows)
    rec = out.to_pylist()[0]
    assert rec["status"] == "failed"
    assert "fake log" in rec["error"]
    assert registry.read_status("m", 1)["status"] == "failed"


# ---------------------------------------------------------------------------
# ag_predict
# ---------------------------------------------------------------------------


def test_ag_predict_appends_prediction_column(monkeypatch: pytest.MonkeyPatch) -> None:
    _make_model("churn")
    monkeypatch.setattr(functions, "_load_predictor", lambda t, p: _FakePredictor())

    rows = pa.table({"age": [20, 30], "income": [1.0, 2.0]})
    schema, out = run_buffered(AgPredict, PredictArgs(name="churn", data=NO_INPUT), rows)

    assert schema.names == ["age", "income", "prediction"]
    assert out.column("prediction").to_pylist() == ["yes", "yes"]
    # input columns preserved
    assert out.column("age").to_pylist() == [20, 30]


def test_ag_predict_include_proba_adds_class_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    _make_model("churn", classes=("no", "yes"))
    monkeypatch.setattr(functions, "_load_predictor", lambda t, p: _FakePredictor())

    rows = pa.table({"age": [20, 30]})
    schema, out = run_buffered(AgPredict, PredictArgs(name="churn", data=NO_INPUT, include_proba=True), rows)

    assert schema.names == ["age", "prediction", "proba_no", "proba_yes"]
    assert out.column("proba_yes").to_pylist() == [0.7, 0.7]
    assert out.column("proba_no").to_pylist() == [0.3, 0.3]


def test_ag_predict_regression_prediction_is_float(monkeypatch: pytest.MonkeyPatch) -> None:
    _make_model("price", problem_type="regression", classes=())

    class _Reg:
        def predict(self, df: pd.DataFrame) -> pd.Series:
            return pd.Series([1.5] * len(df))

    monkeypatch.setattr(functions, "_load_predictor", lambda t, p: _Reg())
    schema, out = run_buffered(AgPredict, PredictArgs(name="price", data=NO_INPUT), pa.table({"x": [1, 2]}))
    assert schema.field("prediction").type == pa.float64()
    assert out.column("prediction").to_pylist() == [1.5, 1.5]


def test_ag_predict_rejects_timeseries_model() -> None:
    _make_model("demand", predictor="timeseries", problem_type="timeseries", classes=())
    with pytest.raises(ValueError, match="use ag_forecast"):
        run_buffered(AgPredict, PredictArgs(name="demand", data=NO_INPUT), pa.table({"x": [1]}))


def test_ag_predict_reserved_column_rejected() -> None:
    _make_model("churn")
    with pytest.raises(ValueError, match="reserved"):
        run_buffered(AgPredict, PredictArgs(name="churn", data=NO_INPUT), pa.table({"prediction": [1]}))


def test_ag_predict_unknown_model_raises() -> None:
    with pytest.raises(ValueError):
        run_buffered(AgPredict, PredictArgs(name="ghost", data=NO_INPUT), pa.table({"x": [1]}))


# ---------------------------------------------------------------------------
# ag_forecast
# ---------------------------------------------------------------------------


def test_ag_forecast_schema_and_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    version = _make_model("demand", predictor="timeseries", problem_type="timeseries", classes=(), quantiles=(0.1, 0.9))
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
        def predict(self, tsdf: Any) -> pd.DataFrame:
            return forecast_df.set_index(["item_id", "timestamp"])

    fake_ts: Any = types.SimpleNamespace(TimeSeriesDataFrame=types.SimpleNamespace(from_data_frame=lambda df, **k: df))
    monkeypatch.setattr(functions, "_require_extra", lambda m, e: fake_ts)
    monkeypatch.setattr(functions, "_load_predictor", lambda t, p: _TS())

    rows = pa.table({"item_id": ["A"], "timestamp": [pd.Timestamp("2025-12-31")], "target": [9.0]})
    schema, out = run_buffered(AgForecast, ForecastArgs(name="demand", data=NO_INPUT), rows)

    assert schema.names == ["item_id", "timestamp", "mean", "q10", "q90"]
    assert out.column("mean").to_pylist() == [10.0, 11.0]
    assert out.column("q90").to_pylist() == [12.0, 13.0]


# ---------------------------------------------------------------------------
# introspection / management
# ---------------------------------------------------------------------------


def test_ag_models_lists_succeeded() -> None:
    _make_model("churn")
    _make_model("price", problem_type="regression", classes=())
    _schema, out = run_single_shot(AgModelsSource, NoArgs())
    assert set(out.column("model_name").to_pylist()) == {"churn", "price"}


def test_ag_jobs_lists_every_job() -> None:
    _make_model("churn")
    _make_model("price", problem_type="regression", classes=())
    _schema, out = run_single_shot(AgJobsSource, NoArgs())
    assert sorted(str(n) for n in out.column("model_name").to_pylist()) == ["churn", "price"]
    assert out.column("status").to_pylist() == ["succeeded", "succeeded"]


def test_ag_leaderboard_reads_parquet() -> None:
    version = _make_model("churn")
    lb = pa.table({"model": ["m1", "m2"], "score_val": [0.8, 0.9]})
    pq.write_table(lb, registry.version_dir("churn", version) / registry.LEADERBOARD_PARQUET)

    _schema, out = run_single_shot(AgLeaderboard, ModelVersionArgs(name="churn"))
    assert out.column("model").to_pylist() == ["m1", "m2"]
    assert out.column("score_val").to_pylist() == [0.8, 0.9]


def test_ag_leaderboard_missing_artifact_raises() -> None:
    _make_model("churn")  # no leaderboard parquet written
    with pytest.raises(ValueError, match="leaderboard"):
        run_single_shot(AgLeaderboard, ModelVersionArgs(name="churn"))


def test_ag_feature_importance_reads_parquet() -> None:
    version = _make_model("churn")
    fi = pa.table({"feature": ["f1"], "importance": [0.5]})
    pq.write_table(fi, registry.version_dir("churn", version) / registry.FEATURE_IMPORTANCE_PARQUET)
    _schema, out = run_single_shot(AgFeatureImportance, ModelVersionArgs(name="churn"))
    assert out.column("importance").to_pylist() == [0.5]


def test_ag_delete_model_whole_and_version() -> None:
    _make_model("churn")
    registry.allocate_version("churn")  # a second, un-succeeded version
    _schema, out = run_single_shot(AgDeleteModel, ModelVersionArgs(name="churn", version=2))
    assert out.to_pylist()[0]["versions_removed"] == 1
    assert registry.list_versions("churn") == [1]

    _schema, out = run_single_shot(AgDeleteModel, ModelVersionArgs(name="churn"))
    assert out.to_pylist()[0]["version"] == -1
    assert registry.list_versions("churn") == []


# ---------------------------------------------------------------------------
# sample data + demo models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("dataset", "rows"), [("iris", 150), ("diabetes", 442), ("demand", 270)])
def test_ag_sample_data(dataset: str, rows: int) -> None:
    schema, out = run_single_shot(AgSampleData, SampleArgs(dataset=dataset))
    assert out.num_rows == rows
    assert out.schema.equals(samples.SCHEMAS[dataset])
    assert schema == samples.SCHEMAS[dataset]


def test_iris_species_balanced() -> None:
    counts = pd.Series(samples.load("iris").column("species").to_pylist()).value_counts().to_dict()
    assert counts == {"setosa": 50, "versicolor": 50, "virginica": 50}


def test_demo_model_trains_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_start(name: str, table: pa.Table, opts: training.TrainOptions, *, wait: bool) -> dict[str, Any]:
        calls.append(name)
        assert wait and opts.label == "species" and table.num_rows == 150
        _make_model(name, problem_type="multiclass", classes=("setosa", "versicolor", "virginica"))
        return {"status": "succeeded"}

    monkeypatch.setattr(training, "start_training", fake_start)
    monkeypatch.setattr(
        functions, "_load_predictor", lambda t, p: _FakePredictor(("setosa", "versicolor", "virginica"))
    )
    rows = samples.load("iris").drop_columns(["species"])
    schema, _out = run_buffered(AgPredict, PredictArgs(name="iris_demo", data=NO_INPUT, include_proba=True), rows)
    assert schema.names[-3:] == ["proba_setosa", "proba_versicolor", "proba_virginica"]
    run_buffered(AgPredict, PredictArgs(name="iris_demo", data=NO_INPUT), rows)
    assert calls == ["iris_demo"]


def test_demo_model_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "start_training", lambda *a, **k: {"status": "failed", "error": "no extra"})
    with pytest.raises(RuntimeError, match="no extra"):
        training.ensure_demo_model("demand_demo")


def test_non_demo_names_are_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "start_training", lambda *a, **k: pytest.fail("must not train"))
    training.ensure_demo_model("churn")


def test_quantile_column_names() -> None:
    assert [functions.quantile_column(q) for q in (0.1, 0.5, 0.9)] == ["q10", "q50", "q90"]
