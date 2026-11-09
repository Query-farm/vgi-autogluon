"""VGI worker exposing AutoGluon AutoML as DuckDB SQL table functions.

Functions (schema ``main``)
---------------------------
- ``ag_train(name, label, <rows>, predictor:=, problem_type:=, eval_metric:=,
  presets:=, time_limit:=, excluded_models:=, prediction_length:=,
  item_id_column:=, timestamp_column:=)`` — stage rows, spawn a detached
  training subprocess, return one ``(job_id, model_name, version, status)`` row
  immediately (async; poll ``ag_jobs``).
- ``ag_predict(name, <rows>, version:=, include_proba:=)`` — score rows with a
  trained tabular/multimodal model; emits input columns + ``prediction`` (+ one
  ``proba_<class>`` column per class when ``include_proba``).
- ``ag_forecast(name, <rows>, version:=)`` — TimeSeries forecast: per item_id ×
  horizon, ``mean`` + quantile columns.
- ``ag_jobs(name:=)`` / ``ag_models()`` — introspect training jobs / registered
  models.
- ``ag_leaderboard(name, version:=)`` / ``ag_feature_importance(name, version:=)``
  — per-model scores / feature importances from the last fit.
- ``ag_delete_model(name, version:=)`` — remove a version (or whole model).

Storage is the filesystem registry in :mod:`vgi_autogluon.registry`; the only
heavy ML imports happen lazily in the predict path and in the training
subprocess. See ``CLAUDE.md`` for the full architecture.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import uuid
from collections import OrderedDict
from typing import Annotated, Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
from vgi import Worker
from vgi.arguments import Arg, TableInput
from vgi.catalog import Catalog, ReadOnlyCatalogInterface, Schema, Table
from vgi.invocation import BindResponse
from vgi.metadata import FunctionExample
from vgi.table_buffering_function import TableBufferingFunction, TableBufferingParams
from vgi.table_function import (
    BindParams,
    ProcessParams,
    TableFunctionGenerator,
    init_single_worker,
)
from vgi_rpc import ArrowSerializableDataclass
from vgi_rpc.rpc import OutputCollector

from vgi_autogluon import registry

DATA_VERSION = "0.1.0"
IMPLEMENTATION_VERSION = os.environ.get("VGI_AUTOGLUON_GIT_COMMIT") or "dev"

OUT_BATCH_ROWS = 65536
_NS_IN = b"in"  # staged input batches (Sink -> Combine)
_NS_OUT = b"out"  # staged result rows  (Combine -> Source)

_PREDICTOR_CHOICES = ("tabular", "timeseries", "multimodal")


# ---------------------------------------------------------------------------
# Arrow IPC helpers
# ---------------------------------------------------------------------------


def _batch_to_ipc(batch: pa.RecordBatch) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue().to_pybytes()


def _batch_from_ipc(value: bytes) -> pa.RecordBatch:
    return pa.ipc.open_stream(value).read_next_batch()


def _field(name: str, type: pa.DataType, comment: str, *, nullable: bool = True) -> pa.Field:
    """Build a ``pa.Field`` carrying a column comment (surfaced by DuckDB DESCRIBE)."""
    return pa.field(name, type, nullable=nullable, metadata={b"comment": comment.encode()})


def _opt(value: str) -> str | None:
    """Map an empty-string sentinel default to ``None`` (DuckDB has no NULL default)."""
    return value or None


# ---------------------------------------------------------------------------
# Lazy predictor loading (LRU-cached for a long-lived server)
# ---------------------------------------------------------------------------

_PRED_CACHE: OrderedDict[str, Any] = OrderedDict()
_PRED_CACHE_MAX = 4


def _require_extra(module: str, extra: str) -> Any:
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        raise RuntimeError(
            f"predictor needs the '{extra}' extra; install with: pip install 'vgi-autogluon[{extra}]'"
        ) from exc


def _load_predictor(predictor_type: str, pdir: str) -> Any:
    """Load (and cache) an AutoGluon predictor of the given type."""
    key = f"{predictor_type}:{pdir}"
    cached = _PRED_CACHE.get(key)
    if cached is not None:
        _PRED_CACHE.move_to_end(key)
        return cached

    if predictor_type == "tabular":
        from autogluon.tabular import TabularPredictor

        predictor = TabularPredictor.load(pdir)
    elif predictor_type == "multimodal":
        predictor = _require_extra("autogluon.multimodal", "multimodal").MultiModalPredictor.load(pdir)
    elif predictor_type == "timeseries":
        predictor = _require_extra("autogluon.timeseries", "timeseries").TimeSeriesPredictor.load(pdir)
    else:
        raise ValueError(f"unknown predictor type {predictor_type!r}")

    _PRED_CACHE[key] = predictor
    if len(_PRED_CACHE) > _PRED_CACHE_MAX:
        _PRED_CACHE.popitem(last=False)
    return predictor


# ---------------------------------------------------------------------------
# Shared Sink/Source plumbing for table-in/table-out functions
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _DrainState(ArrowSerializableDataclass):
    """Cursor over the staged output log, advanced one batch per finalize tick."""

    after_id: int = -1


def _stage_table(storage: Any, table: pa.Table) -> None:
    """Stage an in-memory result table into the execution-scoped output log."""
    for batch in table.to_batches(max_chunksize=OUT_BATCH_ROWS):
        storage.state_append(_NS_OUT, b"", _batch_to_ipc(batch))


class _BufferedIO[TArgs](TableBufferingFunction[TArgs, _DrainState]):
    """Base: stage every input batch (Sink), drain staged results (Source).

    Subclasses implement ``on_bind`` (output schema) and ``combine`` (the work:
    read the full input via ``_read_input``, then ``_stage_table`` the result).
    """

    @classmethod
    def process(cls, batch: pa.RecordBatch, params: TableBufferingParams[TArgs]) -> bytes:
        params.storage.state_append(_NS_IN, b"", _batch_to_ipc(batch))
        return params.execution_id

    @classmethod
    def _read_input(cls, params: TableBufferingParams[TArgs]) -> pa.Table:
        """Reassemble this call's full input table from the staging log."""
        staged = params.storage.state_log_scan(_NS_IN, b"", after_id=-1, limit=None)
        batches = [_batch_from_ipc(value) for _id, value in staged]
        return pa.Table.from_batches(batches) if batches else pa.table({})

    @classmethod
    def initial_finalize_state(cls, finalize_state_id: bytes, params: TableBufferingParams[TArgs]) -> _DrainState:
        return _DrainState(after_id=-1)

    @classmethod
    def finalize(
        cls,
        params: TableBufferingParams[TArgs],
        finalize_state_id: bytes,
        state: _DrainState,
        out: OutputCollector,
    ) -> None:
        rows = params.storage.state_log_scan(_NS_OUT, b"", after_id=state.after_id, limit=1)
        if not rows:
            out.finish()
            return
        log_id, value = rows[0]
        out.emit(_batch_from_ipc(value))
        state.after_id = log_id


# ---------------------------------------------------------------------------
# ag_train
# ---------------------------------------------------------------------------

_TRAIN_SCHEMA = pa.schema(
    [
        _field("job_id", pa.string(), "Unique id for this training job; poll ag_jobs with it.", nullable=False),
        _field("model_name", pa.string(), "The model name being trained.", nullable=False),
        _field("version", pa.int32(), "Version integer allocated for this training run.", nullable=False),
        _field("predictor", pa.string(), "Predictor family: tabular, timeseries, or multimodal.", nullable=False),
        _field(
            "status", pa.string(), "Initial status ('running'); training continues in the background.", nullable=False
        ),
    ]
)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class TrainArgs:
    """Arguments for ``ag_train``."""

    name: Annotated[str, Arg(0, doc="Model name to train into (a new version is created each call)")]
    label: Annotated[str, Arg(1, doc="Name of the target/label column to predict")]
    data: Annotated[TableInput, Arg(2, doc="Training rows (any table expression)")]
    predictor: Annotated[
        str, Arg("predictor", default="tabular", choices=_PREDICTOR_CHOICES, doc="Predictor family")
    ] = "tabular"
    problem_type: Annotated[
        str, Arg("problem_type", default="", doc="binary|multiclass|regression|quantile (empty = infer)")
    ] = ""
    eval_metric: Annotated[str, Arg("eval_metric", default="", doc="Evaluation metric (empty = AutoGluon default)")] = (
        ""
    )
    presets: Annotated[
        str, Arg("presets", default="medium_quality", doc="AutoGluon quality preset (e.g. best_quality)")
    ] = "medium_quality"
    time_limit: Annotated[int, Arg("time_limit", default=60, ge=1, doc="Training time budget in seconds")] = 60
    excluded_models: Annotated[
        str, Arg("excluded_models", default="", doc="Comma-separated model types to exclude (e.g. 'KNN,NN_TORCH')")
    ] = ""
    prediction_length: Annotated[
        int, Arg("prediction_length", default=1, ge=1, doc="TimeSeries forecast horizon (timeseries only)")
    ] = 1
    item_id_column: Annotated[
        str, Arg("item_id_column", default="item_id", doc="TimeSeries series id column (timeseries only)")
    ] = "item_id"
    timestamp_column: Annotated[
        str, Arg("timestamp_column", default="timestamp", doc="TimeSeries timestamp column (timeseries only)")
    ] = "timestamp"


class AgTrain(_BufferedIO[TrainArgs]):
    """Train an AutoGluon model from SQL rows; returns a job id (async).

    A new version is allocated for ``name`` on every call (no overwrite). The
    fit runs in a detached subprocess; poll ``ag_jobs`` / ``ag_leaderboard`` for
    results.
    """

    class Meta:
        """Function metadata."""

        name = "ag_train"
        description = "Train an AutoGluon model from SQL rows (async); returns a job id"
        categories = ["ml", "automl", "training"]
        examples = [
            FunctionExample(
                sql="SELECT * FROM ag_train('churn', 'churned', (SELECT * FROM customers))",
                description="Train a tabular classifier on the customers table",
            ),
            FunctionExample(
                sql=(
                    "SELECT * FROM ag_train('price', 'sale_price', (SELECT * FROM homes), "
                    "problem_type := 'regression', presets := 'best_quality', time_limit := 600)"
                ),
                description="Train a regression model with a quality preset and 10-minute budget",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[TrainArgs]) -> BindResponse:
        registry.validate_name(params.args.name)
        if params.bind_call.input_schema is None:
            raise ValueError("ag_train requires a table input (the training rows)")
        if params.args.predictor not in _PREDICTOR_CHOICES:
            raise ValueError(f"predictor must be one of {_PREDICTOR_CHOICES}")
        return BindResponse(output_schema=_TRAIN_SCHEMA)

    @classmethod
    def combine(cls, state_ids: list[bytes], params: TableBufferingParams[TrainArgs]) -> list[bytes]:
        args = params.args
        table = cls._read_input(params)
        if table.num_rows == 0:
            raise ValueError("ag_train received no input rows")

        version = registry.allocate_version(args.name)
        vdir = registry.version_dir(args.name, version)
        job_id = uuid.uuid4().hex

        train_parquet = vdir / registry.TRAIN_PARQUET
        pq.write_table(table, train_parquet)

        config = {
            "job_id": job_id,
            "name": args.name,
            "version": version,
            "predictor": args.predictor,
            "label": args.label,
            "train_parquet": str(train_parquet),
            "problem_type": _opt(args.problem_type),
            "eval_metric": _opt(args.eval_metric),
            "presets": _opt(args.presets),
            "time_limit": args.time_limit,
            "excluded_models": [m.strip() for m in args.excluded_models.split(",") if m.strip()],
            "prediction_length": args.prediction_length,
            "item_id_column": args.item_id_column,
            "timestamp_column": args.timestamp_column,
        }
        # Normalize the key the subprocess expects.
        config["excluded_model_types"] = config.pop("excluded_models")
        registry.write_config(args.name, version, config)

        # Mark running up front so ag_jobs is consistent the instant ag_train
        # returns, even before the subprocess has booted Python + AutoGluon.
        registry.write_status(
            args.name,
            version,
            {
                "job_id": job_id,
                "model_name": args.name,
                "version": version,
                "predictor": args.predictor,
                "problem_type": _opt(args.problem_type),
                "eval_metric": _opt(args.eval_metric),
                "status": "running",
                "started_at": registry.utcnow_iso(),
            },
        )

        cls._spawn_job(vdir / registry.CONFIG_JSON, vdir / "train.log")

        result = pa.RecordBatch.from_pydict(
            {
                "job_id": [job_id],
                "model_name": [args.name],
                "version": [version],
                "predictor": [args.predictor],
                "status": ["running"],
            },
            schema=_TRAIN_SCHEMA,
        )
        _stage_table(params.storage, pa.Table.from_batches([result]))
        return [params.execution_id]

    @staticmethod
    def _spawn_job(config_path: Any, log_path: Any) -> None:
        """Spawn the detached training subprocess; never wait on it.

        ``AG_TRAIN_PYTHON`` lets training run under a *different* interpreter
        than the serving worker — AutoGluon targets Python 3.9–3.12 while vgi
        requires 3.13+, so the two often live in separate environments.
        """
        python = os.environ.get("AG_TRAIN_PYTHON", sys.executable)
        # The log handle must outlive this method for the detached child to keep
        # writing, so it is intentionally not closed here (no context manager).
        log = open(log_path, "wb")  # noqa: SIM115
        subprocess.Popen(  # noqa: S603
            [python, "-m", "vgi_autogluon.train_job", str(config_path)],
            stdout=log,
            stderr=log,
            start_new_session=True,  # survive the worker handling other requests
        )


# ---------------------------------------------------------------------------
# ag_predict (tabular / multimodal)
# ---------------------------------------------------------------------------

_PREDICTION_COL = "prediction"


def _prediction_type(problem_type: str | None) -> pa.DataType:
    """Arrow type for the ``prediction`` column given the model's problem type."""
    if problem_type in ("regression", "quantile"):
        return pa.float64()
    return pa.string()  # class label for binary/multiclass (and unknown)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class PredictArgs:
    """Arguments for ``ag_predict``."""

    name: Annotated[str, Arg(0, doc="Trained model name to score with")]
    data: Annotated[TableInput, Arg(1, doc="Rows to score (any table expression)")]
    version: Annotated[int, Arg("version", default=0, ge=0, doc="Model version (0 = latest succeeded)")] = 0
    include_proba: Annotated[
        bool, Arg("include_proba", default=False, doc="Add one proba_<class> column per class (classification only)")
    ] = False


def _resolve(name: str, version_arg: int) -> tuple[int, dict[str, Any]]:
    """Resolve a model name+version arg to (version, meta), raising if unusable."""
    version = registry.resolve_version(name, version_arg or None)
    meta = registry.read_meta(name, version)
    if not meta:
        raise ValueError(f"model {name!r} version {version} has no metadata (training may not have succeeded)")
    return version, meta


class AgPredict(_BufferedIO[PredictArgs]):
    """Score rows with a trained tabular or multimodal model.

    Emits the input columns plus a ``prediction`` column. With
    ``include_proba := true`` on a classifier, also emits one ``proba_<class>``
    column per class. For time-series models use ``ag_forecast`` instead.
    """

    class Meta:
        """Function metadata."""

        name = "ag_predict"
        description = "Score SQL rows with a trained AutoGluon model; returns input columns + prediction"
        categories = ["ml", "automl", "inference"]
        examples = [
            FunctionExample(
                sql="SELECT * FROM ag_predict('churn', (SELECT * FROM new_customers))",
                description="Predict with the latest succeeded version of 'churn'",
            ),
            FunctionExample(
                sql="SELECT * FROM ag_predict('churn', (SELECT * FROM new_customers), include_proba := true)",
                description="Also return per-class probabilities",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[PredictArgs]) -> BindResponse:
        registry.validate_name(params.args.name)
        input_schema = params.bind_call.input_schema
        if input_schema is None:
            raise ValueError("ag_predict requires a table input (the rows to score)")
        if _PREDICTION_COL in input_schema.names:
            raise ValueError(f"input may not contain a reserved {_PREDICTION_COL!r} column")

        _version, meta = _resolve(params.args.name, params.args.version)
        if meta.get("predictor") == "timeseries":
            raise ValueError(f"model {params.args.name!r} is a time-series model; use ag_forecast()")

        problem_type = meta.get("problem_type")
        fields = list(input_schema) + [
            _field(_PREDICTION_COL, _prediction_type(problem_type), "Model prediction for the row.", nullable=False)
        ]
        classes = meta.get("classes")
        if params.args.include_proba and classes:
            fields += [
                _field(f"proba_{c}", pa.float64(), f"Predicted probability of class {c}.", nullable=False)
                for c in classes
            ]
        return BindResponse(output_schema=pa.schema(fields))

    @classmethod
    def combine(cls, state_ids: list[bytes], params: TableBufferingParams[PredictArgs]) -> list[bytes]:
        table = cls._read_input(params)
        output_schema = params.output_schema
        if table.num_rows == 0:
            return [params.execution_id]  # nothing to score; finalize drains empty

        version, meta = _resolve(params.args.name, params.args.version)
        predictor_type = meta.get("predictor", "tabular")
        predictor = _load_predictor(predictor_type, str(registry.predictor_dir(params.args.name, version)))

        df = table.to_pandas()
        preds = predictor.predict(df)
        result = table.append_column(
            output_schema.field(_PREDICTION_COL),
            pa.array(preds.tolist(), type=_prediction_type(meta.get("problem_type"))),
        )

        classes = meta.get("classes")
        if params.args.include_proba and classes:
            proba = predictor.predict_proba(df)
            for c in classes:
                col = proba[c] if c in proba.columns else proba.iloc[:, list(map(str, proba.columns)).index(c)]
                result = result.append_column(
                    pa.field(f"proba_{c}", pa.float64()), pa.array([float(x) for x in col], type=pa.float64())
                )

        _stage_table(params.storage, result.select(output_schema.names).cast(output_schema))
        return [params.execution_id]


# ---------------------------------------------------------------------------
# ag_forecast (timeseries)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class ForecastArgs:
    """Arguments for ``ag_forecast``."""

    name: Annotated[str, Arg(0, doc="Trained time-series model name")]
    data: Annotated[TableInput, Arg(1, doc="History rows: item_id, timestamp, target (+ covariates)")]
    version: Annotated[int, Arg("version", default=0, ge=0, doc="Model version (0 = latest succeeded)")] = 0


class AgForecast(_BufferedIO[ForecastArgs]):
    """Forecast future values with a trained TimeSeriesPredictor.

    Emits one row per (item_id, future timestamp) with the ``mean`` forecast and
    one column per trained quantile level (e.g. ``q0.1`` … ``q0.9``).
    """

    class Meta:
        """Function metadata."""

        name = "ag_forecast"
        description = "Forecast future values per item_id with a trained AutoGluon time-series model"
        categories = ["ml", "automl", "forecasting"]
        examples = [
            FunctionExample(
                sql="SELECT * FROM ag_forecast('demand', (SELECT item_id, ts AS timestamp, qty AS target FROM sales))",
                description="Forecast the horizon the model was trained for, per item",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[ForecastArgs]) -> BindResponse:
        registry.validate_name(params.args.name)
        if params.bind_call.input_schema is None:
            raise ValueError("ag_forecast requires a table input (the history rows)")
        _version, meta = _resolve(params.args.name, params.args.version)
        if meta.get("predictor") != "timeseries":
            raise ValueError(f"model {params.args.name!r} is not a time-series model; use ag_predict()")

        quantiles = meta.get("quantile_levels") or []
        fields = [
            _field("item_id", pa.string(), "Series identifier.", nullable=False),
            _field("timestamp", pa.timestamp("us"), "Forecast timestamp.", nullable=False),
            _field("mean", pa.float64(), "Mean (point) forecast.", nullable=False),
        ]
        fields += [_field(f"q{q}", pa.float64(), f"Forecast quantile {q}.") for q in quantiles]
        return BindResponse(output_schema=pa.schema(fields))

    @classmethod
    def combine(cls, state_ids: list[bytes], params: TableBufferingParams[ForecastArgs]) -> list[bytes]:
        table = cls._read_input(params)
        output_schema = params.output_schema
        if table.num_rows == 0:
            return [params.execution_id]

        version, meta = _resolve(params.args.name, params.args.version)
        cfg = registry.read_config(params.args.name, version)
        ts = _require_extra("autogluon.timeseries", "timeseries")
        predictor = _load_predictor("timeseries", str(registry.predictor_dir(params.args.name, version)))

        df = table.to_pandas()
        tsdf = ts.TimeSeriesDataFrame.from_data_frame(
            df,
            id_column=cfg.get("item_id_column", "item_id"),
            timestamp_column=cfg.get("timestamp_column", "timestamp"),
        )
        forecast = predictor.predict(tsdf).reset_index()  # columns: item_id, timestamp, mean, <quantiles>
        forecast = forecast.rename(columns={forecast.columns[0]: "item_id", forecast.columns[1]: "timestamp"})

        out: dict[str, Any] = {
            "item_id": [str(x) for x in forecast["item_id"]],
            "timestamp": list(forecast["timestamp"]),
            "mean": [float(x) for x in forecast["mean"]],
        }
        for q in meta.get("quantile_levels") or []:
            col = str(q)
            out[f"q{q}"] = [float(x) for x in forecast[col]] if col in forecast.columns else [None] * len(forecast)

        result = pa.Table.from_pydict(out).cast(output_schema)
        _stage_table(params.storage, result)
        return [params.execution_id]


# ---------------------------------------------------------------------------
# Introspection / management table functions (single-shot)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _EmitOnceState(ArrowSerializableDataclass):
    """One-shot: emit the whole (small) result on the first tick, then finish."""

    done: bool = False


class _SingleShotTable[TArgs](TableFunctionGenerator[TArgs, _EmitOnceState]):
    """Base for small introspection tables: build one Arrow table, emit, finish."""

    @classmethod
    def initial_state(cls, params: ProcessParams[TArgs]) -> _EmitOnceState:
        return _EmitOnceState(done=False)

    @classmethod
    def build(cls, params: ProcessParams[TArgs]) -> pa.Table:  # pragma: no cover - overridden
        raise NotImplementedError

    @classmethod
    def process(cls, params: ProcessParams[TArgs], state: _EmitOnceState, out: OutputCollector) -> None:
        if state.done:
            out.finish()
            return
        table = cls.build(params).cast(params.output_schema)
        if table.num_rows == 0:
            out.emit(pa.RecordBatch.from_pylist([], schema=params.output_schema))
        else:
            out.emit(table.combine_chunks().to_batches()[0])
        state.done = True


_JOBS_SCHEMA = pa.schema(
    [
        _field("job_id", pa.string(), "Training job id.", nullable=False),
        _field("model_name", pa.string(), "Model name.", nullable=False),
        _field("version", pa.int32(), "Model version.", nullable=False),
        _field("predictor", pa.string(), "Predictor family.", nullable=False),
        _field("status", pa.string(), "running | succeeded | failed.", nullable=False),
        _field("problem_type", pa.string(), "Problem type (if known)."),
        _field("eval_metric", pa.string(), "Evaluation metric (if set)."),
        _field("best_score", pa.float64(), "Best validation score (succeeded jobs)."),
        _field("started_at", pa.string(), "ISO-8601 start time."),
        _field("finished_at", pa.string(), "ISO-8601 finish time (null while running)."),
        _field("error", pa.string(), "Error message (failed jobs)."),
    ]
)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class JobsArgs:
    """Arguments for ``ag_jobs``."""

    name: Annotated[str, Arg("name", default="", doc="Filter to one model name (empty = all)")] = ""


@init_single_worker
class AgJobs(_SingleShotTable[JobsArgs]):
    """List training jobs and their status (most recent first)."""

    class Meta:
        """Function metadata."""

        name = "ag_jobs"
        description = "List AutoGluon training jobs and their status"
        categories = ["ml", "automl", "introspection"]
        examples = [
            FunctionExample(sql="SELECT * FROM ag_jobs", description="All training jobs"),
            FunctionExample(sql="SELECT * FROM ag_jobs(name := 'churn')", description="Jobs for one model"),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[JobsArgs]) -> BindResponse:
        return BindResponse(output_schema=_JOBS_SCHEMA)

    @classmethod
    def build(cls, params: ProcessParams[JobsArgs]) -> pa.Table:
        jobs = registry.list_jobs(_opt(params.args.name))
        return pa.Table.from_pylist([dataclasses.asdict(j) for j in jobs], schema=_JOBS_SCHEMA)


_MODELS_SCHEMA = pa.schema(
    [
        _field("model_name", pa.string(), "Model name.", nullable=False),
        _field("version", pa.int32(), "Latest succeeded version.", nullable=False),
        _field("predictor", pa.string(), "Predictor family."),
        _field("label", pa.string(), "Target/label column the model predicts."),
        _field("problem_type", pa.string(), "Problem type."),
        _field("eval_metric", pa.string(), "Evaluation metric."),
        _field("best_score", pa.float64(), "Best validation score."),
        _field("num_versions", pa.int32(), "Total versions trained under this name.", nullable=False),
        _field("created_at", pa.string(), "ISO-8601 creation time of the latest version."),
    ]
)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class NoArgs:
    """Empty argument set."""


@init_single_worker
class AgModels(_SingleShotTable[NoArgs]):
    """List registered models (latest succeeded version of each)."""

    class Meta:
        """Function metadata."""

        name = "ag_models"
        description = "List registered AutoGluon models and their metadata"
        categories = ["ml", "automl", "introspection"]
        examples = [FunctionExample(sql="SELECT * FROM ag_models", description="All registered models")]

    @classmethod
    def on_bind(cls, params: BindParams[NoArgs]) -> BindResponse:
        return BindResponse(output_schema=_MODELS_SCHEMA)

    @classmethod
    def build(cls, params: ProcessParams[NoArgs]) -> pa.Table:
        return pa.Table.from_pylist(registry.list_models(), schema=_MODELS_SCHEMA)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class ModelVersionArgs:
    """Arguments for functions that read one model artifact."""

    name: Annotated[str, Arg(0, doc="Model name")]
    version: Annotated[int, Arg("version", default=0, ge=0, doc="Model version (0 = latest succeeded)")] = 0


class _ArtifactTable(_SingleShotTable[ModelVersionArgs]):
    """Base for functions returning a parquet artifact (leaderboard / importance)."""

    ARTIFACT: ClassVar[str]

    @classmethod
    def _path(cls, params: BindParams[ModelVersionArgs] | ProcessParams[ModelVersionArgs]) -> Any:
        registry.validate_name(params.args.name)
        version = registry.resolve_version(params.args.name, params.args.version or None)
        path = registry.version_dir(params.args.name, version) / cls.ARTIFACT
        if not path.is_file():
            raise ValueError(
                f"model {params.args.name!r} version {version} has no {cls.ARTIFACT} "
                "(training may not have succeeded or this predictor does not produce it)"
            )
        return path

    @classmethod
    def on_bind(cls, params: BindParams[ModelVersionArgs]) -> BindResponse:
        return BindResponse(output_schema=pq.read_schema(cls._path(params)))

    @classmethod
    def build(cls, params: ProcessParams[ModelVersionArgs]) -> pa.Table:
        return pq.read_table(cls._path(params))


@init_single_worker
class AgLeaderboard(_ArtifactTable):
    """Per-model leaderboard (validation scores, fit/predict times) from the last fit."""

    ARTIFACT = registry.LEADERBOARD_PARQUET

    class Meta:
        """Function metadata."""

        name = "ag_leaderboard"
        description = "Return the AutoGluon leaderboard (per-model scores) for a trained model"
        categories = ["ml", "automl", "introspection"]
        examples = [
            FunctionExample(sql="SELECT * FROM ag_leaderboard('churn')", description="Leaderboard for latest version")
        ]


@init_single_worker
class AgFeatureImportance(_ArtifactTable):
    """Permutation feature importances computed at fit time (tabular)."""

    ARTIFACT = registry.FEATURE_IMPORTANCE_PARQUET

    class Meta:
        """Function metadata."""

        name = "ag_feature_importance"
        description = "Return feature importances for a trained tabular model"
        categories = ["ml", "automl", "introspection"]
        examples = [
            FunctionExample(
                sql="SELECT * FROM ag_feature_importance('churn')", description="Feature importances for latest version"
            )
        ]


_DELETE_SCHEMA = pa.schema(
    [
        _field("model_name", pa.string(), "Model name acted on.", nullable=False),
        _field("version", pa.int32(), "Version deleted, or -1 for the whole model.", nullable=False),
        _field("versions_removed", pa.int32(), "Number of version directories removed.", nullable=False),
    ]
)


@init_single_worker
class AgDeleteModel(_SingleShotTable[ModelVersionArgs]):
    """Delete one model version (or the whole model when version = 0)."""

    class Meta:
        """Function metadata."""

        name = "ag_delete_model"
        description = "Delete a model version (or the whole model); returns versions removed"
        categories = ["ml", "automl", "management"]
        examples = [
            FunctionExample(sql="SELECT * FROM ag_delete_model('churn')", description="Delete the whole 'churn' model"),
            FunctionExample(
                sql="SELECT * FROM ag_delete_model('churn', version := 2)", description="Delete only version 2"
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[ModelVersionArgs]) -> BindResponse:
        registry.validate_name(params.args.name)
        return BindResponse(output_schema=_DELETE_SCHEMA)

    @classmethod
    def build(cls, params: ProcessParams[ModelVersionArgs]) -> pa.Table:
        version = params.args.version or None
        removed = registry.delete_model(params.args.name, version)
        return pa.Table.from_pydict(
            {
                "model_name": [params.args.name],
                "version": [version if version is not None else -1],
                "versions_removed": [removed],
            },
            schema=_DELETE_SCHEMA,
        )


# ---------------------------------------------------------------------------
# Catalog & worker
# ---------------------------------------------------------------------------

_AG_CATALOG = Catalog(
    name="autogluon",
    default_schema="main",
    schemas=[
        Schema(
            path=["main"],
            comment="AutoGluon AutoML over SQL: train, predict, forecast, and introspect models",
            functions=[
                AgTrain,
                AgPredict,
                AgForecast,
                AgJobs,
                AgModels,
                AgLeaderboard,
                AgFeatureImportance,
                AgDeleteModel,
            ],
            tables=[
                Table(name="ag_jobs", function=AgJobs, comment="Training jobs and their status"),
                Table(name="ag_models", function=AgModels, comment="Registered models and their metadata"),
            ],
        ),
    ],
)


class AutoGluonCatalog(ReadOnlyCatalogInterface):
    """Catalog advertising data + implementation versions."""

    catalog = _AG_CATALOG
    catalog_name = _AG_CATALOG.name

    def catalogs(self) -> list[Any]:
        from vgi.catalog.catalog_interface import CatalogInfo

        return [
            CatalogInfo(
                name=self._effective_catalog_name,
                implementation_version=IMPLEMENTATION_VERSION,
                data_version_spec=DATA_VERSION,
                attach_option_specs=[spec.serialize() for spec in self.attach_option_specs],
            )
        ]


class AutoGluonWorker(Worker):
    """Worker process hosting the AutoGluon functions."""

    catalog = _AG_CATALOG
    catalog_interface = AutoGluonCatalog


def main() -> None:
    """Run the AutoGluon worker (stdio by default; pass --http to serve over HTTP)."""
    AutoGluonWorker.main()


if __name__ == "__main__":
    main()
