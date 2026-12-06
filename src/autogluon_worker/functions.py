"""The AutoGluon table functions and catalog tables.

Table in-out functions (take a subquery as their input rows):

- ``ag_train(name, label, (SELECT ...), ...)``: stage rows, start a training job
  for a new version, return one row describing the job.
- ``ag_predict(name, (SELECT ...), version :=, include_proba :=)``: input
  columns plus ``prediction`` (and ``proba_<class>`` columns).
- ``ag_forecast(name, (SELECT ...), version :=)``: per item and future step,
  ``mean`` and quantile columns.

Table functions: ``ag_leaderboard``, ``ag_feature_importance``,
``ag_delete_model`` and ``ag_sample_data``. Catalog tables: ``ag_jobs`` and
``ag_models``.

Storage is the filesystem registry in :mod:`autogluon_worker.registry`. The only
heavy ML imports happen lazily in the predict path and in the training
subprocess.
"""

from __future__ import annotations

import dataclasses
import json
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
from vgi.arguments import Arg, TableInput
from vgi.catalog import Table
from vgi.catalog.constraints import constraint_record
from vgi.invocation import BindResponse
from vgi.metadata import FunctionExample
from vgi.table_buffering_function import TableBufferingFunction, TableBufferingParams
from vgi.table_function import (
    BindParams,
    OutputCollector,
    ProcessParams,
    TableFunctionGenerator,
    init_single_worker,
)
from vgi_rpc import ArrowSerializableDataclass

from . import registry, samples, training
from .meta import column, md_table, object_tags, result_columns, schema_md_table

OUT_BATCH_ROWS = 65536
_NS_IN = b"in"  # staged input batches (Sink -> Combine)
_NS_OUT = b"out"  # staged result rows  (Combine -> Source)

PREDICTOR_CHOICES = ("tabular", "timeseries", "multimodal")
PRESET_CHOICES = ("medium_quality", "good_quality", "high_quality", "best_quality", "fast_training")
_PREDICTION_COL = "prediction"


# ---------------------------------------------------------------------------
# Arrow IPC helpers
# ---------------------------------------------------------------------------


def _batch_to_ipc(batch: pa.RecordBatch) -> bytes:
    """Serialize one record batch as an Arrow IPC stream."""
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return bytes(sink.getvalue().to_pybytes())


def _batch_from_ipc(value: bytes) -> pa.RecordBatch:
    """Read the single record batch of an Arrow IPC stream."""
    return pa.ipc.open_stream(value).read_next_batch()


def _opt(value: str) -> str | None:
    """Map an empty-string sentinel default to ``None``."""
    return value or None


def quantile_column(level: float) -> str:
    """Column name for a forecast quantile level: ``0.1`` -> ``q10``."""
    return f"q{round(float(level) * 100):d}"


# ---------------------------------------------------------------------------
# Lazy predictor loading (LRU-cached for a long-lived server)
# ---------------------------------------------------------------------------

_PRED_CACHE: OrderedDict[str, Any] = OrderedDict()
_PRED_CACHE_MAX = 4


def _require_extra(module: str, extra: str) -> Any:
    """Import an optional AutoGluon submodule, or raise a clear install hint."""
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        raise RuntimeError(
            f"this model needs AutoGluon's {extra} support; install the worker with the '{extra}' extra"
        ) from exc


def _load_predictor(predictor_type: str, pdir: str) -> Any:
    """Load (and cache) an AutoGluon predictor of the given type."""
    key = f"{predictor_type}:{pdir}"
    cached = _PRED_CACHE.get(key)
    if cached is not None:
        _PRED_CACHE.move_to_end(key)
        return cached

    if predictor_type == "tabular":
        predictor = _require_extra("autogluon.tabular", "tabular").TabularPredictor.load(pdir)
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


def _resolve(name: str, version_arg: int) -> tuple[int, dict[str, Any]]:
    """Resolve a model name and version argument to ``(version, meta)``.

    Demo models train themselves here on first use.
    """
    registry.validate_name(name)
    training.ensure_demo_model(name)
    version = registry.resolve_version(name, version_arg or None)
    meta = registry.read_meta(name, version)
    if not meta:
        raise ValueError(f"model {name!r} version {version} has no metadata (training may not have succeeded)")
    return version, meta


# ---------------------------------------------------------------------------
# Shared Sink/Source plumbing for table in-out functions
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
        """Stage one input batch."""
        params.storage.state_append(_NS_IN, b"", _batch_to_ipc(batch))
        return bytes(params.execution_id)

    @classmethod
    def _read_input(cls, params: TableBufferingParams[TArgs]) -> pa.Table:
        """Reassemble this call's full input table from the staging log."""
        staged = params.storage.state_log_scan(_NS_IN, b"", after_id=-1, limit=None)
        batches = [_batch_from_ipc(value) for _id, value in staged]
        return pa.Table.from_batches(batches) if batches else pa.table({})

    @classmethod
    def initial_finalize_state(cls, finalize_state_id: bytes, params: TableBufferingParams[TArgs]) -> _DrainState:
        """Start draining from the beginning of the output log."""
        return _DrainState(after_id=-1)

    @classmethod
    def finalize(
        cls,
        params: TableBufferingParams[TArgs],
        finalize_state_id: bytes,
        state: _DrainState,
        out: OutputCollector,
    ) -> None:
        """Emit the next staged result batch, or finish."""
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

TRAIN_SCHEMA = pa.schema(
    [
        column("job_id", pa.string(), "Unique id of this training job.", nullable=False),
        column("model_name", pa.string(), "The model name being trained.", nullable=False),
        column("version", pa.int32(), "Version number allocated for this training run.", nullable=False),
        column("predictor", pa.string(), "Predictor family: tabular, timeseries or multimodal.", nullable=False),
        column(
            "status",
            pa.string(),
            "running (training continues in the background), or succeeded / failed with wait := true.",
            nullable=False,
        ),
        column("best_score", pa.float64(), "Best validation score, once training has succeeded (higher is better)."),
        column("error", pa.string(), "Why training failed (failed jobs only)."),
    ]
)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class TrainArgs:
    """Arguments for ``ag_train``."""

    name: Annotated[
        str,
        Arg(
            0,
            doc="Model name; each call trains a new version under it. Letters, digits, '.', '_' and '-'.",
            pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        ),
    ]
    label: Annotated[str, Arg(1, doc="Name of the input column the model learns to predict.")]
    data: Annotated[TableInput, Arg(2, doc="Training rows: a subquery with the label and feature columns.")]
    predictor: Annotated[
        str,
        Arg(
            "predictor",
            default="tabular",
            choices=PREDICTOR_CHOICES,
            doc="tabular (classification/regression), timeseries (forecasting) or multimodal (text/images).",
        ),
    ] = "tabular"
    problem_type: Annotated[
        str,
        Arg(
            "problem_type",
            default="",
            choices=("", "binary", "multiclass", "regression", "quantile"),
            doc="Tabular task type; empty lets AutoGluon infer it from the label.",
        ),
    ] = ""
    eval_metric: Annotated[
        str,
        Arg(
            "eval_metric",
            default="",
            doc="Name of the AutoGluon metric to optimise; empty uses the default for the problem type.",
        ),
    ] = ""
    presets: Annotated[
        str,
        Arg(
            "presets",
            default="medium_quality",
            choices=PRESET_CHOICES,
            doc="Quality/speed trade-off; higher presets train longer and predict slower. fast_training is "
            "for time series only.",
        ),
    ] = "medium_quality"
    time_limit: Annotated[
        int, Arg("time_limit", default=60, ge=1, le=86400, doc="Training budget in seconds (1 to 86400).")
    ] = 60
    included_models: Annotated[
        str,
        Arg(
            "included_models",
            default="",
            doc="Comma-separated model types to train exclusively, e.g. 'RF,XT' (fast); empty = all.",
        ),
    ] = ""
    excluded_models: Annotated[
        str,
        Arg("excluded_models", default="", doc="Comma-separated model types to skip, e.g. 'KNN,NN_TORCH'."),
    ] = ""
    prediction_length: Annotated[
        int,
        Arg("prediction_length", default=1, ge=1, doc="Forecast horizon in time steps (timeseries only)."),
    ] = 1
    item_id_column: Annotated[
        str, Arg("item_id_column", default="item_id", doc="Column naming each series (timeseries only).")
    ] = "item_id"
    timestamp_column: Annotated[
        str, Arg("timestamp_column", default="timestamp", doc="Column holding each row's time (timeseries only).")
    ] = "timestamp"
    wait: Annotated[
        bool,
        Arg("wait", default=False, doc="Block until training finishes and return the final status."),
    ] = False


_IRIS_ROWS = "(SELECT * FROM autogluon.main.ag_sample_data('iris'))"
_DIABETES_ROWS = "(SELECT * FROM autogluon.main.ag_sample_data('diabetes'))"
_DEMAND_ROWS = "(SELECT * FROM autogluon.main.ag_sample_data('demand'))"


class AgTrain(_BufferedIO[TrainArgs]):
    """Train an AutoGluon model from SQL rows.

    Every call allocates a new version of ``name`` (nothing is overwritten).
    The fit runs in a separate process: the call returns at once with
    ``status = 'running'``, or blocks until the fit ends with ``wait := true``.
    """

    class Meta:
        """Function metadata."""

        name = "ag_train"
        description = "Train an AutoGluon model from the rows of a subquery; returns the training job"
        tags = {
            **object_tags(
                title="Train AutoGluon Model",
                category="training",
                keywords="train, fit, automl, classifier, regressor, forecaster, machine learning, model",
                doc_llm=(
                    "Train an AutoGluon model from SQL rows: `ag_train(name, label, (SELECT ...))`. "
                    "`name` and `label` are positional; the subquery must contain the label column "
                    "and the feature columns. Each call creates a new version of `name`. Training runs "
                    "in a separate process and the call returns one row at once with "
                    "`status = 'running'`; poll the `ag_jobs` table, filtered on `model_name`, until "
                    "the job's status is 'succeeded'. Pass `wait := true` to block until the fit finishes "
                    "(good for small data). Options: `predictor := 'tabular' | 'timeseries' | "
                    "'multimodal'`, `problem_type`, `eval_metric`, `presets`, `time_limit` (seconds, "
                    "default 60), `included_models := 'RF,XT'` for a fast fit, `excluded_models`. For "
                    "timeseries pass `prediction_length`, and `item_id_column`/`timestamp_column` if "
                    "they are not `item_id`/`timestamp`; the label is the target column."
                ),
                doc_md=(
                    "## ag_train(name, label, rows, ...)\n\n"
                    "Fits a new version of model `name` to predict column `label` from the rows of a "
                    "subquery. Returns immediately with the job id (`status = 'running'`) unless "
                    "`wait := true`.\n\n"
                    "Use `included_models := 'RF,XT'` and a small `time_limit` for quick experiments."
                ),
            ),
            "vgi.result_columns_schema": result_columns(
                TRAIN_SCHEMA,
                {
                    "job_id": "VARCHAR",
                    "model_name": "VARCHAR",
                    "version": "INTEGER",
                    "predictor": "VARCHAR",
                    "status": "VARCHAR",
                    "best_score": "DOUBLE",
                    "error": "VARCHAR",
                },
            ),
        }
        examples = [
            FunctionExample(
                sql=(
                    "SELECT model_name, version, status, best_score > 0.8 AS good_fit "
                    f"FROM autogluon.main.ag_train('iris_quick', 'species', {_IRIS_ROWS}, "
                    "included_models := 'RF,XT', time_limit := 30, wait := true)"
                ),
                description="Train a quick iris species classifier and wait for the result",
            ),
            FunctionExample(
                sql=(
                    "SELECT job_id, version, status "
                    f"FROM autogluon.main.ag_train('diabetes_rf', 'progression', {_DIABETES_ROWS}, "
                    "problem_type := 'regression', included_models := 'RF', time_limit := 30)"
                ),
                description="Start a regression fit in the background; poll ag_jobs for its status",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[TrainArgs]) -> BindResponse:
        """Validate the arguments; the output is always one job row."""
        registry.validate_name(params.args.name)
        if params.bind_call.input_schema is None:
            raise ValueError("ag_train requires a table input (the training rows)")
        if params.args.label not in params.bind_call.input_schema.names:
            raise ValueError(f"label column {params.args.label!r} is not in the input rows")
        return BindResponse(output_schema=TRAIN_SCHEMA)

    @classmethod
    def combine(cls, state_ids: list[bytes], params: TableBufferingParams[TrainArgs]) -> list[bytes]:
        """Start the training job and stage its one-row result."""
        args = params.args
        opts = training.TrainOptions(
            label=args.label,
            predictor=args.predictor,
            problem_type=_opt(args.problem_type),
            eval_metric=_opt(args.eval_metric),
            presets=_opt(args.presets),
            time_limit=args.time_limit,
            included_models=training.split_models(args.included_models),
            excluded_models=training.split_models(args.excluded_models),
            prediction_length=args.prediction_length,
            item_id_column=args.item_id_column,
            timestamp_column=args.timestamp_column,
        )
        status = training.start_training(args.name, cls._read_input(params), opts, wait=args.wait)
        result = pa.Table.from_pylist(
            [
                {
                    "job_id": status["job_id"],
                    "model_name": args.name,
                    "version": status["version"],
                    "predictor": args.predictor,
                    "status": status["status"],
                    "best_score": status.get("best_score"),
                    "error": status.get("error"),
                }
            ],
            schema=TRAIN_SCHEMA,
        )
        _stage_table(params.storage, result)
        return [bytes(params.execution_id)]


# ---------------------------------------------------------------------------
# ag_predict (tabular / multimodal)
# ---------------------------------------------------------------------------


def _prediction_type(problem_type: str | None) -> pa.DataType:
    """Arrow type for the ``prediction`` column given the model's problem type."""
    if problem_type in ("regression", "quantile"):
        return pa.float64()
    return pa.string()  # class label for binary/multiclass (and unknown)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class PredictArgs:
    """Arguments for ``ag_predict``."""

    name: Annotated[str, Arg(0, doc="Name of the trained model to score with, e.g. 'iris_demo'.")]
    data: Annotated[TableInput, Arg(1, doc="Rows to score: a subquery with the model's feature columns.")]
    version: Annotated[
        int, Arg("version", default=0, ge=0, doc="Model version to use; 0 means the latest succeeded version.")
    ] = 0
    include_proba: Annotated[
        bool,
        Arg("include_proba", default=False, doc="Also return one proba_<class> column per class (classifiers)."),
    ] = False


class AgPredict(_BufferedIO[PredictArgs]):
    """Score rows with a trained tabular or multimodal model.

    Emits the input columns plus ``prediction``. With ``include_proba := true``
    on a classifier, also one ``proba_<class>`` column per class.
    """

    class Meta:
        """Function metadata."""

        name = "ag_predict"
        description = "Score the rows of a subquery with a trained AutoGluon model; adds a prediction column"
        tags = {
            **object_tags(
                title="Predict With AutoGluon Model",
                category="inference",
                keywords="predict, score, inference, classify, regression, probability, apply model",
                doc_llm=(
                    "Score rows with a trained tabular (or multimodal) model: "
                    "`ag_predict(name, (SELECT ...))`. Returns every input column plus `prediction` "
                    "(`VARCHAR` class label for classifiers, `DOUBLE` for regressors). With "
                    "`include_proba := true` a classifier also returns one `DOUBLE` column per class "
                    "named `proba_<class>`, e.g. `proba_setosa`. Extra input columns (such as the true "
                    "label) are passed through untouched, so you can compare `prediction` with them. "
                    "Uses the latest succeeded version unless `version := n`. Try it with the "
                    "self-training `iris_demo` (label `species`) or `diabetes_demo` (label "
                    "`progression`) models on `ag_sample_data('iris')` / `ag_sample_data('diabetes')`. "
                    "For time-series models use `ag_forecast`."
                ),
                doc_md=(
                    "## ag_predict(name, rows, version := 0, include_proba := false)\n\n"
                    "Adds a `prediction` column to the rows of a subquery, and per-class probability "
                    "columns `proba_<class>` when asked. Input columns pass through unchanged."
                ),
            ),
            "vgi.result_dynamic_columns_md": (
                "Every input column passes through first, unchanged and with its own type, followed by "
                "the prediction columns below. The prediction's type follows the model's problem type.\n\n"
                "Classifier (binary / multiclass):\n\n"
                + md_table(
                    [
                        ("prediction", "VARCHAR", "Predicted class label."),
                        ("proba_<class>", "DOUBLE", "With include_proba := true: probability of each class."),
                    ]
                )
                + "\n\nRegressor (regression / quantile):\n\n"
                + md_table([("prediction", "DOUBLE", "Predicted value.")])
                + "\n\nFor example, scoring `ag_sample_data('iris')` with `iris_demo` and "
                "`include_proba := true` returns:\n\n"
                + md_table(
                    [
                        *(
                            (f.name, samples.DUCKDB_TYPES[f.name], "Passed through from the input.")
                            for f in samples.SCHEMAS["iris"]
                        ),
                        ("prediction", "VARCHAR", "Predicted species."),
                        ("proba_setosa", "DOUBLE", "Probability the flower is a setosa."),
                        ("proba_versicolor", "DOUBLE", "Probability the flower is a versicolor."),
                        ("proba_virginica", "DOUBLE", "Probability the flower is a virginica."),
                    ]
                )
            ),
            "vgi.executable_examples": json.dumps(
                [
                    {
                        "description": "The iris demo model classifies at least 90% of the iris rows correctly",
                        "sql": (
                            "SELECT avg(CASE WHEN prediction = species THEN 1 ELSE 0 END) >= 0.9 AS accurate "
                            f"FROM autogluon.main.ag_predict('iris_demo', {_IRIS_ROWS})"
                        ),
                        "expected_result": [[True]],
                    }
                ]
            ),
        }
        examples = [
            FunctionExample(
                sql=(
                    "SELECT species, prediction, count(*) AS rows "
                    f"FROM autogluon.main.ag_predict('iris_demo', {_IRIS_ROWS}) "
                    "GROUP BY ALL ORDER BY species, prediction"
                ),
                description="Confusion counts of the iris demo model on the iris data",
            ),
            FunctionExample(
                sql=(
                    "SELECT species, round(avg(proba_setosa), 3) AS avg_p_setosa "
                    f"FROM autogluon.main.ag_predict('iris_demo', {_IRIS_ROWS}, include_proba := true) "
                    "GROUP BY species ORDER BY species"
                ),
                description="Average predicted probability of setosa for each true species",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[PredictArgs]) -> BindResponse:
        """Resolve the model and derive the output schema from its metadata."""
        input_schema = params.bind_call.input_schema
        if input_schema is None:
            raise ValueError("ag_predict requires a table input (the rows to score)")
        if _PREDICTION_COL in input_schema.names:
            raise ValueError(f"input may not contain a reserved {_PREDICTION_COL!r} column")

        _version, meta = _resolve(params.args.name, params.args.version)
        if meta.get("predictor") == "timeseries":
            raise ValueError(f"model {params.args.name!r} is a time-series model; use ag_forecast()")

        fields = [
            *input_schema,
            column(
                _PREDICTION_COL,
                _prediction_type(meta.get("problem_type")),
                "Model prediction for the row.",
                nullable=False,
            ),
        ]
        classes = meta.get("classes")
        if params.args.include_proba and classes:
            fields += [
                column(f"proba_{c}", pa.float64(), f"Predicted probability of class {c}.", nullable=False)
                for c in classes
            ]
        return BindResponse(output_schema=pa.schema(fields))

    @classmethod
    def combine(cls, state_ids: list[bytes], params: TableBufferingParams[PredictArgs]) -> list[bytes]:
        """Load the model, score every staged row and stage the result."""
        table = cls._read_input(params)
        output_schema = params.output_schema
        if table.num_rows == 0:
            return [bytes(params.execution_id)]  # nothing to score; finalize drains empty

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
            by_name = {str(c): c for c in proba.columns}
            for c in classes:
                col = proba[by_name[c]]
                result = result.append_column(
                    output_schema.field(f"proba_{c}"), pa.array([float(x) for x in col], type=pa.float64())
                )

        _stage_table(params.storage, result.select(output_schema.names).cast(output_schema))
        return [bytes(params.execution_id)]


# ---------------------------------------------------------------------------
# ag_forecast (timeseries)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class ForecastArgs:
    """Arguments for ``ag_forecast``."""

    name: Annotated[str, Arg(0, doc="Name of the trained time-series model, e.g. 'demand_demo'.")]
    data: Annotated[
        TableInput, Arg(1, doc="History rows: the series id, time and target columns the model was trained on.")
    ]
    version: Annotated[
        int, Arg("version", default=0, ge=0, doc="Model version to use; 0 means the latest succeeded version.")
    ] = 0


class AgForecast(_BufferedIO[ForecastArgs]):
    """Forecast future values with a trained time-series model.

    Emits one row per (item_id, future timestamp) with the ``mean`` forecast
    and one column per quantile level (``q10`` ... ``q90``).
    """

    class Meta:
        """Function metadata."""

        name = "ag_forecast"
        description = "Forecast each series of a subquery's history with a trained AutoGluon time-series model"
        tags = {
            **object_tags(
                title="Forecast With AutoGluon",
                category="inference",
                keywords="forecast, time series, predict future, demand forecasting, quantiles, horizon",
                doc_llm=(
                    "Forecast future values with a trained time-series model: "
                    "`ag_forecast(name, (SELECT ...))`. The subquery is the history: the series id, "
                    "timestamp and target columns the model was trained with (by default `item_id`, "
                    "`timestamp` and the label). Returns `item_id`, `timestamp` (each future step), "
                    "`mean` (the point forecast) and quantile columns `q10` through `q90`, for the "
                    "number of steps the model was trained to forecast (`prediction_length`). Try it "
                    "with the self-training `demand_demo` model, which forecasts 7 days per store, on "
                    "`ag_sample_data('demand')`. Needs the worker's timeseries extra."
                ),
                doc_md=(
                    "## ag_forecast(name, history, version := 0)\n\n"
                    "Multi-step forecasts with uncertainty: one row per series and future time step, "
                    "with the mean and the 10th to 90th percentiles."
                ),
            ),
            "vgi.result_dynamic_columns_md": (
                "One quantile column per quantile level the model was trained with (q10 ... q90 by default).\n\n"
                + md_table(
                    [
                        ("item_id", "VARCHAR", "Series identifier."),
                        ("timestamp", "TIMESTAMP", "Forecast time step."),
                        ("mean", "DOUBLE", "Mean (point) forecast."),
                        ("q10 ... q90", "DOUBLE", "Forecast quantiles: 10% of outcomes fall below q10, and so on."),
                    ]
                )
            ),
        }
        examples = [
            FunctionExample(
                sql=(
                    "SELECT item_id, count(*) AS days_ahead, round(avg(mean), 1) AS avg_forecast "
                    f"FROM autogluon.main.ag_forecast('demand_demo', {_DEMAND_ROWS}) "
                    "GROUP BY item_id ORDER BY item_id"
                ),
                description="Forecast horizon and average forecast per store with the demand demo model",
            ),
            FunctionExample(
                sql=(
                    "SELECT timestamp, round(q10, 1) AS low, round(mean, 1) AS forecast, round(q90, 1) AS high "
                    f"FROM autogluon.main.ag_forecast('demand_demo', {_DEMAND_ROWS}) "
                    "WHERE item_id = 'store_a' ORDER BY timestamp"
                ),
                description="Daily forecast with an 80% interval for one store",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[ForecastArgs]) -> BindResponse:
        """Resolve the model and derive the quantile columns from its metadata."""
        if params.bind_call.input_schema is None:
            raise ValueError("ag_forecast requires a table input (the history rows)")
        _version, meta = _resolve(params.args.name, params.args.version)
        if meta.get("predictor") != "timeseries":
            raise ValueError(f"model {params.args.name!r} is not a time-series model; use ag_predict()")
        fields = [
            column("item_id", pa.string(), "Series identifier.", nullable=False),
            column("timestamp", pa.timestamp("us"), "Forecast time step.", nullable=False),
            column("mean", pa.float64(), "Mean (point) forecast.", nullable=False),
        ]
        fields += [
            column(quantile_column(q), pa.float64(), f"Forecast quantile {q}.")
            for q in meta.get("quantile_levels") or []
        ]
        return BindResponse(output_schema=pa.schema(fields))

    @classmethod
    def combine(cls, state_ids: list[bytes], params: TableBufferingParams[ForecastArgs]) -> list[bytes]:
        """Load the model, forecast from the staged history and stage the result."""
        table = cls._read_input(params)
        output_schema = params.output_schema
        if table.num_rows == 0:
            return [bytes(params.execution_id)]

        version, meta = _resolve(params.args.name, params.args.version)
        cfg = registry.read_config(params.args.name, version)
        ts = _require_extra("autogluon.timeseries", "timeseries")
        predictor = _load_predictor("timeseries", str(registry.predictor_dir(params.args.name, version)))

        tsdf = ts.TimeSeriesDataFrame.from_data_frame(
            table.to_pandas(),
            id_column=cfg.get("item_id_column", "item_id"),
            timestamp_column=cfg.get("timestamp_column", "timestamp"),
        )
        forecast = predictor.predict(tsdf).reset_index()  # item_id, timestamp, mean, <quantiles>
        forecast = forecast.rename(columns={forecast.columns[0]: "item_id", forecast.columns[1]: "timestamp"})

        out: dict[str, Any] = {
            "item_id": [str(x) for x in forecast["item_id"]],
            "timestamp": list(forecast["timestamp"]),
            "mean": [float(x) for x in forecast["mean"]],
        }
        for q in meta.get("quantile_levels") or []:
            col = str(q)
            out[quantile_column(q)] = (
                [float(x) for x in forecast[col]] if col in forecast.columns else [None] * len(forecast)
            )
        _stage_table(params.storage, pa.Table.from_pydict(out).cast(output_schema))
        return [bytes(params.execution_id)]


# ---------------------------------------------------------------------------
# Single-shot table functions (registry, sample data)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _EmitOnceState(ArrowSerializableDataclass):
    """One-shot: emit the whole (small) result on the first tick, then finish."""

    done: bool = False


class _SingleShotTable[TArgs](TableFunctionGenerator[TArgs, _EmitOnceState]):
    """Base for small result tables: build one Arrow table, emit it, finish."""

    @classmethod
    def initial_state(cls, params: ProcessParams[TArgs]) -> _EmitOnceState:
        """Nothing emitted yet."""
        return _EmitOnceState(done=False)

    @classmethod
    def build(cls, params: ProcessParams[TArgs]) -> pa.Table:  # pragma: no cover - overridden
        """Build the full result table."""
        raise NotImplementedError

    @classmethod
    def process(cls, params: ProcessParams[TArgs], state: _EmitOnceState, out: OutputCollector) -> None:
        """Emit the result on the first call, finish on the next."""
        if state.done:
            out.finish()
            return
        table = cls.build(params).cast(params.output_schema)
        batches = table.combine_chunks().to_batches(max_chunksize=OUT_BATCH_ROWS)
        if not batches:
            out.emit(pa.RecordBatch.from_pylist([], schema=params.output_schema))
        for batch in batches:
            out.emit(batch)
        state.done = True


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class NoArgs:
    """Empty argument set."""


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class ModelVersionArgs:
    """Arguments for functions that read one model version."""

    name: Annotated[str, Arg(0, doc="Model name, e.g. 'iris_demo'.")]
    version: Annotated[
        int, Arg("version", default=0, ge=0, doc="Model version; 0 means the latest succeeded version.")
    ] = 0


class _ArtifactTable(_SingleShotTable[ModelVersionArgs]):
    """Base for functions returning a parquet artifact (leaderboard / importance)."""

    ARTIFACT: ClassVar[str]

    @classmethod
    def _path(cls, params: BindParams[ModelVersionArgs] | ProcessParams[ModelVersionArgs]) -> Path:
        """Locate the artifact for the requested model version."""
        version, _meta = _resolve(params.args.name, params.args.version)
        path = registry.version_dir(params.args.name, version) / cls.ARTIFACT
        if not path.is_file():
            raise ValueError(
                f"model {params.args.name!r} version {version} has no {cls.ARTIFACT} "
                "(this predictor type does not produce it)"
            )
        return path

    @classmethod
    def on_bind(cls, params: BindParams[ModelVersionArgs]) -> BindResponse:
        """Return the artifact's own schema as the output schema."""
        return BindResponse(output_schema=pq.read_schema(cls._path(params)).remove_metadata())

    @classmethod
    def build(cls, params: ProcessParams[ModelVersionArgs]) -> pa.Table:
        """Read the artifact."""
        return pq.read_table(cls._path(params))


@init_single_worker
class AgLeaderboard(_ArtifactTable):
    """Per-model leaderboard (validation scores, fit and predict times) from a fit."""

    ARTIFACT = registry.LEADERBOARD_PARQUET

    class Meta:
        """Function metadata."""

        name = "ag_leaderboard"
        description = "Validation score, fit time and predict time of every model AutoGluon trained for a model"
        tags = {
            **object_tags(
                title="AutoGluon Model Leaderboard",
                category="models",
                keywords="leaderboard, validation score, model comparison, ensemble, evaluate, metrics",
                doc_llm=(
                    "`ag_leaderboard(name, version := 0)` returns AutoGluon's leaderboard for one "
                    "trained model version: one row per candidate model it fitted (e.g. "
                    "`LightGBM`, `WeightedEnsemble_L2`), with `model`, `score_val` (validation score "
                    "in the model's eval metric, higher is better), `eval_metric`, `fit_time`, "
                    "`pred_time_val` and more. Sort by `score_val DESC` to find the best model. Works "
                    "for tabular and time-series models; try `ag_leaderboard('iris_demo')`."
                ),
                doc_md=(
                    "## ag_leaderboard(name, version := 0)\n\n"
                    "Every candidate model from a fit with its validation score and timings."
                ),
            ),
            "vgi.result_dynamic_columns_md": (
                "AutoGluon's own leaderboard, so the columns depend on the predictor type.\n\n"
                "Tabular models:\n\n"
                + md_table(
                    [
                        ("model", "VARCHAR", "Candidate model name, e.g. RandomForestEntr or WeightedEnsemble_L2."),
                        ("score_val", "DOUBLE", "Validation score in eval_metric units; higher is better."),
                        ("eval_metric", "VARCHAR", "Metric the score is measured in."),
                        ("pred_time_val", "DOUBLE", "Seconds to predict the validation data."),
                        ("fit_time", "DOUBLE", "Seconds to fit the model."),
                        ("pred_time_val_marginal", "DOUBLE", "Prediction seconds excluding base models."),
                        ("fit_time_marginal", "DOUBLE", "Fit seconds excluding base models."),
                        ("stack_level", "BIGINT", "Stacking layer (ensembles sit above base models)."),
                        ("can_infer", "BOOLEAN", "Whether the model can be used for prediction."),
                        ("fit_order", "BIGINT", "Order in which the model was fitted."),
                    ]
                )
                + "\n\nTime-series models:\n\n"
                + md_table(
                    [
                        ("model", "VARCHAR", "Candidate model name, e.g. SeasonalNaive."),
                        ("score_test", "DOUBLE", "Score on the history passed at fit time; higher is better."),
                        ("score_val", "DOUBLE", "Validation score; higher is better."),
                        ("pred_time_test", "DOUBLE", "Seconds to predict the history."),
                        ("pred_time_val", "DOUBLE", "Seconds to predict the validation window."),
                        ("fit_time_marginal", "DOUBLE", "Seconds to fit the model."),
                        ("fit_order", "BIGINT", "Order in which the model was fitted."),
                    ]
                )
            ),
        }
        examples = [
            FunctionExample(
                sql=(
                    "SELECT model, round(score_val, 3) AS score_val, round(fit_time, 2) AS fit_seconds "
                    "FROM autogluon.main.ag_leaderboard('iris_demo') ORDER BY score_val DESC, model"
                ),
                description="Candidate models of the iris demo model, best first",
            ),
            FunctionExample(
                sql=(
                    "SELECT model, round(score_val, 2) AS score_val "
                    "FROM autogluon.main.ag_leaderboard('demand_demo') ORDER BY score_val DESC, model"
                ),
                description="Which forecasting model scored best for the demand demo model",
            ),
        ]


@init_single_worker
class AgFeatureImportance(_ArtifactTable):
    """Permutation feature importances computed at fit time (tabular)."""

    ARTIFACT = registry.FEATURE_IMPORTANCE_PARQUET

    class Meta:
        """Function metadata."""

        name = "ag_feature_importance"
        description = "Permutation importance of each input feature of a trained tabular model"
        tags = {
            **object_tags(
                title="AutoGluon Feature Importance",
                category="models",
                keywords="feature importance, permutation importance, explainability, drivers, variables",
                doc_llm=(
                    "`ag_feature_importance(name, version := 0)` returns the permutation importance "
                    "of each input feature of a trained tabular model, computed on the training data "
                    "when it was fitted: `feature`, `importance` (drop in the eval metric when the "
                    "feature is shuffled; larger means more important), `stddev`, `p_value`, `n`, "
                    "`p99_high` and `p99_low`. Sort by `importance DESC` for the strongest drivers. "
                    "Try `ag_feature_importance('iris_demo')`."
                ),
                doc_md=(
                    "## ag_feature_importance(name, version := 0)\n\n"
                    "How much each feature contributes to the model's score."
                ),
            ),
            "vgi.result_dynamic_columns_md": (
                "Tabular models only (other predictor types have no feature importances).\n\n"
                + md_table(
                    [
                        ("feature", "VARCHAR", "Input column name."),
                        ("importance", "DOUBLE", "Drop in the eval metric when the feature is shuffled."),
                        ("stddev", "DOUBLE", "Standard deviation of the importance across shuffles."),
                        ("p_value", "DOUBLE", "p-value of the importance being greater than zero."),
                        ("n", "BIGINT", "Number of shuffles measured."),
                        ("p99_high", "DOUBLE", "Upper bound of the 99% confidence interval."),
                        ("p99_low", "DOUBLE", "Lower bound of the 99% confidence interval."),
                    ]
                )
            ),
        }
        examples = [
            FunctionExample(
                sql=(
                    "SELECT feature, round(importance, 3) AS importance "
                    "FROM autogluon.main.ag_feature_importance('iris_demo') ORDER BY importance DESC, feature"
                ),
                description="Which measurements drive the iris demo model",
            ),
            FunctionExample(
                sql=(
                    "SELECT feature FROM autogluon.main.ag_feature_importance('diabetes_demo') "
                    "WHERE p_value < 0.05 ORDER BY importance DESC"
                ),
                description="Statistically significant drivers of diabetes progression",
            ),
        ]


DELETE_SCHEMA = pa.schema(
    [
        column("model_name", pa.string(), "Model name acted on.", nullable=False),
        column("version", pa.int32(), "Version deleted, or -1 when the whole model was deleted.", nullable=False),
        column("versions_removed", pa.int32(), "Number of versions removed (0 if none existed).", nullable=False),
    ]
)


@init_single_worker
class AgDeleteModel(_SingleShotTable[ModelVersionArgs]):
    """Delete one model version, or the whole model when version is 0."""

    class Meta:
        """Function metadata."""

        name = "ag_delete_model"
        description = "Delete one version of a model, or every version; returns how many were removed"
        tags = {
            **object_tags(
                title="Delete AutoGluon Model",
                category="models",
                keywords="delete model, remove version, cleanup, model registry, drop model",
                doc_llm=(
                    "`ag_delete_model(name, version := 0)` deletes model versions from the worker's "
                    "registry and returns one row: `model_name`, `version` (the version deleted, or "
                    "-1 for the whole model) and `versions_removed` (0 if nothing matched). With the "
                    "default `version := 0` every version of the model is deleted. Deleting a demo "
                    "model is harmless: it retrains on next use."
                ),
                doc_md=(
                    "## ag_delete_model(name, version := 0)\n\n"
                    "Removes one version, or the whole model, from disk. Cannot be undone."
                ),
            ),
            "vgi.result_columns_schema": result_columns(
                DELETE_SCHEMA, {"model_name": "VARCHAR", "version": "INTEGER", "versions_removed": "INTEGER"}
            ),
        }
        examples = [
            FunctionExample(
                sql="SELECT model_name, versions_removed FROM autogluon.main.ag_delete_model('scratch_model')",
                description="Delete every version of a model you no longer need",
            ),
            FunctionExample(
                sql=(
                    "SELECT version, versions_removed "
                    "FROM autogluon.main.ag_delete_model('scratch_model', version := 2)"
                ),
                description="Delete only version 2 of a model",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[ModelVersionArgs]) -> BindResponse:
        """Validate the name; the output is always one row."""
        registry.validate_name(params.args.name)
        return BindResponse(output_schema=DELETE_SCHEMA)

    @classmethod
    def build(cls, params: ProcessParams[ModelVersionArgs]) -> pa.Table:
        """Delete and report."""
        version = params.args.version or None
        removed = registry.delete_model(params.args.name, version)
        return pa.Table.from_pydict(
            {
                "model_name": [params.args.name],
                "version": [version if version is not None else -1],
                "versions_removed": [removed],
            },
            schema=DELETE_SCHEMA,
        )


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class SampleArgs:
    """Arguments for ``ag_sample_data``."""

    dataset: Annotated[
        str,
        Arg(
            0,
            choices=samples.DATASETS,
            doc="Which dataset: 'iris' (classification), 'diabetes' (regression) or 'demand' (time series).",
        ),
    ]


@init_single_worker
class AgSampleData(_SingleShotTable[SampleArgs]):
    """Return one of the built-in sample datasets."""

    class Meta:
        """Function metadata."""

        name = "ag_sample_data"
        description = "Built-in sample datasets (iris, diabetes, demand) for trying AutoGluon from SQL"
        tags = {
            **object_tags(
                title="AutoGluon Sample Datasets",
                category="samples",
                keywords="sample data, iris, diabetes, demand, example dataset, demo, tutorial",
                doc_llm=(
                    "`ag_sample_data(dataset)` returns a small built-in dataset. 'iris': 150 rows of "
                    "`sepal_length, sepal_width, petal_length, petal_width` (cm) and `species` "
                    "(setosa / versicolor / virginica, 50 each), for classification. 'diabetes': 442 "
                    "rows of ten scaled baseline variables `age, sex, bmi, bp, s1 ... s6` and the "
                    "regression target `progression`. 'demand': synthetic daily unit sales "
                    "`item_id, timestamp, target` for three stores (store_a, store_b, store_c) over 90 "
                    "days from 2026-01-01, for forecasting. The demo models `iris_demo`, "
                    "`diabetes_demo` and `demand_demo` were trained on exactly these rows."
                ),
                doc_md=(
                    "## ag_sample_data(dataset)\n\n"
                    "| dataset | rows | use |\n|---|---|---|\n"
                    "| `iris` | 150 | multiclass classification (`species`) |\n"
                    "| `diabetes` | 442 | regression (`progression`) |\n"
                    "| `demand` | 270 | 3 daily series for forecasting (`target`) |"
                ),
            ),
            "vgi.result_dynamic_columns_md": (
                "The columns depend on the dataset.\n\n"
                + "\n\n".join(
                    f"{name}:\n\n" + schema_md_table(samples.SCHEMAS[name], samples.DUCKDB_TYPES)
                    for name in samples.DATASETS
                )
            ),
            "vgi.executable_examples": json.dumps(
                [
                    {
                        "description": "Rows per species in the iris sample",
                        "sql": (
                            "SELECT species, count(*) AS n FROM autogluon.main.ag_sample_data('iris') "
                            "GROUP BY species ORDER BY species"
                        ),
                        "expected_result": [["setosa", 50], ["versicolor", 50], ["virginica", 50]],
                    },
                    {
                        "description": "Days of history per store in the demand sample",
                        "sql": (
                            "SELECT item_id, count(*) AS days, min(timestamp)::DATE AS first_day "
                            "FROM autogluon.main.ag_sample_data('demand') GROUP BY item_id ORDER BY item_id"
                        ),
                        "expected_result": [
                            ["store_a", 90, "2026-01-01"],
                            ["store_b", 90, "2026-01-01"],
                            ["store_c", 90, "2026-01-01"],
                        ],
                    },
                ]
            ),
        }
        examples = [
            FunctionExample(
                sql=(
                    "SELECT species, round(avg(petal_length), 2) AS avg_petal_length "
                    "FROM autogluon.main.ag_sample_data('iris') GROUP BY species ORDER BY species"
                ),
                description="Average petal length per iris species",
            ),
            FunctionExample(
                sql=(
                    "SELECT round(corr(bmi, progression), 3) AS bmi_correlation "
                    "FROM autogluon.main.ag_sample_data('diabetes')"
                ),
                description="How strongly BMI tracks diabetes progression",
            ),
        ]

    @classmethod
    def on_bind(cls, params: BindParams[SampleArgs]) -> BindResponse:
        """Return the chosen dataset's schema."""
        if params.args.dataset not in samples.SCHEMAS:
            raise ValueError(f"unknown sample dataset {params.args.dataset!r}")
        return BindResponse(output_schema=samples.SCHEMAS[params.args.dataset])

    @classmethod
    def build(cls, params: ProcessParams[SampleArgs]) -> pa.Table:
        """Load the dataset."""
        return samples.load(params.args.dataset)


# ---------------------------------------------------------------------------
# Catalog tables: ag_jobs, ag_models
# ---------------------------------------------------------------------------

JOBS_SCHEMA = pa.schema(
    [
        column("job_id", pa.string(), "Training job id.", nullable=False),
        column(
            "model_name", pa.string(), "Name the model is trained under (ag_train's first argument).", nullable=False
        ),
        column("version", pa.int32(), "Version number the job trains (1, 2, ... per model).", nullable=False),
        column("predictor", pa.string(), "Predictor family: tabular, timeseries or multimodal.", nullable=False),
        column("status", pa.string(), "running, succeeded or failed.", nullable=False),
        column("problem_type", pa.string(), "Problem type, when known."),
        column("eval_metric", pa.string(), "Evaluation metric, when set."),
        column(
            "best_score",
            pa.float64(),
            "Best validation score of succeeded jobs, in eval_metric units (higher is better).",
        ),
        column("started_at", pa.string(), "ISO-8601 start time (UTC)."),
        column("finished_at", pa.string(), "ISO-8601 finish time (UTC); null while running."),
        column("error", pa.string(), "Error message (failed jobs)."),
    ]
)

MODELS_SCHEMA = pa.schema(
    [
        column(
            "model_name", pa.string(), "Name the model was trained under (ag_train's first argument).", nullable=False
        ),
        column("version", pa.int32(), "Latest succeeded version number (1, 2, ...).", nullable=False),
        column("predictor", pa.string(), "Predictor family: tabular, timeseries or multimodal."),
        column("label", pa.string(), "Column the model predicts."),
        column("problem_type", pa.string(), "binary, multiclass, regression, quantile or timeseries."),
        column("eval_metric", pa.string(), "Evaluation metric."),
        column(
            "best_score",
            pa.float64(),
            "Best validation score of the latest succeeded version, in eval_metric units (higher is better).",
        ),
        column("num_versions", pa.int32(), "Count of versions trained under this name.", nullable=False),
        column("created_at", pa.string(), "ISO-8601 time the latest succeeded version finished training (UTC)."),
    ]
)


@init_single_worker
class AgJobsSource(_SingleShotTable[NoArgs]):
    """Rows of the ``ag_jobs`` table: every training job, most recent first."""

    class Meta:
        """Function metadata."""

        name = "ag_jobs_source"
        description = "Backing rows for the ag_jobs table"

    @classmethod
    def on_bind(cls, params: BindParams[NoArgs]) -> BindResponse:
        """Return the fixed table schema."""
        return BindResponse(output_schema=JOBS_SCHEMA)

    @classmethod
    def build(cls, params: ProcessParams[NoArgs]) -> pa.Table:
        """List the jobs in the registry."""
        jobs = registry.list_jobs()
        return pa.Table.from_pylist([dataclasses.asdict(j) for j in jobs], schema=JOBS_SCHEMA)


@init_single_worker
class AgModelsSource(_SingleShotTable[NoArgs]):
    """Rows of the ``ag_models`` table: the latest succeeded version of each model."""

    class Meta:
        """Function metadata."""

        name = "ag_models_source"
        description = "Backing rows for the ag_models table"

    @classmethod
    def on_bind(cls, params: BindParams[NoArgs]) -> BindResponse:
        """Return the fixed table schema."""
        return BindResponse(output_schema=MODELS_SCHEMA)

    @classmethod
    def build(cls, params: ProcessParams[NoArgs]) -> pa.Table:
        """List the models in the registry."""
        return pa.Table.from_pylist(registry.list_models(), schema=MODELS_SCHEMA)


def _constraints(table: str, schema: pa.Schema, primary_key: tuple[str, ...]) -> tuple[Any, ...]:
    """NOT NULL for every required column, plus the primary key."""
    records = [
        constraint_record(
            ["main"],
            table,
            f"{table}_{f.name}_nn",
            "NOT_NULL",
            [[f.name]],
            enforcement="ENFORCED",
            validation="ALL_ROWS",
        )
        for f in schema
        if not f.nullable
    ]
    records.append(
        constraint_record(
            ["main"],
            table,
            f"{table}_pk",
            "PRIMARY_KEY",
            [[c] for c in primary_key],
            enforcement="ENFORCED",
            validation="ALL_ROWS",
        )
    )
    return tuple(records)


def _comments(schema: pa.Schema) -> dict[str, str]:
    """Column comments of an Arrow schema built with :func:`column`."""
    return {f.name: (f.metadata or {}).get(b"comment", b"").decode() for f in schema}


JOBS_TABLE = Table(
    name="ag_jobs",
    function=AgJobsSource,
    constraints=_constraints("ag_jobs", JOBS_SCHEMA, ("job_id",)),
    column_comments=_comments(JOBS_SCHEMA),
    comment="Every AutoGluon training job with its status, most recent first.",
    tags={
        "domain": "machine-learning",
        **object_tags(
            title="AutoGluon Training Jobs",
            category="models",
            keywords="training jobs, job status, running, succeeded, failed, poll, history",
            doc_llm=(
                "The `ag_jobs` table lists every training job in the worker's registry, most recent "
                "first: `job_id`, `model_name`, `version`, `predictor`, `status` ('running', "
                "'succeeded' or 'failed'), `problem_type`, `eval_metric`, `best_score`, `started_at`, "
                "`finished_at` and `error`. Poll it after `ag_train` until the job's status is "
                "'succeeded' (filter with `WHERE model_name = ...` or `WHERE job_id = ...`)."
            ),
            doc_md=(
                "## ag_jobs\n\nTraining jobs and their status. Poll it after starting `ag_train` in the background."
            ),
        ),
        "vgi.example_queries": json.dumps(
            [
                {
                    "description": "Status of every iris_demo training job",
                    "sql": (
                        "SELECT version, status, round(best_score, 3) AS best_score "
                        "FROM autogluon.main.ag_jobs WHERE model_name = 'iris_demo' ORDER BY version"
                    ),
                },
                {
                    "description": "How many jobs are running, succeeded or failed",
                    "sql": (
                        "SELECT status, count(*) AS jobs FROM autogluon.main.ag_jobs GROUP BY status ORDER BY status"
                    ),
                },
            ]
        ),
    },
)

MODELS_TABLE = Table(
    name="ag_models",
    function=AgModelsSource,
    constraints=_constraints("ag_models", MODELS_SCHEMA, ("model_name",)),
    column_comments=_comments(MODELS_SCHEMA),
    comment="Every trained AutoGluon model: its latest succeeded version and metadata.",
    tags={
        "domain": "machine-learning",
        **object_tags(
            title="AutoGluon Model Registry",
            category="models",
            keywords="models, registry, trained models, versions, label, best score",
            doc_llm=(
                "The `ag_models` table lists every model with at least one succeeded version, one row "
                "per model: `model_name`, `version` (the latest succeeded one, which `ag_predict` uses "
                "by default), `predictor`, `label`, `problem_type`, `eval_metric`, `best_score`, "
                "`num_versions` and `created_at`. Demo models appear here once they have been used."
            ),
            doc_md="## ag_models\n\nOne row per trained model with its latest succeeded version.",
        ),
        "vgi.example_queries": json.dumps(
            [
                {
                    "description": "Trained models and what they predict",
                    "sql": (
                        "SELECT model_name, version, label, problem_type, num_versions "
                        "FROM autogluon.main.ag_models ORDER BY model_name"
                    ),
                },
                {
                    "description": "Classification models only",
                    "sql": (
                        "SELECT model_name, round(best_score, 3) AS best_score FROM autogluon.main.ag_models "
                        "WHERE problem_type IN ('binary', 'multiclass') ORDER BY model_name"
                    ),
                },
            ]
        ),
    },
)

FUNCTIONS: list[type[Any]] = [
    AgTrain,
    AgPredict,
    AgForecast,
    AgLeaderboard,
    AgFeatureImportance,
    AgDeleteModel,
    AgSampleData,
]
TABLES = [JOBS_TABLE, MODELS_TABLE]
