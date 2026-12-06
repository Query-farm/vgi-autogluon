"""Start training jobs, and provision the built-in demo models.

``start_training`` stages the rows, allocates a version and spawns the detached
``train_job`` subprocess. With ``wait=True`` it blocks until the job finishes,
which is how ``ag_train(..., wait := true)`` and the demo models work.

Demo models (``iris_demo``, ``diabetes_demo``, ``demand_demo``) are trained on
first use from the built-in sample datasets, so every function can be tried, and
every documented example runs, on a fresh install without any setup.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from . import registry, samples


@dataclass(frozen=True, slots=True)
class TrainOptions:
    """Everything ``ag_train`` passes to the training subprocess."""

    label: str
    predictor: str = "tabular"
    problem_type: str | None = None
    eval_metric: str | None = None
    presets: str | None = "medium_quality"
    time_limit: int = 60
    included_models: tuple[str, ...] = ()
    excluded_models: tuple[str, ...] = ()
    prediction_length: int = 1
    item_id_column: str = "item_id"
    timestamp_column: str = "timestamp"


def split_models(value: str) -> tuple[str, ...]:
    """Split a comma-separated model-type list (``'GBM, CAT'``) into a tuple."""
    return tuple(m.strip() for m in value.split(",") if m.strip())


def _spawn(config_path: Path, log_path: Path) -> subprocess.Popen[bytes]:
    """Spawn the detached training subprocess.

    ``AG_TRAIN_PYTHON`` lets training run under a different interpreter than
    the serving worker (it must have this package and AutoGluon installed).
    The child gets its own session, so it survives the worker process exiting
    (stdio workers exit when the query ends).
    """
    python = os.environ.get("AG_TRAIN_PYTHON", sys.executable)
    with open(log_path, "wb") as log:
        return subprocess.Popen(
            [python, "-m", "autogluon_worker.train_job", str(config_path)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )


def start_training(name: str, table: pa.Table, opts: TrainOptions, *, wait: bool) -> dict[str, Any]:
    """Stage ``table``, start a training job for a new version of ``name``.

    Returns the job's status record: ``status='running'`` immediately, or the
    final ``succeeded``/``failed`` record when ``wait`` is true.
    """
    if table.num_rows == 0:
        raise ValueError("ag_train received no input rows")
    if opts.label not in table.column_names:
        raise ValueError(f"label column {opts.label!r} is not in the input (columns: {', '.join(table.column_names)})")

    version = registry.allocate_version(name)
    vdir = registry.version_dir(name, version)
    job_id = uuid.uuid4().hex

    train_parquet = vdir / registry.TRAIN_PARQUET
    pq.write_table(table, train_parquet)

    registry.write_config(
        name,
        version,
        {
            "job_id": job_id,
            "name": name,
            "version": version,
            "predictor": opts.predictor,
            "label": opts.label,
            "train_parquet": str(train_parquet),
            "problem_type": opts.problem_type,
            "eval_metric": opts.eval_metric,
            "presets": opts.presets,
            "time_limit": opts.time_limit,
            "included_model_types": list(opts.included_models),
            "excluded_model_types": list(opts.excluded_models),
            "prediction_length": opts.prediction_length,
            "item_id_column": opts.item_id_column,
            "timestamp_column": opts.timestamp_column,
        },
    )
    # Mark running up front so the ag_jobs table is consistent the instant
    # ag_train returns, before the subprocess has imported AutoGluon.
    status: dict[str, Any] = {
        "job_id": job_id,
        "model_name": name,
        "version": version,
        "predictor": opts.predictor,
        "problem_type": opts.problem_type,
        "eval_metric": opts.eval_metric,
        "status": "running",
        "started_at": registry.utcnow_iso(),
    }
    registry.write_status(name, version, status)

    proc = _spawn(vdir / registry.CONFIG_JSON, vdir / "train.log")
    if not wait:
        return status
    proc.wait()
    final = registry.read_status(name, version)
    if final.get("status") not in ("succeeded", "failed"):
        # The child died before it could record an outcome (killed, OOM, bad interpreter).
        log_tail = (vdir / "train.log").read_text(errors="replace")[-2000:]
        final = {
            **status,
            "status": "failed",
            "finished_at": registry.utcnow_iso(),
            "error": f"training process exited with code {proc.returncode}: {log_tail.strip()}",
        }
        registry.write_status(name, version, final)
    return final


# ---------------------------------------------------------------------------
# Demo models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DemoModel:
    """A model trained on demand from a built-in sample dataset."""

    dataset: str
    options: TrainOptions


DEMO_MODELS: dict[str, DemoModel] = {
    "iris_demo": DemoModel(
        "iris",
        TrainOptions(label="species", time_limit=60, included_models=("RF", "XT")),
    ),
    "diabetes_demo": DemoModel(
        "diabetes",
        TrainOptions(label="progression", time_limit=60, included_models=("RF", "XT")),
    ),
    "demand_demo": DemoModel(
        "demand",
        TrainOptions(
            label="target",
            predictor="timeseries",
            time_limit=60,
            prediction_length=7,
            included_models=("SeasonalNaive", "Naive"),
        ),
    ),
}


def _has_succeeded(name: str) -> bool:
    """Whether ``name`` has at least one succeeded version."""
    return any(registry.read_status(name, v).get("status") == "succeeded" for v in registry.list_versions(name))


def ensure_demo_model(name: str) -> None:
    """Train the demo model ``name`` (synchronously, once) if it has no usable version.

    A no-op for any other model name. A cross-process lock makes concurrent
    callers wait for one training run instead of each starting their own.
    """
    demo = DEMO_MODELS.get(name)
    if demo is None or _has_succeeded(name):
        return
    with registry.name_lock(name):
        if _has_succeeded(name):
            return
        result = start_training(name, samples.load(demo.dataset), demo.options, wait=True)
        if result.get("status") != "succeeded":
            raise RuntimeError(f"could not train the demo model {name!r}: {result.get('error')}")
