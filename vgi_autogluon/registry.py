"""Filesystem-backed model registry and job state for the AutoGluon VGI worker.

This module deliberately imports **no** AutoGluon (or pandas) so the serving
worker can ``import`` it cheaply; the heavy ML deps are only pulled into the
detached training subprocess (``train_job.py``) and the predict path.

Layout under ``AG_MODEL_BASE`` (env, default ``./ag_models``):

    <base>/<name>/<version>/
        predictor/              # the AutoGluon predictor directory
        train.parquet           # staged training data (input to the job)
        config.json             # the resolved training config the job ran with
        status.json             # job state: running | succeeded | failed
        meta.json               # model metadata (written on success)
        leaderboard.parquet     # per-model scores (tabular/timeseries)
        feature_importance.parquet

``<version>`` is a zero-padded integer (``v00001``). Versions are **never
overwritten**: ``allocate_version`` atomically claims the next free integer via
``os.mkdir`` (which fails if the dir exists), so two concurrent trains of the
same name get distinct versions.

The training subprocess and the worker never share in-process state — the
filesystem (``status.json``) is the entire IPC channel between them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PredictorType = Literal["tabular", "timeseries", "multimodal"]
JobStatus = Literal["running", "succeeded", "failed"]

_VERSION_RE = re.compile(r"^v(\d+)$")
_VERSION_WIDTH = 5

# A model name becomes a single path segment, so it must not let a caller
# escape the base directory or smuggle in separators. Single-tenant trust still
# means "don't let a typo write to /etc"; this is path confinement, not authz.
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

# Reserved filenames inside a version directory.
PREDICTOR_DIRNAME = "predictor"
TRAIN_PARQUET = "train.parquet"
CONFIG_JSON = "config.json"
STATUS_JSON = "status.json"
META_JSON = "meta.json"
LEADERBOARD_PARQUET = "leaderboard.parquet"
FEATURE_IMPORTANCE_PARQUET = "feature_importance.parquet"


def model_base() -> Path:
    """Return the configured registry root, creating it if needed."""
    base = Path(os.environ.get("AG_MODEL_BASE", "./ag_models")).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def utcnow_iso() -> str:
    """Current UTC time as an ISO-8601 string (the registry's timestamp format)."""
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# Name & path validation
# ---------------------------------------------------------------------------


def validate_name(name: str) -> str:
    """Validate a model name and return it unchanged.

    Names must match ``[A-Za-z0-9][A-Za-z0-9._-]{0,127}`` — no path separators,
    no ``..``, no leading dot. Raises ``ValueError`` otherwise.
    """
    if not _NAME_RE.match(name or "") or ".." in name:
        raise ValueError(
            f"invalid model name {name!r}: must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}} (no path separators, no '..')"
        )
    return name


def format_version(version: int) -> str:
    """Render an integer version as its zero-padded directory name (``v00001``)."""
    return f"v{version:0{_VERSION_WIDTH}d}"


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def model_dir(name: str) -> Path:
    """Directory holding all versions of ``name``."""
    return model_base() / validate_name(name)


def version_dir(name: str, version: int) -> Path:
    """Directory for one ``(name, version)``."""
    return model_dir(name) / format_version(version)


def predictor_dir(name: str, version: int) -> Path:
    """Directory the AutoGluon predictor was saved into."""
    return version_dir(name, version) / PREDICTOR_DIRNAME


# ---------------------------------------------------------------------------
# Version enumeration & allocation
# ---------------------------------------------------------------------------


def list_versions(name: str) -> list[int]:
    """Return all existing version integers for ``name``, ascending."""
    d = model_dir(name)
    if not d.is_dir():
        return []
    out: list[int] = []
    for child in d.iterdir():
        m = _VERSION_RE.match(child.name)
        if child.is_dir() and m:
            out.append(int(m.group(1)))
    return sorted(out)


def allocate_version(name: str) -> int:
    """Atomically claim the next free version for ``name`` and create its dir.

    Uses ``mkdir`` without ``exist_ok`` so a lost race (two trains, same name,
    same instant) raises ``FileExistsError`` for the loser, which retries the
    next integer. Returns the claimed version integer.
    """
    validate_name(name)
    model_dir(name).mkdir(parents=True, exist_ok=True)
    candidate = (max(list_versions(name), default=0)) + 1
    while True:
        try:
            version_dir(name, candidate).mkdir()
            return candidate
        except FileExistsError:
            candidate += 1


def resolve_version(name: str, version: int | None = None) -> int:
    """Resolve ``version`` to a concrete integer.

    ``None`` resolves to the latest **succeeded** version. Raises ``ValueError``
    if the name/version is unknown or has no succeeded version.
    """
    validate_name(name)
    if version is not None:
        if version not in list_versions(name):
            raise ValueError(f"model {name!r} has no version {version}")
        return version
    succeeded = [v for v in list_versions(name) if read_status(name, v).get("status") == "succeeded"]
    if not succeeded:
        raise ValueError(f"model {name!r} has no succeeded version (versions present: {list_versions(name) or 'none'})")
    return max(succeeded)


# ---------------------------------------------------------------------------
# JSON sidecar read/write (status, meta, config)
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON via a temp file + rename so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, path)


def write_status(name: str, version: int, status: dict[str, Any]) -> None:
    """Persist the job ``status.json`` for ``(name, version)``."""
    _write_json_atomic(version_dir(name, version) / STATUS_JSON, status)


def read_status(name: str, version: int) -> dict[str, Any]:
    """Read the job ``status.json`` for ``(name, version)`` (``{}`` if absent)."""
    return _read_json(version_dir(name, version) / STATUS_JSON)


def write_meta(name: str, version: int, meta: dict[str, Any]) -> None:
    """Persist model ``meta.json`` for ``(name, version)``."""
    _write_json_atomic(version_dir(name, version) / META_JSON, meta)


def read_meta(name: str, version: int) -> dict[str, Any]:
    """Read model ``meta.json`` for ``(name, version)`` (``{}`` if absent)."""
    return _read_json(version_dir(name, version) / META_JSON)


def write_config(name: str, version: int, config: dict[str, Any]) -> None:
    """Persist the resolved training ``config.json`` the job will run with."""
    _write_json_atomic(version_dir(name, version) / CONFIG_JSON, config)


def read_config(name: str, version: int) -> dict[str, Any]:
    """Read the training ``config.json`` for ``(name, version)``."""
    return _read_json(version_dir(name, version) / CONFIG_JSON)


# ---------------------------------------------------------------------------
# Job records (the rows ag_jobs() returns)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class JobRecord:
    """One ``(name, version)`` training job, as surfaced by ``ag_jobs``."""

    job_id: str
    model_name: str
    version: int
    predictor: str
    status: str
    problem_type: str | None
    eval_metric: str | None
    best_score: float | None
    started_at: str | None
    finished_at: str | None
    error: str | None


def _job_from_status(name: str, version: int, status: dict[str, Any]) -> JobRecord:
    return JobRecord(
        job_id=status.get("job_id", f"{name}/{format_version(version)}"),
        model_name=name,
        version=version,
        predictor=status.get("predictor", "unknown"),
        status=status.get("status", "unknown"),
        problem_type=status.get("problem_type"),
        eval_metric=status.get("eval_metric"),
        best_score=status.get("best_score"),
        started_at=status.get("started_at"),
        finished_at=status.get("finished_at"),
        error=status.get("error"),
    )


def list_jobs(name: str | None = None) -> list[JobRecord]:
    """List all training jobs (optionally filtered to one model name).

    Ordered by start time descending (most recent first), unknown times last.
    """
    base = model_base()
    names = [name] if name is not None else [p.name for p in base.iterdir() if p.is_dir()]
    jobs: list[JobRecord] = []
    for n in names:
        try:
            validate_name(n)
        except ValueError:
            continue
        for v in list_versions(n):
            status = read_status(n, v)
            if status:
                jobs.append(_job_from_status(n, v, status))
    jobs.sort(key=lambda j: j.started_at or "", reverse=True)
    return jobs


def list_models() -> list[dict[str, Any]]:
    """List the latest-succeeded metadata for every registered model.

    One row per model name (its latest succeeded version), with the metadata
    written at train time. Models with no succeeded version are skipped.
    """
    base = model_base()
    out: list[dict[str, Any]] = []
    for p in sorted(base.iterdir()):
        if not p.is_dir():
            continue
        name = p.name
        try:
            version = resolve_version(name)
        except ValueError:
            continue
        meta = read_meta(name, version)
        out.append(
            {
                "model_name": name,
                "version": version,
                "predictor": meta.get("predictor"),
                "label": meta.get("label"),
                "problem_type": meta.get("problem_type"),
                "eval_metric": meta.get("eval_metric"),
                "best_score": meta.get("best_score"),
                "num_versions": len(list_versions(name)),
                "created_at": meta.get("created_at"),
            }
        )
    return out


def delete_model(name: str, version: int | None = None) -> int:
    """Delete one version (or the whole model when ``version`` is None).

    Returns the number of version directories removed.
    """
    validate_name(name)
    if version is not None:
        d = version_dir(name, version)
        if not d.is_dir():
            return 0
        shutil.rmtree(d)
        return 1
    d = model_dir(name)
    if not d.is_dir():
        return 0
    removed = len(list_versions(name))
    shutil.rmtree(d)
    return removed
