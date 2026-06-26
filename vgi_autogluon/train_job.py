"""Detached training runner — one process per ``ag_train`` call.

Invoked by the worker as ``python -m vgi_autogluon.train_job <config.json>`` (or
via the ``vgi-autogluon-train-job`` console script). The worker spawns it with
``Popen`` and never waits; this process is the only thing that imports the heavy
AutoGluon predictors. All communication back to the worker is through files in
the version directory: ``status.json`` (running → succeeded/failed),
``meta.json``, ``leaderboard.parquet``, ``feature_importance.parquet``.

The config is the dict ``ag_train`` wrote via ``registry.write_config``; see
``_run`` for the keys it consumes.
"""

from __future__ import annotations

import sys
import traceback
from typing import Any

from vgi_autogluon import registry


def _require_extra(module: str, extra: str) -> Any:
    """Import an optional AutoGluon submodule, or raise a clear install hint."""
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            f"predictor needs the '{extra}' extra; install with: pip install 'vgi-autogluon[{extra}]'"
        ) from exc


# ---------------------------------------------------------------------------
# Per-predictor training
# ---------------------------------------------------------------------------


def _train_tabular(cfg: dict[str, Any], pred_dir: str, df: Any) -> dict[str, Any]:
    from autogluon.tabular import TabularPredictor

    predictor = TabularPredictor(
        label=cfg["label"],
        path=pred_dir,
        problem_type=cfg.get("problem_type"),
        eval_metric=cfg.get("eval_metric"),
    )
    predictor.fit(
        train_data=df,
        time_limit=cfg.get("time_limit"),
        presets=cfg.get("presets") or "medium_quality",
        excluded_model_types=cfg.get("excluded_model_types") or [],
        hyperparameters=cfg.get("hyperparameters"),
    )

    version = cfg["version"]
    name = cfg["name"]
    vdir = registry.version_dir(name, version)

    lb = predictor.leaderboard(silent=True)
    lb.to_parquet(vdir / registry.LEADERBOARD_PARQUET)
    best_score = float(lb["score_val"].max()) if "score_val" in lb.columns and len(lb) else None

    try:
        fi = predictor.feature_importance(df)
        fi.reset_index().to_parquet(vdir / registry.FEATURE_IMPORTANCE_PARQUET)
    except Exception as exc:  # feature importance is best-effort, never fatal
        print(f"feature_importance skipped: {exc}", file=sys.stderr)

    class_labels = getattr(predictor, "class_labels", None)
    return {
        "problem_type": predictor.problem_type,
        "eval_metric": str(predictor.eval_metric),
        "classes": [str(c) for c in class_labels] if class_labels is not None else None,
        "best_score": best_score,
    }


def _train_timeseries(cfg: dict[str, Any], pred_dir: str, df: Any) -> dict[str, Any]:
    ts = _require_extra("autogluon.timeseries", "timeseries")
    TimeSeriesPredictor = ts.TimeSeriesPredictor
    TimeSeriesDataFrame = ts.TimeSeriesDataFrame

    tsdf = TimeSeriesDataFrame.from_data_frame(
        df,
        id_column=cfg["item_id_column"],
        timestamp_column=cfg["timestamp_column"],
    )
    predictor = TimeSeriesPredictor(
        prediction_length=cfg.get("prediction_length", 1),
        target=cfg["label"],
        path=pred_dir,
        eval_metric=cfg.get("eval_metric"),
    )
    predictor.fit(tsdf, time_limit=cfg.get("time_limit"), presets=cfg.get("presets") or "medium_quality")

    vdir = registry.version_dir(cfg["name"], cfg["version"])
    lb = predictor.leaderboard(tsdf)
    lb.to_parquet(vdir / registry.LEADERBOARD_PARQUET)
    best_score = float(lb["score_val"].max()) if "score_val" in lb.columns and len(lb) else None
    return {
        "problem_type": "timeseries",
        "eval_metric": str(predictor.eval_metric),
        "classes": None,
        "best_score": best_score,
        "prediction_length": predictor.prediction_length,
        "quantile_levels": list(getattr(predictor, "quantile_levels", []) or []),
    }


def _train_multimodal(cfg: dict[str, Any], pred_dir: str, df: Any) -> dict[str, Any]:
    mm = _require_extra("autogluon.multimodal", "multimodal")
    MultiModalPredictor = mm.MultiModalPredictor

    predictor = MultiModalPredictor(
        label=cfg["label"],
        path=pred_dir,
        problem_type=cfg.get("problem_type"),
        eval_metric=cfg.get("eval_metric"),
    )
    predictor.fit(train_data=df, time_limit=cfg.get("time_limit"))

    class_labels = getattr(predictor, "class_labels", None)
    return {
        "problem_type": getattr(predictor, "problem_type", cfg.get("problem_type")),
        "eval_metric": str(getattr(predictor, "eval_metric", cfg.get("eval_metric"))),
        "classes": [str(c) for c in class_labels] if class_labels is not None else None,
        "best_score": None,
    }


_TRAINERS = {
    "tabular": _train_tabular,
    "timeseries": _train_timeseries,
    "multimodal": _train_multimodal,
}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _run(config_path: str) -> int:
    import json
    from pathlib import Path

    cfg = json.loads(Path(config_path).read_text())
    name, version = cfg["name"], cfg["version"]
    predictor_type = cfg["predictor"]

    base_status = {
        "job_id": cfg["job_id"],
        "model_name": name,
        "version": version,
        "predictor": predictor_type,
        "problem_type": cfg.get("problem_type"),
        "eval_metric": cfg.get("eval_metric"),
        "started_at": registry.utcnow_iso(),
    }
    registry.write_status(name, version, {**base_status, "status": "running"})

    try:
        import pandas as pd

        df = pd.read_parquet(cfg["train_parquet"])
        trainer = _TRAINERS.get(predictor_type)
        if trainer is None:
            raise ValueError(f"unknown predictor type {predictor_type!r}")

        result = trainer(cfg, str(registry.predictor_dir(name, version)), df)

        meta = {
            "predictor": predictor_type,
            "label": cfg["label"],
            "input_columns": list(df.columns),
            "num_train_rows": int(len(df)),
            "created_at": registry.utcnow_iso(),
            **result,
        }
        registry.write_meta(name, version, meta)
        registry.write_status(
            name,
            version,
            {
                **base_status,
                "status": "succeeded",
                "finished_at": registry.utcnow_iso(),
                "best_score": result.get("best_score"),
            },
        )
        return 0
    except Exception as exc:
        registry.write_status(
            name,
            version,
            {
                **base_status,
                "status": "failed",
                "finished_at": registry.utcnow_iso(),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        print(f"training failed: {exc}", file=sys.stderr)
        return 1


def main() -> None:
    """Console entry point: ``vgi-autogluon-train-job <config.json>``."""
    if len(sys.argv) != 2:
        print("usage: vgi-autogluon-train-job <config.json>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(_run(sys.argv[1]))


if __name__ == "__main__":
    main()
