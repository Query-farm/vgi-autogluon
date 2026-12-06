"""Tests for the detached training runner with a mocked AutoGluon.tabular."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from autogluon_worker import registry, train_job


class _FakeTabularPredictor:
    fit_kwargs: dict[str, Any] = {}

    def __init__(self, label: str, path: str, problem_type: str | None = None, eval_metric: str | None = None) -> None:
        self.label = label
        self.path = path
        self.problem_type = problem_type or "binary"
        self.eval_metric = eval_metric or "accuracy"
        self.class_labels = ["no", "yes"]

    def fit(self, **kwargs: Any) -> _FakeTabularPredictor:
        import os

        _FakeTabularPredictor.fit_kwargs = kwargs
        os.makedirs(self.path, exist_ok=True)
        return self

    def leaderboard(self, silent: bool = True) -> pd.DataFrame:
        return pd.DataFrame({"model": ["m1", "m2"], "score_val": [0.80, 0.91]})

    def feature_importance(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"importance": [0.5, 0.2]}, index=["f1", "f2"])


@pytest.fixture
def fake_autogluon_tabular(monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = types.ModuleType("autogluon")
    tab = types.ModuleType("autogluon.tabular")
    tab.TabularPredictor = _FakeTabularPredictor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "autogluon", pkg)
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tab)


def _write_config(name: str, label: str = "y", **extra: Any) -> tuple[int, Path]:
    version = registry.allocate_version(name)
    vdir = registry.version_dir(name, version)
    train_parquet = vdir / registry.TRAIN_PARQUET
    pd.DataFrame({"f1": [1, 2, 3], "f2": [4, 5, 6], label: ["no", "yes", "no"]}).to_parquet(train_parquet)
    config = {
        "job_id": "job123",
        "name": name,
        "version": version,
        "predictor": "tabular",
        "label": label,
        "train_parquet": str(train_parquet),
        "problem_type": None,
        "eval_metric": None,
        "presets": "medium_quality",
        "time_limit": 30,
        "excluded_model_types": [],
        **extra,
    }
    cfg_path = vdir / registry.CONFIG_JSON
    cfg_path.write_text(json.dumps(config))
    return version, cfg_path


def test_train_job_success_writes_meta_and_leaderboard(fake_autogluon_tabular: None) -> None:
    version, cfg_path = _write_config("churn")
    rc = train_job._run(str(cfg_path))
    assert rc == 0

    status = registry.read_status("churn", version)
    assert status["status"] == "succeeded"
    assert status["best_score"] == pytest.approx(0.91)

    meta = registry.read_meta("churn", version)
    assert meta["predictor"] == "tabular"
    assert meta["classes"] == ["no", "yes"]
    assert meta["label"] == "y"
    assert (registry.version_dir("churn", version) / registry.LEADERBOARD_PARQUET).is_file()
    assert (registry.version_dir("churn", version) / registry.FEATURE_IMPORTANCE_PARQUET).is_file()


def test_train_job_failure_records_traceback(fake_autogluon_tabular: None, monkeypatch: pytest.MonkeyPatch) -> None:
    version, cfg_path = _write_config("boom")

    def _explode(self: Any, **kwargs: Any) -> None:
        raise RuntimeError("fit blew up")

    monkeypatch.setattr(_FakeTabularPredictor, "fit", _explode)
    rc = train_job._run(str(cfg_path))
    assert rc == 1

    status = registry.read_status("boom", version)
    assert status["status"] == "failed"
    assert "fit blew up" in status["error"]
    assert "Traceback" in status["traceback"]


def test_unknown_predictor_type_fails(fake_autogluon_tabular: None) -> None:
    version, cfg_path = _write_config("weird")
    cfg = json.loads(cfg_path.read_text())
    cfg["predictor"] = "nonsense"
    cfg_path.write_text(json.dumps(cfg))
    assert train_job._run(str(cfg_path)) == 1
    assert registry.read_status("weird", version)["status"] == "failed"


def test_feature_importance_has_feature_column(fake_autogluon_tabular: None) -> None:
    version, cfg_path = _write_config("fi")
    assert train_job._run(str(cfg_path)) == 0
    fi = pd.read_parquet(registry.version_dir("fi", version) / registry.FEATURE_IMPORTANCE_PARQUET)
    assert list(fi.columns[:2]) == ["feature", "importance"]
    assert fi["feature"].tolist() == ["f1", "f2"]


def test_included_models_are_passed_to_fit(fake_autogluon_tabular: None) -> None:
    _version, cfg_path = _write_config("inc", included_model_types=["GBM"])
    assert train_job._run(str(cfg_path)) == 0
    assert _FakeTabularPredictor.fit_kwargs["included_model_types"] == ["GBM"]
    assert "excluded_model_types" not in _FakeTabularPredictor.fit_kwargs
