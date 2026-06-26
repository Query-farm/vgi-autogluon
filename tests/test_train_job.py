"""Tests for the detached training runner with a mocked AutoGluon.tabular."""

from __future__ import annotations

import json
import sys
import types

import pandas as pd
import pytest

from vgi_autogluon import registry, train_job


class _FakeTabularPredictor:
    def __init__(self, label, path, problem_type=None, eval_metric=None):
        self.label = label
        self.path = path
        self.problem_type = problem_type or "binary"
        self.eval_metric = eval_metric or "accuracy"
        self.class_labels = ["no", "yes"]

    def fit(self, **kwargs):
        import os

        os.makedirs(self.path, exist_ok=True)
        return self

    def leaderboard(self, silent=True):
        return pd.DataFrame({"model": ["m1", "m2"], "score_val": [0.80, 0.91]})

    def feature_importance(self, df):
        return pd.DataFrame({"importance": [0.5, 0.2]}, index=["f1", "f2"])


@pytest.fixture
def fake_autogluon_tabular(monkeypatch):
    pkg = types.ModuleType("autogluon")
    tab = types.ModuleType("autogluon.tabular")
    tab.TabularPredictor = _FakeTabularPredictor
    monkeypatch.setitem(sys.modules, "autogluon", pkg)
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tab)


def _write_config(name, label="y"):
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
    }
    cfg_path = vdir / registry.CONFIG_JSON
    cfg_path.write_text(json.dumps(config))
    return version, cfg_path


def test_train_job_success_writes_meta_and_leaderboard(fake_autogluon_tabular):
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


def test_train_job_failure_records_traceback(fake_autogluon_tabular, monkeypatch):
    version, cfg_path = _write_config("boom")

    def _explode(self, **kwargs):
        raise RuntimeError("fit blew up")

    monkeypatch.setattr(_FakeTabularPredictor, "fit", _explode)
    rc = train_job._run(str(cfg_path))
    assert rc == 1

    status = registry.read_status("boom", version)
    assert status["status"] == "failed"
    assert "fit blew up" in status["error"]
    assert "Traceback" in status["traceback"]


def test_unknown_predictor_type_fails(fake_autogluon_tabular):
    version, cfg_path = _write_config("weird")
    cfg = json.loads(cfg_path.read_text())
    cfg["predictor"] = "nonsense"
    cfg_path.write_text(json.dumps(cfg))
    assert train_job._run(str(cfg_path)) == 1
    assert registry.read_status("weird", version)["status"] == "failed"
