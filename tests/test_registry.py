"""Tests for the filesystem model registry (no AutoGluon involved)."""

from __future__ import annotations

import pytest

from vgi_autogluon import registry


@pytest.mark.parametrize("bad", ["", " ", "../escape", "a/b", ".hidden", "x" * 200])
def test_validate_name_rejects_bad(bad):
    with pytest.raises(ValueError):
        registry.validate_name(bad)


@pytest.mark.parametrize("good", ["churn", "model_1", "a.b-c", "X"])
def test_validate_name_accepts_good(good):
    assert registry.validate_name(good) == good


def test_allocate_version_increments_and_never_overwrites():
    v1 = registry.allocate_version("m")
    v2 = registry.allocate_version("m")
    v3 = registry.allocate_version("m")
    assert [v1, v2, v3] == [1, 2, 3]
    assert registry.list_versions("m") == [1, 2, 3]
    # The dirs really exist and are distinct.
    assert registry.version_dir("m", 1) != registry.version_dir("m", 2)


def test_format_version_zero_pads():
    assert registry.format_version(7) == "v00007"


def test_status_and_meta_roundtrip():
    v = registry.allocate_version("m")
    registry.write_status("m", v, {"status": "running", "job_id": "j1"})
    assert registry.read_status("m", v)["status"] == "running"
    registry.write_meta("m", v, {"predictor": "tabular", "best_score": 0.9})
    assert registry.read_meta("m", v)["best_score"] == 0.9


def test_resolve_version_picks_latest_succeeded():
    for _ in range(3):
        registry.allocate_version("m")
    registry.write_status("m", 1, {"status": "succeeded"})
    registry.write_status("m", 2, {"status": "failed"})
    registry.write_status("m", 3, {"status": "running"})
    # latest *succeeded* is version 1, not the higher running/failed ones
    assert registry.resolve_version("m") == 1
    # explicit version is honored even if not succeeded
    assert registry.resolve_version("m", 3) == 3


def test_resolve_version_raises_without_success():
    registry.allocate_version("m")
    registry.write_status("m", 1, {"status": "running"})
    with pytest.raises(ValueError):
        registry.resolve_version("m")


def test_list_jobs_and_models():
    registry.allocate_version("churn")
    registry.write_status("churn", 1, {"status": "succeeded", "job_id": "j", "predictor": "tabular"})
    registry.write_meta("churn", 1, {"predictor": "tabular", "label": "y", "best_score": 0.88})

    jobs = registry.list_jobs()
    assert len(jobs) == 1 and jobs[0].model_name == "churn" and jobs[0].status == "succeeded"

    models = registry.list_models()
    assert models == [
        {
            "model_name": "churn",
            "version": 1,
            "predictor": "tabular",
            "label": "y",
            "problem_type": None,
            "eval_metric": None,
            "best_score": 0.88,
            "num_versions": 1,
            "created_at": None,
        }
    ]


def test_list_jobs_filter_by_name():
    for name in ("a", "b"):
        registry.allocate_version(name)
        registry.write_status(name, 1, {"status": "succeeded"})
    assert {j.model_name for j in registry.list_jobs("a")} == {"a"}


def test_delete_model_version_and_whole():
    for _ in range(2):
        registry.allocate_version("m")
    assert registry.delete_model("m", 1) == 1
    assert registry.list_versions("m") == [2]
    assert registry.delete_model("m") == 1
    assert registry.list_versions("m") == []
