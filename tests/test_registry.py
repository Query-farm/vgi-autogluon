"""Tests for the filesystem model registry (no AutoGluon involved)."""

from __future__ import annotations

from pathlib import Path

import pytest

from autogluon_worker import registry


@pytest.mark.parametrize("bad", ["", " ", "../escape", "a/b", ".hidden", "x" * 200])
def test_validate_name_rejects_bad(bad: str) -> None:
    with pytest.raises(ValueError):
        registry.validate_name(bad)


@pytest.mark.parametrize("good", ["churn", "model_1", "a.b-c", "X"])
def test_validate_name_accepts_good(good: str) -> None:
    assert registry.validate_name(good) == good


def test_allocate_version_increments_and_never_overwrites() -> None:
    v1 = registry.allocate_version("m")
    v2 = registry.allocate_version("m")
    v3 = registry.allocate_version("m")
    assert [v1, v2, v3] == [1, 2, 3]
    assert registry.list_versions("m") == [1, 2, 3]
    # The dirs really exist and are distinct.
    assert registry.version_dir("m", 1) != registry.version_dir("m", 2)


def test_format_version_zero_pads() -> None:
    assert registry.format_version(7) == "v00007"


def test_status_and_meta_roundtrip() -> None:
    v = registry.allocate_version("m")
    registry.write_status("m", v, {"status": "running", "job_id": "j1"})
    assert registry.read_status("m", v)["status"] == "running"
    registry.write_meta("m", v, {"predictor": "tabular", "best_score": 0.9})
    assert registry.read_meta("m", v)["best_score"] == 0.9


def test_resolve_version_picks_latest_succeeded() -> None:
    for _ in range(3):
        registry.allocate_version("m")
    registry.write_status("m", 1, {"status": "succeeded"})
    registry.write_status("m", 2, {"status": "failed"})
    registry.write_status("m", 3, {"status": "running"})
    # latest *succeeded* is version 1, not the higher running/failed ones
    assert registry.resolve_version("m") == 1
    # explicit version is honored even if not succeeded
    assert registry.resolve_version("m", 3) == 3


def test_resolve_version_raises_without_success() -> None:
    registry.allocate_version("m")
    registry.write_status("m", 1, {"status": "running"})
    with pytest.raises(ValueError):
        registry.resolve_version("m")


def test_list_jobs_and_models() -> None:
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


def test_list_jobs_filter_by_name() -> None:
    for name in ("a", "b"):
        registry.allocate_version(name)
        registry.write_status(name, 1, {"status": "succeeded"})
    assert {j.model_name for j in registry.list_jobs("a")} == {"a"}


def test_delete_model_version_and_whole() -> None:
    for _ in range(2):
        registry.allocate_version("m")
    assert registry.delete_model("m", 1) == 1
    assert registry.list_versions("m") == [2]
    assert registry.delete_model("m") == 1
    assert registry.list_versions("m") == []


def test_default_model_base_is_per_user(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AG_MODEL_BASE")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    base = registry.model_base()
    assert base.is_dir()
    assert base.parts[-2:] == ("vgi-autogluon", "models")


def test_lock_dirs_are_not_models() -> None:
    with registry.name_lock("m"):
        assert (registry.model_base() / ".locks" / "m.lock").is_dir()
    assert not (registry.model_base() / ".locks" / "m.lock").exists()
    assert registry.list_models() == []
    assert registry.list_jobs() == []


def test_stale_lock_is_broken() -> None:
    import os

    lock = registry.model_base() / ".locks" / "m.lock"
    lock.mkdir(parents=True)
    os.utime(lock, (0, 0))
    with registry.name_lock("m", timeout=1):
        pass
