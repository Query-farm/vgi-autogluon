"""Shared test fixtures.

AutoGluon is never installed in CI for these tests (it's multi-GB); the ML
boundary is mocked. These fakes drive the VGI table-function lifecycle
(bind → process/sink → combine → finalize/source) in-process without the RPC
transport, which is enough to exercise all of the worker's own logic.
"""

from __future__ import annotations

import types
from typing import Any

import pyarrow as pa
import pytest


@pytest.fixture(autouse=True)
def model_base(tmp_path, monkeypatch):
    """Point the registry at a fresh temp dir for every test."""
    base = tmp_path / "models"
    monkeypatch.setenv("AG_MODEL_BASE", str(base))
    # Drop the predictor LRU between tests so a stale fake never leaks across.
    from vgi_autogluon import worker

    worker._PRED_CACHE.clear()
    return base


class FakeStorage:
    """Minimal append-only log store matching the BoundStorage surface used."""

    def __init__(self) -> None:
        self.logs: dict[bytes, list[tuple[int, bytes]]] = {}

    def state_append(self, ns: bytes, key: bytes, value: bytes) -> int:
        lst = self.logs.setdefault(ns, [])
        lst.append((len(lst), value))
        return len(lst) - 1

    def state_log_scan(self, ns: bytes, key: bytes, after_id: int = -1, limit: int | None = None):
        rows = [(i, v) for (i, v) in self.logs.get(ns, []) if i > after_id]
        return rows[:limit] if limit is not None else rows


def _ns(**kw: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(**kw)


def run_buffered(func_cls, args, input_table: pa.Table) -> tuple[pa.Schema, pa.Table]:
    """Drive a ``_BufferedIO`` function end to end and return (schema, output)."""
    storage = FakeStorage()
    bind = func_cls.on_bind(_ns(args=args, bind_call=_ns(input_schema=input_table.schema)))
    params = _ns(args=args, storage=storage, execution_id=b"exec", output_schema=bind.output_schema)

    for batch in input_table.to_batches():
        func_cls.process(batch, params)
    func_cls.combine([b"exec"], params)

    state = func_cls.initial_finalize_state(b"exec", params)
    collected: list[pa.RecordBatch] = []

    class _Out:
        finished = False

        def emit(self, b: pa.RecordBatch) -> None:
            collected.append(b)

        def finish(self) -> None:
            self.finished = True

    out = _Out()
    for _ in range(10_000):
        out.finished = False
        func_cls.finalize(params, b"exec", state, out)
        if out.finished:
            break
    table = pa.Table.from_batches(collected) if collected else bind.output_schema.empty_table()
    return bind.output_schema, table


def run_single_shot(func_cls, args) -> tuple[pa.Schema, pa.Table]:
    """Drive a ``_SingleShotTable`` function and return (schema, output)."""
    bind = func_cls.on_bind(_ns(args=args, bind_call=_ns(input_schema=None)))
    params = _ns(args=args, output_schema=bind.output_schema)
    state = func_cls.initial_state(params)
    collected: list[pa.RecordBatch] = []

    class _Out:
        finished = False

        def emit(self, b: pa.RecordBatch) -> None:
            collected.append(b)

        def finish(self) -> None:
            self.finished = True

    out = _Out()
    for _ in range(10_000):
        out.finished = False
        func_cls.process(params, state, out)
        if out.finished:
            break
    table = pa.Table.from_batches(collected) if collected else bind.output_schema.empty_table()
    return bind.output_schema, table
