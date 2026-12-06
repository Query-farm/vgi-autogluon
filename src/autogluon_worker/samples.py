"""Small built-in datasets for trying the worker without loading your own data.

* ``iris``: Fisher's iris measurements (150 rows, 3 species), multiclass.
* ``diabetes``: the scikit-learn diabetes progression data (442 rows), regression.
* ``demand``: synthetic daily unit sales for three stores over 90 days, with a
  weekly cycle and a trend, for time-series forecasting.

``iris`` and ``diabetes`` ship inside scikit-learn (already installed with
AutoGluon), so nothing is downloaded. ``demand`` is generated deterministically.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import pyarrow as pa

from .meta import column

DATASETS = ("iris", "diabetes", "demand")

_IRIS_SPECIES = ("setosa", "versicolor", "virginica")
_IRIS_FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
_DIABETES_FEATURES = ("age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6")
DEMAND_STORES = ("store_a", "store_b", "store_c")
DEMAND_DAYS = 90
DEMAND_START = datetime(2026, 1, 1)

DUCKDB_TYPES = {
    **dict.fromkeys(_IRIS_FEATURES + _DIABETES_FEATURES + ("progression", "target"), "DOUBLE"),
    "species": "VARCHAR",
    "item_id": "VARCHAR",
    "timestamp": "TIMESTAMP",
}

SCHEMAS: dict[str, pa.Schema] = {
    "iris": pa.schema(
        [column(f, pa.float64(), f"{f.replace('_', ' ').capitalize()} in centimetres.") for f in _IRIS_FEATURES]
        + [column("species", pa.string(), "Iris species: setosa, versicolor or virginica.")]
    ),
    "diabetes": pa.schema(
        [
            column(f, pa.float64(), f"Baseline variable {f}, mean-centred and scaled (scikit-learn form).")
            for f in _DIABETES_FEATURES
        ]
        + [column("progression", pa.float64(), "Disease progression one year after baseline (the target).")]
    ),
    "demand": pa.schema(
        [
            column("item_id", pa.string(), "Store identifier (one time series per store)."),
            column("timestamp", pa.timestamp("us"), "Day of the observation."),
            column("target", pa.float64(), "Units sold that day."),
        ]
    ),
}


def _iris() -> dict[str, list[Any]]:
    """Return the iris data as columns."""
    from sklearn.datasets import load_iris

    data = load_iris()
    cols: dict[str, list[Any]] = {
        f: [round(float(row[i]), 1) for row in data.data] for i, f in enumerate(_IRIS_FEATURES)
    }
    cols["species"] = [_IRIS_SPECIES[int(t)] for t in data.target]
    return cols


def _diabetes() -> dict[str, list[Any]]:
    """Return the diabetes data as columns."""
    from sklearn.datasets import load_diabetes

    data = load_diabetes()
    cols: dict[str, list[Any]] = {f: [float(row[i]) for row in data.data] for i, f in enumerate(_DIABETES_FEATURES)}
    cols["progression"] = [float(t) for t in data.target]
    return cols


def _demand() -> dict[str, list[Any]]:
    """Generate the synthetic store-demand series (weekly cycle plus trend)."""
    cols: dict[str, list[Any]] = {"item_id": [], "timestamp": [], "target": []}
    for k, store in enumerate(DEMAND_STORES):
        for day in range(DEMAND_DAYS):
            cols["item_id"].append(store)
            cols["timestamp"].append(DEMAND_START + timedelta(days=day))
            weekly = 20.0 * math.sin(2 * math.pi * day / 7)
            cols["target"].append(round(100.0 + 25.0 * k + weekly + 0.5 * day, 2))
    return cols


_BUILDERS = {"iris": _iris, "diabetes": _diabetes, "demand": _demand}


def load(name: str) -> pa.Table:
    """Return the named sample dataset as an Arrow table."""
    if name not in _BUILDERS:
        raise ValueError(f"unknown sample dataset {name!r}; choose one of {', '.join(DATASETS)}")
    return pa.Table.from_pydict(_BUILDERS[name](), schema=SCHEMAS[name])
