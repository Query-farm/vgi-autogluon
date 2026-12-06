"""Discovery metadata: catalog/schema tags and the per-object tag helpers.

DuckDB, coding agents and the ``vgi-lint`` metadata checker all read these
tags. Keep every object documented and ``make lint-explain`` stays at 100.

* Catalog-level tags (title, license, author, links, long description) live in
  ``CATALOG_TAGS`` below.
* Every function and table carries ``object_tags(...)``: a title, a category
  from ``SCHEMA_CATEGORIES``, search keywords, and LLM- and human-facing docs.
"""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa

CATALOG_NAME = "autogluon"

SOURCE_URL = "https://github.com/Query-farm/vgi-autogluon"

# Categories group functions in docs and agent tools. Every object's
# ``vgi.category`` must name one of these.
SCHEMA_CATEGORIES = [
    {"name": "training", "title": "Training", "description": "Train AutoGluon models from SQL rows."},
    {"name": "inference", "title": "Inference", "description": "Score rows and forecast with trained models."},
    {
        "name": "models",
        "title": "Model Registry",
        "description": "Inspect, evaluate and delete trained models and training jobs.",
    },
    {"name": "samples", "title": "Sample Data", "description": "Built-in datasets for trying the worker."},
]


def keywords_array(keywords: str) -> str:
    """Turn ``"a, b, c"`` into the JSON array string ``vgi.keywords`` requires."""
    return json.dumps([k.strip() for k in keywords.split(",") if k.strip()])


def object_tags(*, title: str, category: str, keywords: str, doc_llm: str, doc_md: str) -> dict[str, str]:
    """Build the standard per-object discovery tags."""
    if category not in {c["name"] for c in SCHEMA_CATEGORIES}:
        raise ValueError(f"unknown category {category!r}; add it to SCHEMA_CATEGORIES")
    return {
        "vgi.title": title,
        "vgi.category": category,
        "vgi.keywords": keywords_array(keywords),
        "vgi.doc_llm": doc_llm,
        "vgi.doc_md": doc_md,
    }


def column(name: str, type_: pa.DataType, comment: str, *, nullable: bool = True) -> pa.Field[Any]:
    """Build an Arrow field whose ``comment`` shows up in DuckDB's ``DESCRIBE`` and agent tools."""
    return pa.field(name, type_, nullable=nullable, metadata={b"comment": comment.encode()})


def result_columns(schema: pa.Schema, types: dict[str, str]) -> str:
    """Render ``vgi.result_columns_schema`` from an Arrow schema and DuckDB type names."""
    return json.dumps(
        [
            {
                "name": f.name,
                "type": types[f.name],
                "description": (f.metadata or {}).get(b"comment", b"").decode(),
            }
            for f in schema
        ]
    )


def md_table(rows: list[tuple[str, str, str]]) -> str:
    """Render ``(name, type, description)`` rows as a Markdown ``Name | Type | Description`` table."""
    lines = ["| Name | Type | Description |", "|---|---|---|"]
    lines += [f"| {n} | {t} | {d} |" for n, t, d in rows]
    return "\n".join(lines)


def schema_md_table(schema: pa.Schema, types: dict[str, str]) -> str:
    """Render an Arrow schema built with :func:`column` as a Markdown column table."""
    return md_table([(f.name, types[f.name], (f.metadata or {}).get(b"comment", b"").decode()) for f in schema])


CATALOG_DOC_LLM = (
    "AutoGluon AutoML from DuckDB SQL. Use it to train a classifier, regressor or time-series "
    "forecaster from the rows of any query, then apply the model to other rows, all without "
    "leaving SQL. Key concepts: a model has a name and numbered versions; each training run adds a "
    "version and never overwrites one, and prediction uses the latest succeeded version unless you "
    "pick one. Training runs in a separate process and returns a job at once (poll the job until "
    "it succeeds), or blocks with `wait := true`. Functions that take rows take them as a subquery "
    "argument. Three demo models train themselves on first use from built-in sample data, so "
    "everything can be tried immediately: `iris_demo` (multiclass, label `species`), "
    "`diabetes_demo` (regression, label `progression`) and `demand_demo` (7-day forecast per "
    "`item_id`). Models live on the worker's local disk (`AG_MODEL_BASE`). Forecasting needs the "
    "worker's timeseries extra."
)

CATALOG_DOC_MD = (
    "# AutoGluon for DuckDB\n\n"
    "**Train, evaluate and use [AutoGluon](https://auto.gluon.ai) machine-learning models "
    "without leaving SQL.** Point `ag_train` at a query and a label column; AutoGluon picks the "
    "features, fits and ensembles gradient-boosted trees, and stores a versioned model. "
    "`ag_predict` adds a `prediction` column (and class probabilities) to any rows you pass it, "
    "and `ag_forecast` turns history into a multi-step forecast with quantiles.\n\n"
    "Training runs in a background process, so a long fit never blocks the worker; pass "
    "`wait := true` for small jobs. Leaderboards, feature importances and the job history are "
    "ordinary tables you can join and filter.\n\n"
    "Try it with the built-in demo models (`iris_demo`, `diabetes_demo`, `demand_demo`), which "
    "train themselves the first time you use them. See the "
    "[VGI documentation](https://query.farm/vgi/docs/) to learn more about workers."
)

# The catalog comment is the one-line description directories show: one plain
# paragraph, no Markdown, no function list. The long overview is CATALOG_DOC_MD.
CATALOG_COMMENT = (
    "Train, score and forecast with AutoGluon AutoML models straight from DuckDB SQL, with "
    "versioned models, leaderboards and feature importances."
)

SCHEMA_COMMENT = (
    "AutoGluon training, prediction, forecasting and model-registry functions, plus built-in "
    "sample datasets and self-training demo models."
)

SCHEMA_DOC_LLM = (
    "The `main` schema holds the whole AutoGluon workflow: training from a subquery, scoring and "
    "forecasting with a trained model, a registry of models, versions and training jobs (with "
    "leaderboards and feature importances), and built-in sample datasets. Functions that consume "
    "rows take them as a subquery argument, e.g. `(SELECT * FROM my_table)`. Leading arguments such "
    "as the model name are positional-only; options are named (`name := value`). A model's "
    "version 0 means its latest succeeded version. The demo models `iris_demo`, `diabetes_demo` "
    "and `demand_demo` train themselves on first use."
)

SCHEMA_DOC_MD = (
    "## main\n\n"
    "The complete AutoGluon workflow in SQL: train a model from a query, use it on new rows, and "
    "inspect how it was built.\n\n"
    "Training runs in the background and every run adds a new model version, so you can compare "
    "versions and roll back by number. The demo models `iris_demo`, `diabetes_demo` and "
    "`demand_demo` train themselves the first time you use them, so you can try everything on the "
    "built-in sample data straight away."
)

AGENT_TEST_TASKS = [
    {
        "name": "iris_species_counts",
        "prompt": "Using the autogluon worker's built-in iris sample data, how many rows are there per species?",
    },
    {
        "name": "demand_store_days",
        "prompt": "How many days of history does each store have in the autogluon worker's demand sample dataset?",
    },
    {
        "name": "iris_demo_accuracy",
        "prompt": (
            "Score the built-in iris sample data with the iris_demo model. "
            "What fraction of rows does it classify correctly?"
        ),
    },
    {"name": "iris_top_feature", "prompt": "Which input feature matters most to the iris_demo model?"},
    {
        "name": "demand_forecast_horizon",
        "prompt": "How many days ahead does the demand_demo model forecast for store_a, and what is its mean forecast?",
    },
    {
        "name": "best_diabetes_model",
        "prompt": "Which candidate model scored best on validation for diabetes_demo, according to its leaderboard?",
    },
    {
        "name": "registered_models",
        "prompt": "After using the iris_demo model, is it listed among the worker's registered models?",
    },
    {
        "name": "train_quick_classifier",
        "prompt": (
            "Train a model named iris_quick that predicts species from the iris sample data, using only the "
            "RF and XT model types with a 30 second budget, and wait for it to finish. Did it succeed?"
        ),
    },
    {"name": "failed_jobs", "prompt": "Have any training jobs for the iris_demo model failed?"},
    {"name": "delete_scratch", "prompt": "Delete every version of the model named scratch_model."},
]

CATALOG_TAGS = {
    "vgi.title": "AutoGluon AutoML",
    "vgi.subtitle": "Train, score and forecast with AutoGluon models from DuckDB SQL.",
    "vgi.doc_llm": CATALOG_DOC_LLM,
    "vgi.doc_md": CATALOG_DOC_MD,
    "vgi.source_url": SOURCE_URL,
    "vgi.icon_url": "https://query.farm/media-kit/products/vgi/vgi-logo.png",
    "vgi.license": "0BSD",
    "vgi.author": "Query.Farm",
    "vgi.copyright": "Copyright 2026 Query.Farm LLC",
    "vgi.keywords": keywords_array(
        "autogluon, automl, machine learning, classification, regression, forecasting, time series, "
        "predict, train model, duckdb"
    ),
    "vgi.support_contact": f"{SOURCE_URL}/issues",
    "vgi.support_policy_url": f"{SOURCE_URL}#support",
    # Public analyst tasks for `vgi-lint simulate`; private graders live in vgi-agent-tests.yaml.
    "vgi.agent_test_tasks": json.dumps(AGENT_TEST_TASKS),
}
