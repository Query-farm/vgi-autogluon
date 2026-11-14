# AutoGluon notebooks

[01 · A score is not a review decision](01_scores_and_review_decisions.ipynb) trains the real AutoGluon VGI worker on a seeded synthetic binary-classification fixture, scores an independent holdout, and uses SQL to compare review workload, confusion counts, precision and recall as a cutoff changes. Saved outputs contain actual training and prediction results, not mocked ML.

## Setup and execution

Requirements: [uv](https://docs.astral.sh/uv/), a Unix-like host supporting Unix sockets, network access for Git/PyPI downloads, authorized Git access to this private worker repository, and enough disk/RAM for AutoGluon's substantial tabular dependencies. The worker runs Python 3.13 through uv; the locked notebook environment uses Python 3.13 or 3.14. Configure Git authentication through your credential manager before running; do not place tokens in notebook cells. No external ML service account or GPU is required. Keep this complete directory together; no worker checkout is needed.

```sh
cd notebooks
uv sync --locked
uv run --locked python execute.py
```

The first run downloads the worker and AutoGluon dependencies. A 60-second fitting budget excludes import/setup and optional feature-importance time; the runner allows 480 seconds per cell. Failed executions preserve the last successful default.

For an editor kernel:

```sh
uv run --locked python -m ipykernel install --user --name vgi-autogluon-notebooks --display-name "Python (vgi-autogluon notebooks)"
```

Select the kernel, open the notebook from this directory and **Restart Kernel → Run All**. The headless runner creates its own temporary kernel registration.

## Isolated experiment

```sh
uv run --locked python execute.py --parameters '{"REVIEW_THRESHOLD": 0.80}' --output-dir artifacts/threshold-80
```

Overrides require a separate output directory. The experiment copy includes assets, documentation, environment and runner. Default cutoff 0.50; experiment 0.80. Keep seed 2026 fixed and compare both fixture and score fingerprints. Retraining can vary with platform, dependency versions or available fitting time; the within-run curve evaluates one fixed set of scores. Artifacts and virtual environments are ignored.

## Portable worker and local writes

The visible ATTACH contains `launch:uvx --python 3.13 --from git+https://github.com/Query-farm/vgi-autogluon@f188f4c6bd809784f92e23692c4d2849dcb2679f --with vgi-python==0.51.0 --with autogluon.tabular==1.6.3 python -m vgi_autogluon.worker`. It resolves the [immutable remote worker revision](https://github.com/Query-farm/vgi-autogluon/tree/f188f4c6bd809784f92e23692c4d2849dcb2679f) with tested SDK/ML versions. Upgrade the pins together, then rerun and review both examples. Other worker transitive dependencies remain constrained by those distributions; the separate notebook environment is fully locked.

The verified `launch:` Unix-socket transport provides a persistent worker for asynchronous training and prediction. It avoids an external HTTP service or fixed port. Setup creates a unique `VGI_RPC_NOTEBOOK_SESSION` (part of the launcher's cache key), a temporary `AG_MODEL_BASE` and a temporary SQLite storage file. It clears an inherited `AG_TRAIN_PYTHON` so fitting uses the tested worker environment. Only this disposable registry receives model writes; cleanup removes it after successful execution. The worker self-exits after 15 idle seconds. If interrupted, temporary artifacts may remain in the operating system temporary directory; no real model registry is used.

The fixture uses 400 training and 200 holdout cases with deliberately noisy labels. Holdout labels are omitted from model inputs. SQL applies the inclusive threshold to `proba_review`, independently of AutoGluon's default class decision. Null precision or recall means an empty denominator. The demonstration provides no production-performance or causal claim.
