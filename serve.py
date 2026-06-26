"""HTTP entrypoint for the AutoGluon VGI worker.

Async training jobs require the long-lived HTTP transport (in stdio mode the
worker dies when the query ends, orphaning background jobs), so this forces
``--http`` before delegating to the worker's CLI.

    python serve.py --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import sys

from vgi_autogluon.worker import AutoGluonWorker

if __name__ == "__main__":
    if "--http" not in sys.argv:
        sys.argv.insert(1, "--http")
    AutoGluonWorker.main()
