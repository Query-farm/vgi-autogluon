.PHONY: help sync test lint fmt typecheck serve vendor-sync docker

VGI_PYTHON_SRC ?= ../vgi-python
VGI_RPC_SRC ?= ../vgi-rpc
PORT ?= 8000

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-14s %s\n", $$1, $$2}'

sync: ## Install deps (tabular base) into .venv via uv
	uv sync --extra dev

test: ## Run the mocked pytest suite (no AutoGluon needed)
	uv run pytest

lint: ## Ruff lint
	uv run ruff check vgi_autogluon tests

fmt: ## Ruff format + autofix
	uv run ruff check --fix vgi_autogluon tests && uv run ruff format vgi_autogluon tests

typecheck: ## mypy
	uv run mypy vgi_autogluon

serve: ## Run the HTTP worker locally
	VGI_SIGNING_KEY=dev AG_MODEL_BASE=./ag_models uv run python serve.py --host 0.0.0.0 --port $(PORT)

vendor-sync: ## Copy framework sources into vendor/ for the Docker build
	@rm -rf vendor && mkdir -p vendor
	@for src in vgi-python vgi-rpc; do \
		s="$$(echo $$src | sed 's/vgi-python/$(subst /,\/,$(VGI_PYTHON_SRC))/;s/vgi-rpc/$(subst /,\/,$(VGI_RPC_SRC))/')"; \
		dst="vendor/$$src"; mkdir -p "$$dst"; \
		pkg="$$(echo $$src | tr - _)"; \
		cp -R "$$s/$$pkg" "$$dst/" 2>/dev/null || true; \
		cp "$$s/pyproject.toml" "$$dst/" 2>/dev/null || true; \
		cp "$$s/LICENSE"* "$$dst/" 2>/dev/null || true; \
		cp "$$s/README"* "$$dst/" 2>/dev/null || true; \
	done
	@echo "vendored framework sources into vendor/"

docker: vendor-sync ## Build the Docker image
	docker build -t vgi-autogluon .
