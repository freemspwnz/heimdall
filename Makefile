UV ?= uv run
IMAGE_NAME := heimdall
IMAGE_TARGET ?= full
IMAGE := $(IMAGE_NAME):$(IMAGE_TARGET)

PATHS := heimdall/ tests/ evals/
COV := --cov=heimdall
EVALS := evals/model/test_evals.py
RAG_EVALS := evals/rag/test_evals.py

.DEFAULT_GOAL := help

.PHONY: help sync lint format format-check type test test-cov check clean \
	build build-slim evals-offline evals-live evals-rag

help: ## Show available targets
	@bash scripts/make/help.sh

sync: ## Install deps (dev + transformers, for local run)
	uv sync --group dev --group transformers

lint: ## Run ruff lint
	$(UV) ruff check $(PATHS)

format: ## Apply ruff fixes and format
	$(UV) ruff check $(PATHS) --fix
	$(UV) ruff format $(PATHS)

format-check: ## Check ruff formatting (CI)
	$(UV) ruff format --check $(PATHS)

type: ## Run mypy
	$(UV) mypy heimdall

test: ## Run pytest
	$(UV) pytest

test-cov: ## Pytest with coverage + junit.xml (CI defaults)
	$(UV) pytest $(COV) --cov-report=term-missing \
		--cov-report=xml:coverage.xml --junitxml=junit.xml

check: lint format-check type test ## Full quality gate (matches CI minus actionlint)
	@:

clean: ## Remove caches and test artifacts
	bash scripts/make/clean.sh

build: ## Build Docker image (default target: full)
	docker compose build

build-slim: ## Build slim Docker image (no local embedder)
	HEIMDALL_IMAGE_TARGET=slim docker compose build

evals-offline: ## Run offline agent contract evals
	$(UV) pytest $(EVALS) -q -m "not live"

evals-live: ## Run live agent contract evals
	$(UV) pytest $(EVALS) -m live -s --no-cov

evals-rag: ## RAG retrieval (local embedder + Postgres)
	$(UV) pytest $(RAG_EVALS) -m live -s --no-cov