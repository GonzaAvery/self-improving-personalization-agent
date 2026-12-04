.PHONY: install test lint typecheck eval improve report serve probe dashboard ci

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

typecheck:
	$(PYTHON) -m mypy src

eval:
	$(PYTHON) -m sipa eval --out results/phase1

improve:
	$(PYTHON) -m sipa improve --generations 4 --out results/latest

report:
	$(PYTHON) -m sipa report --in results/latest

dashboard:
	PYTHONPATH=src $(PYTHON) -m sipa.dashboard.site --in results/latest --out site

serve:
	$(PYTHON) -m sipa serve --in results/latest --port 8733

probe:
	$(PYTHON) -m sipa probe

ci: lint typecheck test
