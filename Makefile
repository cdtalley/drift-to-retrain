.PHONY: install test lint demo demo-quick

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

demo:
	python -m drift_to_retrain demo --out docs

demo-quick:
	python -m drift_to_retrain demo --quick --out /tmp/drift-demo
