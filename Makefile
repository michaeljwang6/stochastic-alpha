.PHONY: install dev test lint format typecheck backtest heston clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,notebooks]"
	pre-commit install

test:
	pytest

lint:
	ruff check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy

backtest:
	python scripts/run_pairs_backtest.py --universe sp500_trackers

heston:
	python scripts/calibrate_heston.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
