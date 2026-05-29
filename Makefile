.PHONY: format lint test build-graphs train

format:
	ruff check --fix src scripts tests
	ruff format src scripts tests
	black src scripts tests

lint:
	ruff check src scripts tests
	black --check src scripts tests

test:
	pytest

build-graphs:
	python scripts/build_graph_dataset.py --limit 10000

train:
	python scripts/train_baseline.py --config configs/baseline.yaml
