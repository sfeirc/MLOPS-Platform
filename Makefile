.PHONY: install format lint test build demo benchmark failures staging docker-staging clean

install:
	python -m pip install -e ".[dev]"

format:
	python -m ruff format src tests scripts
	python -m ruff check --fix src tests scripts

lint:
	python -m ruff format --check src tests scripts
	python -m ruff check src tests scripts

test:
	python -m pytest --cov=risk_platform --cov-report=term-missing

build:
	python -m build

demo:
	python scripts/run_demo.py

benchmark:
	python scripts/benchmark.py

failures:
	python scripts/failure_scenarios.py

staging:
	python scripts/staging_simulation.py

docker-staging:
	docker compose -f docker-compose.yml -f docker-compose.staging.yml up --build

clean:
	python scripts/clean_runtime.py
