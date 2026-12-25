.PHONY: schedule evaluate-predictions bootstrap ingest bronze stream-features sync test lint infra-up infra-down apps-up gaps recover silver gold materialize train-xgb train-torch retrain drift serve exporter

PYTHON ?= uv run python
PYTEST ?= uv run pytest

sync:
	uv sync

test:
	$(PYTEST)

lint:
	uv run flake8 common ingestion streaming backfill data_lake feature_store training inference monitoring orchestration --max-line-length=110
	uv run black --check common ingestion streaming backfill data_lake feature_store training inference monitoring orchestration

infra-up:
	docker compose up -d redpanda redpanda-init redpanda-console redis mlflow prometheus alertmanager grafana

apps-up:
	docker compose --profile apps up -d --build

infra-down:
	docker compose --profile apps down

bootstrap:
	$(PYTHON) main.py bootstrap

ingest:
	$(PYTHON) main.py ingest

bronze:
	$(PYTHON) main.py bronze

stream-features:
	$(PYTHON) main.py stream-features

gaps:
	$(PYTHON) main.py detect-gaps

recover:
	$(PYTHON) main.py recover

silver:
	$(PYTHON) main.py silver

gold:
	$(PYTHON) main.py gold

materialize:
	$(PYTHON) main.py materialize

train-xgb:
	$(PYTHON) main.py train-xgb

train-torch:
	$(PYTHON) main.py train-torch

retrain:
	$(PYTHON) main.py retrain

drift:
	$(PYTHON) main.py drift

schedule:
	$(PYTHON) main.py schedule

evaluate-predictions:
	$(PYTHON) main.py evaluate-predictions

serve:
	$(PYTHON) main.py serve

exporter:
	$(PYTHON) -m monitoring.src.exporter
