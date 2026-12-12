.PHONY: install lint test repro ui up down monitor retrain smoke
install:
	pip install -e ".[dev,monitor]"
lint:
	ruff check . && ruff format --check .
test:
	pytest
repro:            ## full DVC pipeline: validate -> prepare -> clean -> train -> evaluate -> predict -> monitor
	dvc repro
ui:               ## MLflow UI on http://localhost:5000 (reads the local sqlite DB)
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
up:               ## MLflow server + Prometheus + Pushgateway + Grafana
	docker compose up -d --build
down:
	docker compose down
monitor:
	python -m churn.monitor
retrain:          ## retrain only if drift detected (put this in cron)
	python scripts/retrain_if_drift.py
smoke:            ## pipeline on synthetic data, no DVC/MLflow needed
	python scripts/smoke.py
